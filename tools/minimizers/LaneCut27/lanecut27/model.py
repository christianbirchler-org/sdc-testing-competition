"""LaneCut27 v2 stacked trajectory-surrogate and first-hit survival model.

Three dense trajectory regressors estimate OOB ratio, absolute lateral
displacement and signed lateral displacement. Arc-length context derived
from these predictions feeds a discrete first-hit hazard model and a
conditional localization model.

Training uses nested road-group cross-fitting. A held-out road contributes
no labels to any fitted component used to construct its validation prediction.

The road-level gate blends standardized L2 logistic regression and a
regularized LightGBM classifier using group-disjoint out-of-fold log-loss.

Decoder tuning assigns equal weight to failure F1 and normalized whole-road
localization accuracy. Incorrect failure decisions incur unit localization
loss.

Runtime deadlines use cooperative checks between training operations and
LightGBM iterations. Online adaptation targets a sub-10-second initialization
within the default 12-second budget. Actual latency depends on campaign size,
road lengths, processor speed and native library builds. Competition hardware
benchmarking is required to establish the achievable initialization latency.

Version 2 artifacts require the upgraded physics feature and target schema.
Only load trusted pickle artifacts.
"""

from __future__ import annotations

import gzip
import logging
import os
import pickle
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.model_selection import GroupKFold

from .physics import (
    _SpatialWindows,
    _as_xy,
    _spatial_derivative,
    extract_execution_targets,
    extract_road_features,
)


_LOG = logging.getLogger(__name__)

_SEED = 270327
_FORMAT_VERSION = 2

_MAX_HAZARD_ROWS = 350_000
_FAST_MAX_HAZARD_ROWS = 100_000
_FAST_MAX_DENSE_ROWS = 100_000
_FAST_MAX_LOCALIZER_ROWS = 80_000

_ONLINE_TARGET_SEC = 9.8
_ONLINE_DECODER_RESERVE_SEC = 0.25

_META_WINDOWS = (
    (-10.0, 0.0),
    (-5.0, 0.0),
    (0.0, 5.0),
)

_META_OFFSETS = np.asarray(
    (-12.0, -6.0, -3.0, 3.0, 6.0),
    dtype=np.float64,
)

# Three direct predictions, two cumulative maxima, twelve window
# statistics, two derivatives, three relative statistics, one rank,
# fifteen offset samples and one cumulative excess statistic.
_META_WIDTH = (
    3
    + 2
    + 4 * len(_META_WINDOWS)
    + 2
    + 3
    + 1
    + 3 * len(_META_OFFSETS)
    + 1
)

_PEAK_FEATURE_NAMES = (
    "kappa_lane",
    "nominal_v_sim",
    "nominal_abs_ay_req",
    "box_half_width",
    "sim_oob_box_proxy_nominal",
    "aggressive_v_sim",
    "aggressive_abs_ay_req",
    "sim_oob_box_proxy_aggressive",
)

_ALPHA_GRID = (0.0, 0.3, 0.5, 0.7, 1.0)
_GATE_WEIGHT_GRID = (0.0, 0.3, 0.5, 0.7, 1.0)
_LOCALIZER_GRID = (0.0, 0.25, 0.5, 0.75)
_GAMMA_GRID = (0.8, 1.0, 1.35, 1.8)

_MAX_THREADS = min(
    8,
    len(os.sched_getaffinity(0))
    if hasattr(os, "sched_getaffinity")
    else (os.cpu_count() or 1),
)
_MAX_THREADS = max(1, _MAX_THREADS)


class _BudgetExpired(RuntimeError):
    pass


@dataclass(slots=True)
class _Budget:
    deadline: float
    fast: bool
    use_dense_stage1: bool = True

    def remaining(self) -> float:
        return self.deadline - time.perf_counter()

    def check(self, reserve: float = 0.0) -> None:
        if self.remaining() <= reserve:
            raise _BudgetExpired("Training time budget exhausted")

    def child(self, reserve: float = 0.0) -> _Budget:
        return _Budget(
            deadline=self.deadline - reserve,
            fast=self.fast,
            use_dense_stage1=self.use_dense_stage1,
        )


class _DeadlineCallback:
    order = 5
    before_iteration = False

    def __init__(self, budget: _Budget):
        self.budget = budget

    def __call__(self, env):
        if (env.iteration & 3) == 3:
            self.budget.check(0.04)


@dataclass(slots=True)
class _Road:
    X: np.ndarray
    s: np.ndarray
    physical: np.ndarray
    group: int = -1
    k: int = -1
    visited: np.ndarray | None = None
    ratio: np.ndarray | None = None
    lat: np.ndarray | None = None
    signed_lat: np.ndarray | None = None
    peak_columns: tuple[int, ...] = ()

    @property
    def n(self) -> int:
        return len(self.s)


@dataclass(slots=True)
class _Tree:
    booster: lgb.Booster | None
    constant: float
    binary: bool = False
    log_odds_offset: float = 0.0

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.booster is None:
            return np.full(len(X), self.constant, dtype=np.float64)

        threads = 1 if len(X) < 4096 else _MAX_THREADS

        raw = self.booster.predict(
            X,
            raw_score=True,
            num_threads=threads,
        )

        raw = np.asarray(raw, dtype=np.float64).reshape(-1)

        if self.binary:
            return expit(raw + self.log_odds_offset)

        return raw


@dataclass(slots=True)
class _StageOne:
    reg_oob: _Tree
    reg_lat: _Tree
    reg_signed_lat: _Tree
    enabled: bool = True


@dataclass(slots=True)
class _StageTwo:
    hazard: _Tree
    localizer: _Tree


@dataclass(slots=True)
class _Gate:
    center: np.ndarray | None
    scale: np.ndarray | None
    coefficients: np.ndarray | None
    intercept: float
    lgb_model: _Tree | None = None
    w_lgb: float = 0.0

    def predict_logistic(self, X: np.ndarray) -> np.ndarray:
        if self.coefficients is None:
            return np.full(
                len(X),
                expit(self.intercept),
                dtype=np.float64,
            )

        z = np.clip(
            (X - self.center) / self.scale,
            -6.0,
            6.0,
        )

        return expit(
            np.einsum("ij,j->i", z, self.coefficients)
            + self.intercept
        )

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.lgb_model is None or self.w_lgb <= 0.0:
            return self.predict_logistic(X)

        p_lgb = self.lgb_model.predict(X)

        if self.w_lgb >= 1.0:
            return p_lgb

        p_logistic = self.predict_logistic(X)

        return (
            (1.0 - self.w_lgb) * p_logistic
            + self.w_lgb * p_lgb
        )


@dataclass(slots=True)
class _Stack:
    stage1: _StageOne
    stage2: _StageTwo
    gate: _Gate
    feature_names: tuple[str, ...]


@dataclass(slots=True)
class _Sequence:
    gate_features: np.ndarray
    q_hazard: np.ndarray
    q_localizer: np.ndarray
    survival_failure: float


@dataclass(slots=True)
class _Prediction:
    probability: float
    q_hazard: np.ndarray
    q_localizer: np.ndarray
    survival_failure: float


@dataclass(frozen=True, slots=True)
class _Decoder:
    tau: float = 0.5
    alpha: float = 0.0
    localizer_weight: float = 0.25
    gamma: float = 1.0


@dataclass(frozen=True, slots=True)
class _State:
    pretrained: _Stack | None
    online: _Stack | None
    pretrained_decoder: _Decoder
    decoder: _Decoder
    oob_threshold: float = 0.5


@dataclass(slots=True)
class _Execution:
    road: np.ndarray
    trajectory: np.ndarray
    has_failed: bool | None
    group: int


def _get_field(obj, name, default=None):
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _parse_execution(execution) -> tuple[np.ndarray, np.ndarray, bool | None]:
    """Accept official protobuf executions and convenient offline records."""
    if isinstance(execution, (tuple, list)) and len(execution) in (2, 3):
        road_points = execution[0]
        trajectory_points = execution[1]
        failed = execution[2] if len(execution) == 3 else None
    else:
        test_case = _get_field(execution, "testCase", execution)
        trajectory = _get_field(execution, "trajectory", execution)

        road_points = _get_field(test_case, "roadPoints")
        if road_points is None:
            road_points = _get_field(test_case, "road_points")

        trajectory_points = _get_field(
            trajectory,
            "trajectoryPoints",
        )

        if trajectory_points is None:
            trajectory_points = _get_field(
                trajectory,
                "traj_points",
            )

        if trajectory_points is None and isinstance(
            trajectory, (list, tuple, np.ndarray)
        ):
            trajectory_points = trajectory

        failed = _get_field(execution, "hasFailed", None)

        if failed is None:
            failed = _get_field(execution, "has_failed", None)

    road = _as_xy(road_points)
    traj = _as_xy(trajectory_points, trajectory=True)

    return road, traj, None if failed is None else bool(failed)


def _read_executions(executions) -> list[_Execution]:
    records: list[_Execution] = []
    groups: dict[bytes, int] = {}

    for execution in executions:
        road, trajectory, failed = _parse_execution(execution)

        if len(road) == 0:
            _LOG.warning("Skipping an execution with an empty road")
            continue

        # Identical coordinate sequences share a group across campaigns.
        key = road.tobytes()
        group = groups.setdefault(key, len(groups))

        records.append(
            _Execution(road, trajectory, failed, group)
        )

    return records


def _f1(expected: np.ndarray, predicted: np.ndarray) -> float:
    tp = int(np.count_nonzero(expected & predicted))
    denominator = int(expected.sum() + predicted.sum())

    if denominator == 0:
        return 1.0

    return 2.0 * tp / denominator


def _physical_summary(
    X: np.ndarray,
    s: np.ndarray,
    names: list[str] | tuple[str, ...],
) -> np.ndarray:
    col = {name: j for j, name in enumerate(names)}

    k = X[:, col["kappa"]]
    abs_k = X[:, col["abs_kappa"]]

    q75, q90, q95 = np.quantile(abs_k, [0.75, 0.90, 0.95])

    return np.asarray(
        [
            s[-1],
            abs_k.max(),
            q75,
            q90,
            q95,
            k.min(),
            k.max(),
            X[:, col["nominal_abs_ay_req"]].max(),
            X[:, col["aggressive_abs_ay_req"]].max(),
            X[:, col["nominal_abs_ey_sim"]].max(),
            X[:, col["aggressive_abs_ey_sim"]].max(),
            X[:, col["aggressive_excess_integral15"]].max(),
            X[:, col["lane_nonadjacent_distance"]].min(),
            X[:, col["right_pinch"]].max(),
            X[:, col["straight_run025"]].max(),
            X[:, col["curvature_energy16"]].max(),
        ],
        dtype=np.float64,
    )


def _make_road(
    features: dict,
    group: int = -1,
    targets: dict | None = None,
) -> _Road:
    """Build a road while resolving physical feature indices by name."""
    X = np.ascontiguousarray(features["X"], dtype=np.float32)
    s = np.asarray(features["s"], dtype=np.float64)
    names = tuple(features["feature_names"])

    if X.ndim != 2 or s.ndim != 1 or len(X) != len(s):
        raise ValueError("Invalid road feature dimensions")

    if len(s) == 0:
        raise ValueError("Cannot construct an empty road")

    if X.shape[1] != len(names):
        raise ValueError("Road feature names do not match feature width")

    col = {name: j for j, name in enumerate(names)}

    road = _Road(
        X=X,
        s=s,
        physical=_physical_summary(X, s, names),
        group=group,
        peak_columns=tuple(col[name] for name in _PEAK_FEATURE_NAMES),
    )

    if targets is not None:
        road.k = int(targets["observed_oob_id"])
        road.visited = np.asarray(targets["visited"], dtype=bool)
        road.ratio = np.asarray(
            targets["point_oob_ratio"],
            dtype=np.float32,
        )
        road.lat = np.asarray(
            targets["point_abs_lat"],
            dtype=np.float32,
        )
        road.signed_lat = np.asarray(
            targets["point_signed_lat"],
            dtype=np.float32,
        )

        if road.k < -1 or road.k >= road.n:
            raise ValueError("Observed OOB index is outside the road")

        if any(
            values.shape != (road.n,)
            for values in (
                road.visited,
                road.ratio,
                road.lat,
                road.signed_lat,
            )
        ):
            raise ValueError("Execution targets do not match road length")

    return road


def _measure_record(record: _Execution):
    return extract_execution_targets(
        record.road,
        record.trajectory,
        oob_threshold=0.5,
    )


def _prepare_training(
    records: list[_Execution],
    budget: _Budget,
    *,
    check_threshold: bool = False,
    use_noisy_has_failed: bool = False,
) -> tuple[list[_Road], tuple[str, ...], float]:
    """Extract official geometry targets and optional noisy-label ablation.

    The official OOB ratio threshold remains fixed at 0.5. Reported
    hasFailed values never change geometric labels unless the explicit
    noisy-label ablation is enabled.

    check_threshold is retained for compatibility with existing callers.
    """
    if not records:
        return [], (), 0.5

    workers = min(4, _MAX_THREADS)
    roads: list[_Road] = []
    names: tuple[str, ...] = ()

    # Bound pending geometry work and temporary feature dictionaries.
    # GEOS releases the GIL during geometry operations.
    batch_size = 64 if budget.fast else 256

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, len(records), batch_size):
            budget.check(0.10)

            batch = records[start:start + batch_size]
            futures = [pool.submit(_measure_record, r) for r in batch]

            try:
                for record, future in zip(batch, futures, strict=True):
                    budget.check(0.08)

                    feature = extract_road_features(record.road)
                    current_names = tuple(feature["feature_names"])

                    if not names:
                        names = current_names
                    elif current_names != names:
                        raise ValueError(
                            "Inconsistent physics feature schema"
                        )

                    target = future.result()

                    road = _make_road(
                        feature,
                        record.group,
                        target,
                    )

                    if (
                        use_noisy_has_failed
                        and record.has_failed is False
                    ):
                        road.k = -1

                    roads.append(road)

            except BaseException:
                for future in futures:
                    future.cancel()
                raise

    return roads, names, 0.5


def _split_groups(
    roads: list[_Road],
    count: int,
) -> list[list[_Road]]:
    """GroupKFold with empty-fold handling for small training sets."""
    if not roads:
        return [[] for _ in range(count)]

    groups = np.asarray([r.group for r in roads], dtype=np.int64)
    unique_count = len(np.unique(groups))

    if unique_count < 2:
        return [list(roads)] + [[] for _ in range(count - 1)]

    actual = min(count, unique_count)
    splitter = GroupKFold(n_splits=actual)

    folds = [
        [roads[int(i)] for i in held]
        for _, held in splitter.split(
            np.empty((len(roads), 1)),
            groups=groups,
        )
    ]

    return folds + [[] for _ in range(count - actual)]


def _matrix(parts: list[np.ndarray]) -> np.ndarray:
    if len(parts) == 1:
        return np.ascontiguousarray(parts[0], dtype=np.float32)

    rows = sum(len(part) for part in parts)
    width = parts[0].shape[1]

    result = np.empty((rows, width), dtype=np.float32)
    offset = 0

    for part in parts:
        end = offset + len(part)
        result[offset:end] = part
        offset = end

    return result


def _tree_parameters(
    budget: _Budget,
    kind: str,
    inner: bool,
) -> tuple[dict, int]:
    """Return native LightGBM parameters for the requested training stage."""
    if kind not in ("oob", "lat", "signed_lat", "hazard", "localizer"):
        raise ValueError(f"Unknown tree kind: {kind}")

    fast = budget.fast
    binary = kind == "hazard"
    stage_one = kind in ("oob", "lat", "signed_lat")

    if fast:
        rounds = {
            "oob": 60,
            "lat": 60,
            "signed_lat": 60,
            "hazard": 80,
            "localizer": 70,
        }[kind]

        # Nested auxiliary fits use compact rounds for sub-12s online adaptation.
        if inner:
            rounds = 40

        leaves = 23
        max_bin = 63
        learning_rate = 0.095 if stage_one else 0.085
        min_child_samples = 28 if stage_one else 24
        reg_lambda = 1.5 if stage_one else 3.0
        fraction = 0.75

    else:
        rounds = 240
        leaves = 63 if stage_one else 47
        max_bin = 127
        learning_rate = 0.045 if stage_one else 0.04
        min_child_samples = 50 if stage_one else 35
        reg_lambda = 1.0 if stage_one else 3.0
        fraction = 0.82

    params = {
        "objective": "binary" if binary else "regression_l2",
        "metric": "None",
        "verbosity": -1,
        "num_threads": _MAX_THREADS,
        "num_leaves": leaves,
        "max_bin": max_bin,
        "learning_rate": learning_rate,
        "min_data_in_leaf": min_child_samples,
        "min_sum_hessian_in_leaf": 0.005 if binary else 0.1,
        "feature_fraction": fraction,
        "bagging_fraction": 1.0,
        "bagging_freq": 0,
        "lambda_l1": 0.0,
        "lambda_l2": reg_lambda,
        "max_delta_step": 3.0 if binary else 0.0,
        "feature_pre_filter": False,
        "force_col_wise": True,
        "deterministic": True,
        "seed": _SEED,
        "data_random_seed": _SEED,
        "feature_fraction_seed": _SEED,
        "bagging_seed": _SEED,
        "boost_from_average": True,
    }

    return params, rounds


def _dataset_parameters(params: dict) -> dict:
    return {
        "max_bin": params["max_bin"],
        "feature_pre_filter": False,
        "num_threads": params["num_threads"],
        "data_random_seed": _SEED,
    }


def _fit_tree(
    X: np.ndarray,
    y: np.ndarray,
    kind: str,
    budget: _Budget,
    *,
    inner: bool,
    dataset: lgb.Dataset | None = None,
    log_odds_offset: float = 0.0,
) -> _Tree:
    binary = kind == "hazard"

    if len(y) == 0:
        return _Tree(None, 0.0, binary)

    if np.ptp(y) <= 1.0e-12 or len(y) < 40:
        value = float(np.mean(y, dtype=np.float64))

        if binary and 0.0 < value < 1.0:
            value = float(
                expit(
                    np.log(value / (1.0 - value))
                    + log_odds_offset
                )
            )

        return _Tree(None, value, binary)

    budget.check(0.08)

    params, rounds = _tree_parameters(budget, kind, inner)

    if dataset is None:
        dataset = lgb.Dataset(
            X,
            label=y,
            params=_dataset_parameters(params),
            free_raw_data=True,
        )
    else:
        dataset.set_label(y)

    booster = lgb.train(
        params,
        dataset,
        num_boost_round=rounds,
        callbacks=[_DeadlineCallback(budget)],
    )

    return _Tree(
        booster=booster,
        constant=0.0,
        binary=binary,
        log_odds_offset=log_odds_offset,
    )


def _empty_stage_one(*, enabled: bool = True) -> _StageOne:
    return _StageOne(
        reg_oob=_Tree(None, 0.0),
        reg_lat=_Tree(None, 0.0),
        reg_signed_lat=_Tree(None, 0.0),
        enabled=enabled,
    )


def _fit_stage_one(
    roads: list[_Road],
    budget: _Budget,
    *,
    inner: bool = False,
) -> _StageOne:
    """Fit three dense trajectory heads on visited road points only."""
    if not budget.use_dense_stage1:
        return _empty_stage_one(enabled=False)

    active = [
        r for r in roads
        if r.visited is not None and r.visited.any()
    ]

    if not active:
        return _empty_stage_one()

    budget.check(0.10)

    # A shared row mask keeps all three targets aligned and permits a
    # single LightGBM feature-binning pass across the dense heads.
    selections: list[tuple[_Road, np.ndarray]] = []
    total_rows = 0

    for road in active:
        valid = (
            road.visited
            & np.isfinite(road.ratio)
            & np.isfinite(road.lat)
            & np.isfinite(road.signed_lat)
        )

        indices = np.flatnonzero(valid)

        if len(indices):
            selections.append((road, indices))
            total_rows += len(indices)

    if total_rows == 0:
        return _empty_stage_one()

    if budget.fast and total_rows > _FAST_MAX_DENSE_ROWS:
        rng = np.random.default_rng(_SEED)
        selected = np.sort(
            rng.choice(
                total_rows,
                size=_FAST_MAX_DENSE_ROWS,
                replace=False,
            )
        )

        sampled: list[tuple[_Road, np.ndarray]] = []
        offset = 0

        for road, indices in selections:
            end = offset + len(indices)
            left, right = np.searchsorted(selected, (offset, end))

            if right > left:
                local = selected[left:right] - offset
                sampled.append((road, indices[local]))

            offset = end

        selections = sampled
        total_rows = _FAST_MAX_DENSE_ROWS

    X = np.empty(
        (total_rows, selections[0][0].X.shape[1]),
        dtype=np.float32,
    )

    y_oob = np.empty(total_rows, dtype=np.float32)
    y_lat = np.empty(total_rows, dtype=np.float32)
    y_signed_lat = np.empty(total_rows, dtype=np.float32)

    offset = 0

    for road, indices in selections:
        end = offset + len(indices)

        X[offset:end] = road.X[indices]
        y_oob[offset:end] = road.ratio[indices]
        y_lat[offset:end] = road.lat[indices]
        y_signed_lat[offset:end] = road.signed_lat[indices]

        offset = end

    params, _ = _tree_parameters(budget, "oob", inner)

    shared = lgb.Dataset(
        X,
        label=y_oob,
        params=_dataset_parameters(params),
        free_raw_data=True,
    )

    reg_oob = _fit_tree(
        X,
        y_oob,
        "oob",
        budget,
        inner=inner,
        dataset=shared,
    )

    reg_lat = _fit_tree(
        X,
        y_lat,
        "lat",
        budget,
        inner=inner,
        dataset=shared,
    )

    reg_signed_lat = _fit_tree(
        X,
        y_signed_lat,
        "signed_lat",
        budget,
        inner=inner,
        dataset=shared,
    )

    return _StageOne(
        reg_oob=reg_oob,
        reg_lat=reg_lat,
        reg_signed_lat=reg_signed_lat,
    )


def _meta_matrix(
    road: _Road,
    oob: np.ndarray,
    lat: np.ndarray,
    signed_lat: np.ndarray | None = None,
    *,
    enabled: bool = True,
) -> np.ndarray:
    """Append dense predictions and multi-offset arc-length context.

    The first three appended columns always contain OOB ratio, absolute
    lateral displacement and signed lateral displacement respectively.
    Disabled dense training produces an entirely zero meta-feature block.
    """
    width = road.X.shape[1]
    result = np.empty(
        (road.n, width + _META_WIDTH),
        dtype=np.float32,
    )
    result[:, :width] = road.X

    extra = result[:, width:]

    if not enabled:
        extra.fill(0.0)
        return result

    s = road.s

    oob = np.clip(
        np.nan_to_num(
            np.asarray(oob, dtype=np.float64),
            nan=0.0,
            posinf=1.0,
            neginf=0.0,
        ),
        0.0,
        1.0,
    )

    lat = np.clip(
        np.nan_to_num(
            np.asarray(lat, dtype=np.float64),
            nan=0.0,
            posinf=50.0,
            neginf=0.0,
        ),
        0.0,
        50.0,
    )

    if signed_lat is None:
        signed_lat = np.zeros_like(oob)
    else:
        signed_lat = np.clip(
            np.nan_to_num(
                np.asarray(signed_lat, dtype=np.float64),
                nan=0.0,
                posinf=50.0,
                neginf=-50.0,
            ),
            -50.0,
            50.0,
        )

    cum_oob = np.maximum.accumulate(oob)
    cum_lat = np.maximum.accumulate(lat)

    cumulative_excess = np.cumsum(
        np.maximum(0.0, oob - 0.25),
        dtype=np.float64,
    )

    windows = _SpatialWindows(s, _META_WINDOWS)

    mean_oob = windows.mean(oob)
    max_oob = windows.extrema(oob)

    mean_lat = windows.mean(lat)
    max_lat = windows.extrema(lat)

    if road.n > 1:
        derivative_oob = _spatial_derivative(oob, s)
        derivative_signed_lat = _spatial_derivative(signed_lat, s)
    else:
        derivative_oob = np.zeros_like(oob)
        derivative_signed_lat = np.zeros_like(signed_lat)

    # Offset lookup uses actual arc length and clamps at road boundaries.
    offset_indices = np.searchsorted(
        s,
        s[:, None] + _META_OFFSETS[None, :],
        side="left",
    )

    np.clip(
        offset_indices,
        0,
        road.n - 1,
        out=offset_indices,
    )

    # The percentile uses only model-generated geometry predictions.
    rank = np.searchsorted(
        np.sort(oob),
        oob,
        side="right",
    ) / road.n

    extra[:, 0] = oob
    extra[:, 1] = lat
    extra[:, 2] = signed_lat
    extra[:, 3] = cum_oob
    extra[:, 4] = cum_lat

    cursor = 5

    for values in (
        mean_oob.T,
        max_oob.T,
        mean_lat.T,
        max_lat.T,
    ):
        end = cursor + len(_META_WINDOWS)
        extra[:, cursor:end] = values
        cursor = end

    extra[:, cursor] = derivative_oob
    extra[:, cursor + 1] = derivative_signed_lat
    extra[:, cursor + 2] = cum_oob - oob
    extra[:, cursor + 3] = cum_lat - lat
    extra[:, cursor + 4] = oob / (cum_oob + 1.0e-3)
    extra[:, cursor + 5] = rank
    cursor += 6

    for values in (oob, lat, signed_lat):
        end = cursor + len(_META_OFFSETS)
        extra[:, cursor:end] = values[offset_indices]
        cursor = end

    extra[:, cursor] = cumulative_excess

    np.nan_to_num(
        extra,
        copy=False,
        nan=0.0,
        posinf=1.0e6,
        neginf=-1.0e6,
    )

    return result


def _augment(
    stage: _StageOne,
    roads: list[_Road],
) -> list[np.ndarray]:
    if not roads:
        return []

    if not stage.enabled:
        result = []

        for road in roads:
            matrix = np.zeros(
                (road.n, road.X.shape[1] + _META_WIDTH),
                dtype=np.float32,
            )
            matrix[:, :road.X.shape[1]] = road.X
            result.append(matrix)

        return result

    X = _matrix([r.X for r in roads])

    oob = stage.reg_oob.predict(X)
    lat = stage.reg_lat.predict(X)
    signed_lat = stage.reg_signed_lat.predict(X)

    del X

    result = []
    offset = 0

    for road in roads:
        end = offset + road.n

        result.append(
            _meta_matrix(
                road,
                oob[offset:end],
                lat[offset:end],
                signed_lat[offset:end],
            )
        )

        offset = end

    return result


def _fit_stage_two(
    roads: list[_Road],
    augmented: list[np.ndarray],
    budget: _Budget,
    *,
    inner: bool = False,
) -> _StageTwo:
    """Fit discrete first-hit risk and conditional soft localization."""
    if not roads:
        return _StageTwo(
            _Tree(None, 0.0, True),
            _Tree(None, 0.0),
        )

    budget.check(0.10)

    risk_X = []
    risk_y = []
    local_X = []
    local_y = []

    for road, matrix in zip(roads, augmented, strict=True):
        end = road.k + 1 if road.k >= 0 else road.n

        hazard_labels = np.zeros(end, dtype=np.float32)

        if road.k >= 0:
            hazard_labels[-1] = 1.0

            # Conditional localization uses the full failing road.
            distance = np.abs(road.s - road.s[road.k])
            soft = np.exp(-0.5 * (distance / 3.0) ** 2)

            # Duplicate coordinates retain the largest response at the
            # evaluator-selected road index.
            index_distance = np.abs(np.arange(road.n) - road.k)
            soft *= np.exp(-0.015 * index_distance)
            soft[road.k] = 1.0

            local_X.append(matrix)
            local_y.append(soft.astype(np.float32))

        risk_X.append(matrix[:end])
        risk_y.append(hazard_labels)

    y_h = np.concatenate(risk_y)
    max_rows = (
        _FAST_MAX_HAZARD_ROWS
        if budget.fast
        else _MAX_HAZARD_ROWS
    )

    offset = 0.0

    if len(y_h) > max_rows:
        positive = np.flatnonzero(y_h > 0.5)
        negative = np.flatnonzero(y_h <= 0.5)

        keep_negative = min(
            max(1, max_rows - len(positive)),
            len(negative),
        )

        if keep_negative < len(negative):
            rng = np.random.default_rng(_SEED)

            chosen = rng.choice(
                negative,
                size=keep_negative,
                replace=False,
            )

            selected = np.sort(
                np.concatenate((positive, chosen))
            )

            X_h = _selected_matrix(risk_X, selected)
            y_h = y_h[selected]

            # All positives are retained. Uniform negative inclusion
            # probability p0 requires adding log(p0) to sampled log-odds.
            offset = float(np.log(keep_negative / len(negative)))
        else:
            X_h = _matrix(risk_X)
    else:
        X_h = _matrix(risk_X)

    hazard = _fit_tree(
        X_h,
        y_h,
        "hazard",
        budget,
        inner=inner,
        log_odds_offset=offset,
    )

    del X_h, y_h, risk_X, risk_y

    if local_X:
        y_l = np.concatenate(local_y)

        if budget.fast and len(y_l) > _FAST_MAX_LOCALIZER_ROWS:
            rng = np.random.default_rng(_SEED + 1)

            selected = np.sort(
                rng.choice(
                    len(y_l),
                    size=_FAST_MAX_LOCALIZER_ROWS,
                    replace=False,
                )
            )

            X_l = _selected_matrix(local_X, selected)
            y_l = y_l[selected]
        else:
            X_l = _matrix(local_X)

        localizer = _fit_tree(
            X_l,
            y_l,
            "localizer",
            budget,
            inner=inner,
        )
    else:
        localizer = _Tree(None, 0.0)

    return _StageTwo(hazard, localizer)


def _selected_matrix(
    parts: list[np.ndarray],
    selected: np.ndarray,
) -> np.ndarray:
    """Gather sorted global row indices without stacking unsampled rows."""
    result = np.empty(
        (len(selected), parts[0].shape[1]),
        dtype=np.float32,
    )

    boundaries = np.cumsum(
        [len(part) for part in parts],
        dtype=np.int64,
    )
    stops = np.searchsorted(selected, boundaries, side="left")

    source_start = 0
    destination_start = 0

    for part, source_end, destination_end in zip(
        parts,
        boundaries,
        stops,
        strict=True,
    ):
        if destination_end > destination_start:
            local = (
                selected[destination_start:destination_end]
                - source_start
            )

            result[destination_start:destination_end] = part[local]

        source_start = int(source_end)
        destination_start = int(destination_end)

    return result


def _normalize_mass(
    mass: np.ndarray,
    fallback: np.ndarray | None = None,
) -> np.ndarray:
    mass = np.maximum(
        np.nan_to_num(
            np.asarray(mass, dtype=np.float64),
            nan=0.0,
            posinf=1.0,
            neginf=0.0,
        ),
        0.0,
    )

    total = float(mass.sum())

    if total > 1.0e-15:
        return mass / total

    if fallback is not None:
        return fallback.copy()

    return np.full(
        len(mass),
        1.0 / max(1, len(mass)),
        dtype=np.float64,
    )


def _peak_physics(
    road: _Road,
    index: int,
) -> np.ndarray:
    """Physical conditions at a candidate failure location."""
    row = road.X[index]

    (
        kappa_lane,
        nominal_v,
        nominal_ay,
        box_half_width,
        nominal_box_proxy,
        aggressive_v,
        aggressive_ay,
        aggressive_box_proxy,
    ) = road.peak_columns

    lane_curvature = float(row[kappa_lane])
    total_length = max(float(road.s[-1]), 1.0e-12)

    return np.asarray(
        [
            abs(lane_curvature),
            lane_curvature,
            row[nominal_v],
            abs(float(row[nominal_ay])),
            row[box_half_width],
            row[nominal_box_proxy],
            float(road.s[index]) / total_length,
            row[aggressive_v],
            abs(float(row[aggressive_ay])),
            row[aggressive_box_proxy],
        ],
        dtype=np.float64,
    )


def _peak_mass(mass: np.ndarray, index: int) -> float:
    """Probability mass within eight road points on either side."""
    return float(
        mass[max(0, index - 8):min(len(mass), index + 9)].sum()
    )


def _sequence(
    road: _Road,
    augmented: np.ndarray,
    hazard: np.ndarray,
    localizer: np.ndarray,
) -> _Sequence:
    """Convert pointwise outputs to first-hit mass and road gate features."""
    base_width = road.X.shape[1]

    oob = augmented[:, base_width].astype(np.float64)
    lat = augmented[:, base_width + 1].astype(np.float64)
    signed_lat = augmented[:, base_width + 2].astype(np.float64)

    h = np.clip(
        np.nan_to_num(
            np.asarray(hazard, dtype=np.float64),
            nan=0.0,
            posinf=1.0,
            neginf=0.0,
        ),
        0.0,
        1.0 - 1.0e-12,
    )

    log_survival = np.cumsum(np.log1p(-h))

    survival_before = np.empty_like(h)
    survival_before[0] = 1.0
    survival_before[1:] = np.exp(log_survival[:-1])

    first_hit = h * survival_before

    survival_failure = float(-np.expm1(log_survival[-1]))

    localizer = np.clip(
        np.nan_to_num(
            np.asarray(localizer, dtype=np.float64),
            nan=0.0,
            posinf=1.0,
            neginf=0.0,
        ),
        0.0,
        1.0,
    )

    q_hazard = _normalize_mass(first_hit)
    q_localizer = _normalize_mass(localizer, q_hazard)

    hazard_peak = int(np.argmax(q_hazard))
    localizer_peak = int(np.argmax(q_localizer))
    oob_peak = int(np.argmax(oob))

    hazard_median = _conditional_median(q_hazard)
    localizer_median = _conditional_median(q_localizer)

    median_disagreement = (
        abs(hazard_median - localizer_median) / max(1, road.n)
    )

    positive = q_hazard > 0.0

    entropy = -float(
        np.sum(
            q_hazard[positive]
            * np.log(q_hazard[positive])
        )
    ) / np.log(max(2, road.n))

    excess = np.maximum(oob - 0.35, 0.0)
    area_above = float(
        np.sum(
            0.5 * (excess[:-1] + excess[1:])
            * np.diff(road.s)
        )
    )

    oob_p95, lat_p95 = np.quantile(
        np.column_stack((oob, lat)),
        0.95,
        axis=0,
    )

    relative_index_scale = max(1, road.n - 1)

    # Keep both global geometry summaries and physical evidence at the
    # two independently selected candidate failure locations.
    gate_features = np.concatenate(
        (
            np.asarray(
                [
                    oob.max(),
                    oob_p95,
                    oob.mean(),
                    area_above,
                    lat.max(),
                    lat_p95,
                    lat.mean(),
                    signed_lat.min(),
                    signed_lat.max(),
                    signed_lat.mean(),
                    signed_lat.std(),
                    np.abs(signed_lat).max(),
                    survival_failure,
                    h.sum(),
                    h.max(),
                    entropy,
                    hazard_peak / relative_index_scale,
                    q_hazard[hazard_peak],
                    _peak_mass(q_hazard, hazard_peak),
                    localizer.max(),
                    localizer.mean(),
                    localizer_peak / relative_index_scale,
                    _peak_mass(q_localizer, localizer_peak),
                    median_disagreement,
                    oob_peak / relative_index_scale,
                    _peak_mass(q_hazard, oob_peak),
                    signed_lat[hazard_peak],
                    signed_lat[oob_peak],
                ],
                dtype=np.float64,
            ),
            road.physical,
            _peak_physics(road, hazard_peak),
            _peak_physics(road, oob_peak),
        )
    )

    np.nan_to_num(
        gate_features,
        copy=False,
        nan=0.0,
        posinf=1.0e6,
        neginf=-1.0e6,
    )

    return _Sequence(
        gate_features,
        q_hazard,
        q_localizer,
        survival_failure,
    )


def _stage_two_sequences(
    stage: _StageTwo,
    roads: list[_Road],
    augmented: list[np.ndarray],
) -> list[_Sequence]:
    if not roads:
        return []

    X = _matrix(augmented)

    hazard = stage.hazard.predict(X)
    localizer = stage.localizer.predict(X)

    del X

    sequences = []
    offset = 0

    for road, matrix in zip(roads, augmented, strict=True):
        end = offset + road.n

        sequences.append(
            _sequence(
                road,
                matrix,
                hazard[offset:end],
                localizer[offset:end],
            )
        )

        offset = end

    return sequences


def _fit_logistic_gate(
    X: np.ndarray,
    y: np.ndarray,
) -> _Gate:
    """Fit standardized L2 logistic regression with a free intercept."""
    if len(y) == 0:
        return _Gate(None, None, None, -8.0)

    prevalence = (float(y.sum()) + 0.5) / (len(y) + 1.0)

    initial_intercept = float(
        np.log(prevalence / (1.0 - prevalence))
    )

    if y.min() == y.max() or len(y) < 8:
        return _Gate(
            None,
            None,
            None,
            initial_intercept,
        )

    center = X.mean(axis=0)
    scale = X.std(axis=0)
    scale[scale < 1.0e-7] = 1.0

    z = np.clip((X - center) / scale, -6.0, 6.0)

    dimension = z.shape[1]
    initial = np.zeros(dimension + 1, dtype=np.float64)
    initial[-1] = initial_intercept

    # Equivalent to an L2 logistic regression with C=0.2 under a
    # summed negative log-likelihood and unpenalized intercept.
    penalty = 5.0

    def objective(parameters):
        weights = parameters[:-1]

        scores = (
            np.einsum("ij,j->i", z, weights)
            + parameters[-1]
        )

        loss = float(
            np.sum(np.logaddexp(0.0, scores) - y * scores)
            + 0.5 * penalty * np.dot(weights, weights)
        )

        residual = expit(scores) - y

        gradient = np.empty_like(parameters)
        gradient[:-1] = (
            np.einsum("ij,i->j", z, residual)
            + penalty * weights
        )
        gradient[-1] = residual.sum()

        return loss, gradient

    fitted = minimize(
        objective,
        initial,
        method="L-BFGS-B",
        jac=True,
        options={
            "maxiter": 70,
            "ftol": 1.0e-9,
            "gtol": 1.0e-6,
        },
    )

    parameters = fitted.x

    if not np.isfinite(parameters).all():
        return _Gate(None, None, None, initial_intercept)

    return _Gate(
        center,
        scale,
        parameters[:-1].copy(),
        float(parameters[-1]),
    )


def _fit_lgb_gate(
    X: np.ndarray,
    y: np.ndarray,
    budget: _Budget,
) -> _Tree:
    """Fit the regularized nonlinear road-level failure classifier."""
    budget.check(0.06)

    if len(y) == 0:
        return _Tree(None, 0.0, True)

    if y.min() == y.max():
        probability = (float(y.sum()) + 0.5) / (len(y) + 1.0)
        return _Tree(None, probability, True)

    threads = min(_MAX_THREADS, 2 if len(y) < 1000 else 4)

    params = {
        "objective": "binary",
        "metric": "None",
        "verbosity": -1,
        "num_threads": threads,
        "num_leaves": 15,
        "max_depth": 4,
        "min_data_in_leaf": 30,
        "learning_rate": 0.04,
        "feature_fraction": 0.75,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "lambda_l2": 5.0,
        "lambda_l1": 0.0,
        "max_bin": 63 if budget.fast else 127,
        "feature_pre_filter": False,
        "force_col_wise": True,
        "deterministic": True,
        "seed": _SEED,
        "data_random_seed": _SEED,
        "feature_fraction_seed": _SEED,
        "bagging_seed": _SEED,
        "boost_from_average": True,
    }

    dataset = lgb.Dataset(
        np.ascontiguousarray(X, dtype=np.float32),
        label=np.asarray(y, dtype=np.float32),
        params=_dataset_parameters(params),
        free_raw_data=True,
    )

    booster = lgb.train(
        params,
        dataset,
        num_boost_round=160,
        callbacks=[_DeadlineCallback(budget)],
    )

    return _Tree(
        booster=booster,
        constant=0.0,
        binary=True,
    )


def _binary_log_loss(
    y: np.ndarray,
    probability: np.ndarray,
) -> float:
    p = np.clip(probability, 1.0e-12, 1.0 - 1.0e-12)

    return -float(
        np.mean(
            y * np.log(p)
            + (1.0 - y) * np.log1p(-p)
        )
    )


def _fit_gate(
    roads: list[_Road],
    sequences: list[_Sequence],
    budget: _Budget | None = None,
    *,
    reserve: float = 0.0,
) -> _Gate:
    """Select the logistic/LightGBM mixture using group OOF log-loss.

    All input sequences are generated by road-disjoint upstream models.
    Each gate fold fits its own standardization and logistic coefficients.
    The final gate is refitted on all available road-level examples.
    """
    if not roads:
        return _Gate(None, None, None, -8.0)

    if len(roads) != len(sequences):
        raise ValueError("Gate roads and sequences must have equal length")

    y = np.asarray(
        [r.k >= 0 for r in roads],
        dtype=np.float64,
    )

    X = np.vstack([seq.gate_features for seq in sequences])
    X = np.ascontiguousarray(X, dtype=np.float64)

    logistic = _fit_logistic_gate(X, y)

    positives = int(y.sum())
    negatives = len(y) - positives

    if (
        len(roads) < 80
        or positives < 10
        or negatives < 2
        or logistic.coefficients is None
    ):
        return logistic

    if budget is None:
        budget = _Budget(
            deadline=float("inf"),
            fast=False,
        )

    gate_budget = budget.child(reserve)

    minimum_time = 0.50 if budget.fast else 0.75

    if gate_budget.remaining() < minimum_time:
        return logistic

    groups = np.asarray([r.group for r in roads], dtype=np.int64)
    unique_groups = len(np.unique(groups))

    if unique_groups < 3:
        return logistic

    n_splits = min(3, unique_groups)
    splitter = GroupKFold(n_splits=n_splits)

    p_logistic = np.empty(len(y), dtype=np.float64)
    p_lgb = np.empty(len(y), dtype=np.float64)
    covered = np.zeros(len(y), dtype=bool)

    try:
        for train, held in splitter.split(X, y, groups):
            gate_budget.check(0.12)

            y_train = y[train]

            if y_train.min() == y_train.max():
                return logistic

            fold_logistic = _fit_logistic_gate(
                X[train],
                y_train,
            )

            fold_lgb = _fit_lgb_gate(
                X[train],
                y_train,
                gate_budget,
            )

            p_logistic[held] = fold_logistic.predict_logistic(
                X[held]
            )
            p_lgb[held] = fold_lgb.predict(X[held])

            covered[held] = True

        if (
            not covered.all()
            or not np.isfinite(p_logistic).all()
            or not np.isfinite(p_lgb).all()
        ):
            return logistic

        best_weight = 0.0
        best_loss = np.inf

        for weight in _GATE_WEIGHT_GRID:
            probability = (
                (1.0 - weight) * p_logistic
                + weight * p_lgb
            )

            loss = _binary_log_loss(y, probability)

            # The ordered grid resolves ties toward the simpler gate.
            if loss < best_loss - 1.0e-12:
                best_loss = loss
                best_weight = weight

        if best_weight <= 0.0:
            return logistic

        gate_budget.check(0.10)

        final_lgb = _fit_lgb_gate(
            X,
            y,
            gate_budget,
        )

        logistic.lgb_model = final_lgb
        logistic.w_lgb = best_weight

        return logistic

    except _BudgetExpired:
        _LOG.debug(
            "Gate ensemble reached its deadline, using logistic regression"
        )
        return logistic

    except lgb.basic.LightGBMError:
        _LOG.warning(
            "LightGBM gate fitting failed, using logistic regression",
            exc_info=True,
        )
        return logistic


def _apply_gate(
    gate: _Gate,
    sequences: list[_Sequence],
) -> list[_Prediction]:
    if not sequences:
        return []

    X = np.vstack([seq.gate_features for seq in sequences])
    probabilities = np.clip(gate.predict(X), 1.0e-9, 1.0 - 1.0e-9)

    return [
        _Prediction(
            float(probability),
            seq.q_hazard,
            seq.q_localizer,
            seq.survival_failure,
        )
        for probability, seq in zip(
            probabilities,
            sequences,
            strict=True,
        )
    ]


def _predict_stack(
    stack: _Stack,
    roads: list[_Road],
) -> list[_Prediction]:
    if not roads:
        return []

    augmented = _augment(stack.stage1, roads)

    sequences = _stage_two_sequences(
        stack.stage2,
        roads,
        augmented,
    )

    return _apply_gate(stack.gate, sequences)


def _inner_crossfit(
    roads: list[_Road],
    budget: _Budget,
) -> tuple[list[_Road], list[np.ndarray]]:
    """Produce stage-one OOF inputs wholly inside a single outer group."""
    if not budget.use_dense_stage1:
        return list(roads), _augment(
            _empty_stage_one(enabled=False),
            roads,
        )

    halves = _split_groups(roads, 2)

    ordered: list[_Road] = []
    augmented: list[np.ndarray] = []

    for held_index in range(2):
        held = halves[held_index]

        if not held:
            continue

        training = halves[1 - held_index]

        stage = _fit_stage_one(
            training,
            budget,
            inner=True,
        )

        ordered.extend(held)
        augmented.extend(_augment(stage, held))

    return ordered, augmented


def _fit_stack(
    roads: list[_Road],
    names: tuple[str, ...],
    budget: _Budget,
) -> tuple[_Stack, list[_Prediction]]:
    """Train the stack with nested, group-disjoint OOF predictions.

    For outer fold C, stage two trains on A and B using stage-one models
    fitted on B and A respectively. The gate evaluated on C trains on
    predictions for A from B alone and B from A alone. Each single-fold
    stage-two model receives another level of cross-fitted stage-one inputs.

    Consequently, none of C's targets enter its validation gate,
    localizer, hazard model or dense regressors.
    """
    if not roads:
        raise ValueError("Cannot train a stack without roads")

    budget.check(0.15)

    folds = _split_groups(roads, 3)

    cross_meta: dict[tuple[int, int], list[np.ndarray]] = {}
    cross_sequences: dict[tuple[int, int], list[_Sequence]] = {}

    # A disabled dense stage has identical zero meta-features in every
    # fold, so its augmented matrices can be shared without label leakage.
    ablation_meta: dict[int, list[np.ndarray]] = {}

    if not budget.use_dense_stage1:
        disabled = _empty_stage_one(enabled=False)

        for index, fold in enumerate(folds):
            ablation_meta[index] = _augment(disabled, fold)

    for source in range(3):
        budget.check(0.15)

        source_roads = folds[source]

        if budget.use_dense_stage1:
            inner_roads, inner_augmented = _inner_crossfit(
                source_roads,
                budget,
            )
        else:
            inner_roads = source_roads
            inner_augmented = ablation_meta[source]

        inner_second = _fit_stage_two(
            inner_roads,
            inner_augmented,
            budget,
            inner=True,
        )

        del inner_roads, inner_augmented

        single_first = _fit_stage_one(
            source_roads,
            budget,
            inner=True,
        )

        for destination in range(3):
            if destination == source:
                continue

            budget.check(0.10)

            held = folds[destination]

            if budget.use_dense_stage1:
                augmented = _augment(single_first, held)
            else:
                augmented = ablation_meta[destination]

            cross_meta[source, destination] = augmented

            cross_sequences[source, destination] = (
                _stage_two_sequences(
                    inner_second,
                    held,
                    augmented,
                )
            )

        del single_first, inner_second

    oof_meta: dict[int, np.ndarray] = {}
    oof_sequences: dict[int, _Sequence] = {}
    oof_predictions: dict[int, _Prediction] = {}

    for held_index in range(3):
        held = folds[held_index]

        if not held:
            continue

        budget.check(0.15)

        a, b = [j for j in range(3) if j != held_index]

        training = folds[a] + folds[b]

        # Each directed fold pair is consumed by exactly one outer fit.
        training_meta = (
            cross_meta.pop((b, a))
            + cross_meta.pop((a, b))
        )

        training_sequences = (
            cross_sequences.pop((b, a))
            + cross_sequences.pop((a, b))
        )

        outer_gate = _fit_gate(
            training,
            training_sequences,
            budget,
            reserve=1.0 if budget.fast else 2.0,
        )

        del training_sequences

        outer_first = _fit_stage_one(
            training,
            budget,
        )

        if budget.use_dense_stage1:
            held_meta = _augment(outer_first, held)
        else:
            held_meta = ablation_meta[held_index]

        outer_second = _fit_stage_two(
            training,
            training_meta,
            budget,
        )

        del training_meta

        held_sequences = _stage_two_sequences(
            outer_second,
            held,
            held_meta,
        )

        held_predictions = _apply_gate(
            outer_gate,
            held_sequences,
        )

        for road, meta, seq, pred in zip(
            held,
            held_meta,
            held_sequences,
            held_predictions,
            strict=True,
        ):
            key = id(road)
            oof_meta[key] = meta
            oof_sequences[key] = seq
            oof_predictions[key] = pred

        del outer_first, outer_second, outer_gate

    del cross_meta, cross_sequences, ablation_meta

    budget.check(0.10)

    ordered_meta = [oof_meta[id(r)] for r in roads]
    ordered_sequences = [oof_sequences[id(r)] for r in roads]
    ordered_predictions = [oof_predictions[id(r)] for r in roads]

    del oof_sequences, oof_predictions

    # Fit the pointwise models before the optional nonlinear gate so
    # a tight remaining deadline can fall back to logistic regression.
    final_second = _fit_stage_two(
        roads,
        ordered_meta,
        budget,
    )

    del ordered_meta, oof_meta

    final_first = _fit_stage_one(
        roads,
        budget,
    )

    final_gate = _fit_gate(
        roads,
        ordered_sequences,
        budget,
        reserve=0.10,
    )

    stack = _Stack(
        stage1=final_first,
        stage2=final_second,
        gate=final_gate,
        feature_names=names,
    )

    return stack, ordered_predictions


def _physics_prediction(
    road: _Road,
    feature_names: tuple[str, ...],
) -> _Prediction:
    """Conservative deterministic fallback for an uninitialized model."""
    col = {name: i for i, name in enumerate(feature_names)}

    nominal = road.X[:, col["nominal_abs_ey_sim"]]
    aggressive = road.X[:, col["aggressive_abs_ey_sim"]]
    pinch = road.X[:, col["right_pinch"]]
    excess = road.X[:, col["aggressive_excess_integral8"]]

    drift = (
        0.40 * nominal.astype(np.float64)
        + 0.60 * aggressive.astype(np.float64)
    )

    evidence = (
        drift
        + 0.025 * excess
        + 1.0 * pinch
    )

    evidence = np.nan_to_num(
        evidence,
        nan=0.0,
        posinf=1.0e6,
        neginf=0.0,
    )

    probability = float(
        expit(1.7 * (float(evidence.max()) - 2.8))
    )

    local = np.maximum(evidence - 0.25, 0.0) ** 2
    h = 0.075 * expit(2.0 * (evidence - 2.5))

    log_survival = np.cumsum(np.log1p(-h))

    before = np.empty_like(h)
    before[0] = 1.0
    before[1:] = np.exp(log_survival[:-1])

    q_hazard = _normalize_mass(h * before)
    q_localizer = _normalize_mass(local, q_hazard)

    return _Prediction(
        probability,
        q_hazard,
        q_localizer,
        float(-np.expm1(log_survival[-1])),
    )


def _blend_prediction(
    pretrained: _Prediction | None,
    online: _Prediction | None,
    alpha: float,
) -> _Prediction:
    if pretrained is None:
        if online is None:
            raise ValueError("At least one prediction is required")
        return online

    if online is None or alpha <= 0.0:
        return pretrained

    if alpha >= 1.0:
        return online

    w_pre = (1.0 - alpha) * pretrained.probability
    w_online = alpha * online.probability
    probability = w_pre + w_online

    if probability <= 1.0e-15:
        w_pre = 1.0 - alpha
        w_online = alpha
        denominator = 1.0
    else:
        denominator = probability

    q_hazard = (
        w_pre * pretrained.q_hazard
        + w_online * online.q_hazard
    ) / denominator

    q_localizer = (
        w_pre * pretrained.q_localizer
        + w_online * online.q_localizer
    ) / denominator

    survival_failure = (
        (1.0 - alpha) * pretrained.survival_failure
        + alpha * online.survival_failure
    )

    return _Prediction(
        float(probability),
        q_hazard,
        q_localizer,
        float(survival_failure),
    )


def _conditional_mass(
    prediction: _Prediction,
    decoder: _Decoder,
) -> np.ndarray:
    w = decoder.localizer_weight

    mass = (
        (1.0 - w) * prediction.q_hazard
        + w * prediction.q_localizer
    )

    if decoder.gamma != 1.0:
        mass = np.power(
            np.maximum(mass, 0.0),
            decoder.gamma,
        )

    return _normalize_mass(mass)


def _conditional_median(mass: np.ndarray) -> int:
    cumulative = np.cumsum(mass, dtype=np.float64)

    if len(cumulative) == 0:
        return -1

    index = np.searchsorted(
        cumulative,
        0.5 * cumulative[-1],
        side="left",
    )

    return min(int(index), len(mass) - 1)


def _best_threshold(
    probabilities: np.ndarray,
    locations: np.ndarray,
    truth: np.ndarray,
    lengths: np.ndarray,
) -> tuple[float, float]:
    """Exact threshold sweep with equal F1 and localization weights."""
    n = len(probabilities)

    if n == 0:
        return 0.5, 0.0

    probabilities = np.clip(
        probabilities,
        1.0e-9,
        1.0 - 1.0e-9,
    )

    order = np.argsort(-probabilities, kind="stable")

    p = probabilities[order]
    y = truth[order]
    loc = locations[order]
    length = lengths[order]

    failed = y >= 0
    positives = int(failed.sum())

    if positives == 0:
        return 1.0, 1.0

    tp = np.concatenate(
        ([0.0], np.cumsum(failed, dtype=np.float64))
    )

    selected = np.arange(n + 1, dtype=np.float64)

    f1 = np.divide(
        2.0 * tp,
        selected + positives,
        out=np.zeros(n + 1, dtype=np.float64),
        where=(selected + positives) > 0,
    )

    # Initially every road is declared PASS. Turning on a true failure
    # replaces a unit false-negative loss with normalized index error.
    # Turning on a passing road adds a unit false-positive loss.
    normalized_error = np.abs(loc - y) / np.maximum(length - 1, 1)

    loss_change = np.where(
        failed,
        normalized_error - 1.0,
        1.0,
    )

    localization_loss = (
        positives
        + np.concatenate(([0.0], np.cumsum(loss_change)))
    ) / n

    score = 0.50 * f1 + 0.50 * (1.0 - localization_loss)

    valid = np.ones(n + 1, dtype=bool)

    if n > 1:
        valid[1:n] = p[:-1] > p[1:]

    score[~valid] = -np.inf

    best_score = float(score.max())
    candidates = np.flatnonzero(score >= best_score - 1.0e-12)

    thresholds = np.empty(n + 1, dtype=np.float64)
    thresholds[0] = 1.0
    thresholds[-1] = 0.0

    if n > 1:
        thresholds[1:n] = 0.5 * (p[:-1] + p[1:])

    best = int(
        candidates[
            np.argmin(np.abs(thresholds[candidates] - 0.5))
        ]
    )

    return float(thresholds[best]), best_score


def _batched_medians(
    q_hazard: np.ndarray,
    q_localizer: np.ndarray,
    starts: np.ndarray,
    lengths: np.ndarray,
    weight: float,
    gamma: float,
) -> np.ndarray:
    """Vectorized conditional medians for concatenated variable-length roads."""
    mass = (
        (1.0 - weight) * q_hazard
        + weight * q_localizer
    )

    if gamma != 1.0:
        np.maximum(mass, 0.0, out=mass)
        np.power(mass, gamma, out=mass)

    totals = np.add.reduceat(mass, starts)

    cumulative = np.cumsum(mass, dtype=np.float64)
    before = np.zeros(len(starts), dtype=np.float64)

    if len(starts) > 1:
        before[1:] = cumulative[starts[1:] - 1]

    target = before + 0.5 * totals

    absolute = np.searchsorted(
        cumulative,
        target,
        side="left",
    )

    locations = np.clip(
        absolute - starts,
        0,
        lengths - 1,
    )

    empty = totals <= 1.0e-15
    locations[empty] = (lengths[empty] - 1) // 2

    return locations


def _tune_decoder(
    roads: list[_Road],
    pretrained: list[_Prediction] | None,
    online: list[_Prediction] | None,
    *,
    base: _Decoder,
    threshold_only: bool = False,
    budget: _Budget | None = None,
) -> tuple[_Decoder, float]:
    if not roads:
        return base, 0.0

    if pretrained is None and online is None:
        return base, 0.0

    truth = np.asarray([r.k for r in roads], dtype=np.int64)
    lengths = np.asarray([r.n for r in roads], dtype=np.int64)

    starts = np.concatenate(
        ([0], np.cumsum(lengths[:-1]))
    ).astype(np.intp)

    if pretrained is None:
        alpha_grid = (1.0,)
    elif online is None:
        alpha_grid = (0.0,)
    else:
        alpha_grid = _ALPHA_GRID

    if threshold_only or np.count_nonzero(truth >= 0) < 8:
        weights = (base.localizer_weight,)
        powers = (base.gamma,)
    else:
        weights = tuple(
            dict.fromkeys(
                (base.localizer_weight,) + _LOCALIZER_GRID
            )
        )

        powers = tuple(
            dict.fromkeys((base.gamma,) + _GAMMA_GRID)
        )

    best = base
    best_score = -np.inf
    best_preference = np.inf

    for alpha in alpha_grid:
        if (
            budget is not None
            and budget.remaining() < 0.04
            and np.isfinite(best_score)
        ):
            break

        if pretrained is None:
            predictions = online
        elif online is None:
            predictions = pretrained
        else:
            predictions = [
                _blend_prediction(p, o, alpha)
                for p, o in zip(
                    pretrained,
                    online,
                    strict=True,
                )
            ]

        probabilities = np.asarray(
            [p.probability for p in predictions],
            dtype=np.float64,
        )

        q_hazard = np.concatenate(
            [p.q_hazard for p in predictions]
        )

        q_localizer = np.concatenate(
            [p.q_localizer for p in predictions]
        )

        for weight in weights:
            for gamma in powers:
                if (
                    budget is not None
                    and budget.remaining() < 0.025
                    and np.isfinite(best_score)
                ):
                    return best, float(best_score)

                locations = _batched_medians(
                    q_hazard,
                    q_localizer,
                    starts,
                    lengths,
                    weight,
                    gamma,
                )

                tau, score = _best_threshold(
                    probabilities,
                    locations,
                    truth,
                    lengths,
                )

                preference = (
                    abs(alpha - base.alpha)
                    + 0.1 * abs(weight - base.localizer_weight)
                    + 0.05 * abs(gamma - base.gamma)
                    + 0.01 * abs(tau - 0.5)
                )

                if (
                    score > best_score + 1.0e-12
                    or (
                        abs(score - best_score) <= 1.0e-12
                        and preference < best_preference
                    )
                ):
                    best = _Decoder(
                        tau=tau,
                        alpha=alpha,
                        localizer_weight=weight,
                        gamma=gamma,
                    )
                    best_score = score
                    best_preference = preference

    return best, float(best_score)


class LaneCut27Model:
    """Pretrained and online LaneCut27 model with atomic inference snapshots.

    fast_mode selects compact offline training settings. Online adaptation
    always uses the compact settings.

    use_dense_stage1 enables three dense trajectory regressors. Disabling
    it bypasses all dense trees and zeros the complete meta-feature block.

    use_noisy_has_failed enables the reported-label ablation. Executions
    explicitly reported as passing receive k=-1 even when the official
    geometric target identifies an OOB event.

    fit_pretrained saves to lanecut27.pkl.gz by default. Pass path=None to
    retain the trained model entirely in memory.

    load returns a new LaneCut27Model. Only load trusted pickle artifacts.
    """

    def __init__(
        self,
        *,
        fast_mode: bool = False,
        use_dense_stage1: bool = True,
        use_noisy_has_failed: bool = False,
    ):
        self.fast_mode = bool(fast_mode)
        self.use_dense_stage1 = bool(use_dense_stage1)
        self.use_noisy_has_failed = bool(use_noisy_has_failed)

        decoder = _Decoder()

        self._state = _State(
            pretrained=None,
            online=None,
            pretrained_decoder=decoder,
            decoder=decoder,
        )

        self.training_info: dict = {}

    @property
    def tau(self) -> float:
        return self._state.decoder.tau

    @property
    def alpha(self) -> float:
        return self._state.decoder.alpha

    @property
    def oob_threshold(self) -> float:
        return self._state.oob_threshold

    @property
    def has_pretrained(self) -> bool:
        return self._state.pretrained is not None

    @property
    def has_online(self) -> bool:
        return self._state.online is not None

    def fit_pretrained(
        self,
        executions_list,
        time_budget_sec: float = 180.0,
        path: str | os.PathLike | None = "lanecut27.pkl.gz",
    ) -> LaneCut27Model:
        """Fit the offline stack and tune its decoder on nested OOF outputs."""
        if (
            not np.isfinite(time_budget_sec)
            or time_budget_sec <= 0.0
        ):
            raise ValueError("time_budget_sec must be positive and finite")

        started = time.perf_counter()

        budget = _Budget(
            deadline=started + float(time_budget_sec),
            fast=self.fast_mode,
            use_dense_stage1=self.use_dense_stage1,
        )

        records = _read_executions(executions_list)

        if not records:
            raise ValueError("Pretraining requires at least one execution")

        try:
            roads, names, threshold = _prepare_training(
                records,
                budget,
                check_threshold=False,
                use_noisy_has_failed=self.use_noisy_has_failed,
            )

            del records

            n_oob = sum(r.k >= 0 for r in roads)
            n_groups = len({r.group for r in roads})

            if n_oob == 0:
                stack = _Stack(
                    stage1=_fit_stage_one(roads, budget),
                    stage2=_StageTwo(
                        _Tree(None, 0.0, True),
                        _Tree(None, 0.0),
                    ),
                    gate=_Gate(None, None, None, -20.0),
                    feature_names=names,
                )

                decoder = _Decoder(tau=1.0)
                score = 1.0

            else:
                stack, predictions = _fit_stack(
                    roads,
                    names,
                    budget,
                )

                decoder, score = _tune_decoder(
                    roads,
                    predictions,
                    None,
                    base=_Decoder(),
                    budget=budget,
                )

        except _BudgetExpired as exc:
            raise TimeoutError(
                "Pretraining exceeded its time budget. "
                "The previous model remains available. "
                "Increase time_budget_sec or construct the model "
                "with fast_mode=True."
            ) from exc

        self._state = _State(
            pretrained=stack,
            online=None,
            pretrained_decoder=decoder,
            decoder=decoder,
            oob_threshold=threshold,
        )

        self.training_info = {
            "mode": "pretrained",
            "roads": len(roads),
            "groups": n_groups,
            "oob_roads": n_oob,
            "feature_count": len(names),
            "meta_feature_count": _META_WIDTH,
            "fast_mode": self.fast_mode,
            "use_dense_stage1": self.use_dense_stage1,
            "use_noisy_has_failed": self.use_noisy_has_failed,
            "gate_w_lgb": stack.gate.w_lgb,
            "oof_score": score,
            "tau": decoder.tau,
            "alpha": decoder.alpha,
            "gamma": decoder.gamma,
            "localizer_weight": decoder.localizer_weight,
            "oob_threshold": threshold,
            "elapsed_sec": time.perf_counter() - started,
        }

        if path is not None:
            self.save(path)

        _LOG.info("LaneCut27 pretraining completed: %s", self.training_info)

        return self

    def adapt_online(
        self,
        executions_list,
        time_budget_sec: float = 12.0,
    ) -> LaneCut27Model:
        """Adapt to a streamed campaign while preserving pretrained weights."""
        if (
            not np.isfinite(time_budget_sec)
            or time_budget_sec <= 0.0
        ):
            raise ValueError("time_budget_sec must be positive and finite")

        started = time.perf_counter()

        # Count parsing, geometry extraction, pretrained inference and
        # decoder calibration against the same initialization deadline.
        budget = _Budget(
            deadline=started + min(
                float(time_budget_sec),
                _ONLINE_TARGET_SEC,
            ),
            fast=True,
            use_dense_stage1=self.use_dense_stage1,
        )

        previous = self._state
        pretrained = previous.pretrained
        base = previous.pretrained_decoder

        records = _read_executions(executions_list)

        if not records:
            self._state = _State(
                pretrained=pretrained,
                online=None,
                pretrained_decoder=base,
                decoder=base,
                oob_threshold=0.5,
            )

            self.training_info = {
                "mode": "empty_stream",
                "roads": 0,
                "oob_roads": 0,
                "use_dense_stage1": self.use_dense_stage1,
                "use_noisy_has_failed": self.use_noisy_has_failed,
                "elapsed_sec": time.perf_counter() - started,
            }

            return self

        try:
            roads, names, threshold = _prepare_training(
                records,
                budget,
                check_threshold=False,
                use_noisy_has_failed=self.use_noisy_has_failed,
            )

        except _BudgetExpired:
            self._state = _State(
                pretrained=pretrained,
                online=None,
                pretrained_decoder=base,
                decoder=base,
                oob_threshold=0.5,
            )

            self.training_info = {
                "mode": "timeout_preparation",
                "roads": len(records),
                "groups": len({r.group for r in records}),
                "oob_roads": None,
                "use_dense_stage1": self.use_dense_stage1,
                "use_noisy_has_failed": self.use_noisy_has_failed,
                "timed_out": True,
                "elapsed_sec": time.perf_counter() - started,
            }

            _LOG.warning(
                "Online preparation reached its cooperative deadline. "
                "Retaining pretrained weights and decoder."
            )

            return self

        del records

        if (
            pretrained is not None
            and pretrained.feature_names != names
        ):
            raise ValueError(
                "Pretrained feature schema does not match physics.py"
            )

        n = len(roads)
        n_oob = sum(r.k >= 0 for r in roads)
        n_groups = len({r.group for r in roads})

        online = None
        online_oof = None
        pre_predictions = None
        score = None
        mode = "threshold_calibration"
        timed_out = False

        enough_data = (
            n >= 60
            and n_oob >= 10
            and n_groups >= 3
        )

        if n_oob == 0:
            decoder = _Decoder(
                tau=1.0,
                alpha=0.0,
                localizer_weight=base.localizer_weight,
                gamma=base.gamma,
            )

            score = 1.0
            mode = "all_pass"

        elif n < 5:
            decoder = base
            mode = "small_stream"

        else:
            if pretrained is not None:
                pre_predictions = _predict_stack(
                    pretrained,
                    roads,
                )

            if enough_data and budget.remaining() > 0.50:
                training_budget = budget.child(
                    _ONLINE_DECODER_RESERVE_SEC
                )

                try:
                    online, online_oof = _fit_stack(
                        roads,
                        names,
                        training_budget,
                    )

                    mode = (
                        "pretrained_online_blend"
                        if pretrained is not None
                        else "online_only"
                    )

                except _BudgetExpired:
                    online = None
                    online_oof = None
                    timed_out = True
                    mode = "timeout_calibration"

                    _LOG.warning(
                        "Online training reached its cooperative deadline. "
                        "Retaining pretrained weights and calibrating "
                        "the decoder."
                    )

            if pre_predictions is None and online_oof is None:
                pre_predictions = [
                    _physics_prediction(road, names)
                    for road in roads
                ]

                if not timed_out:
                    mode = "physics_calibration"

            if online_oof is not None:
                decoder, score = _tune_decoder(
                    roads,
                    pre_predictions,
                    online_oof,
                    base=base,
                    budget=budget,
                )

            else:
                decoder, score = _tune_decoder(
                    roads,
                    pre_predictions,
                    None,
                    base=base,
                    threshold_only=True,
                    budget=budget,
                )

        if online is None and decoder.alpha != 0.0:
            decoder = _Decoder(
                tau=decoder.tau,
                alpha=0.0,
                localizer_weight=decoder.localizer_weight,
                gamma=decoder.gamma,
            )

        self._state = _State(
            pretrained=pretrained,
            online=online,
            pretrained_decoder=base,
            decoder=decoder,
            oob_threshold=threshold,
        )

        self.training_info = {
            "mode": mode,
            "roads": n,
            "groups": n_groups,
            "oob_roads": n_oob,
            "feature_count": len(names),
            "meta_feature_count": _META_WIDTH,
            "fast_mode": True,
            "use_dense_stage1": self.use_dense_stage1,
            "use_noisy_has_failed": self.use_noisy_has_failed,
            "gate_w_lgb": (
                online.gate.w_lgb
                if online is not None
                else (
                    pretrained.gate.w_lgb
                    if pretrained is not None
                    else 0.0
                )
            ),
            "oof_score": score,
            "tau": decoder.tau,
            "alpha": decoder.alpha,
            "gamma": decoder.gamma,
            "localizer_weight": decoder.localizer_weight,
            "oob_threshold": threshold,
            "timed_out": timed_out,
            "elapsed_sec": time.perf_counter() - started,
        }

        _LOG.info("LaneCut27 adaptation completed: %s", self.training_info)

        return self

    def predict_one(
        self,
        road_points: np.ndarray,
    ) -> tuple[int, dict]:
        """Predict the first OOB road index and return inference diagnostics."""
        snapshot = self._state
        decoder = snapshot.decoder

        road_xy = _as_xy(road_points)

        if len(road_xy) == 0:
            return -1, {
                "p_fail": 0.0,
                "tau": decoder.tau,
                "alpha": decoder.alpha,
                "reason": "empty_road",
            }

        if decoder.tau >= 1.0:
            return -1, {
                "p_fail": 0.0,
                "tau": decoder.tau,
                "alpha": decoder.alpha,
                "reason": "all_pass_calibration",
            }

        features = extract_road_features(road_xy)
        names = tuple(features["feature_names"])
        road = _make_road(features)

        pre_prediction = None
        online_prediction = None

        if (
            snapshot.pretrained is not None
            and (
                snapshot.online is None
                or decoder.alpha < 1.0
            )
        ):
            if snapshot.pretrained.feature_names != names:
                raise ValueError(
                    "Pretrained feature schema mismatch"
                )

            pre_prediction = _predict_stack(
                snapshot.pretrained,
                [road],
            )[0]

        if (
            snapshot.online is not None
            and (
                snapshot.pretrained is None
                or decoder.alpha > 0.0
            )
        ):
            if snapshot.online.feature_names != names:
                raise ValueError("Online feature schema mismatch")

            online_prediction = _predict_stack(
                snapshot.online,
                [road],
            )[0]

        if pre_prediction is None and online_prediction is None:
            pre_prediction = _physics_prediction(road, names)

        prediction = _blend_prediction(
            pre_prediction,
            online_prediction,
            decoder.alpha,
        )

        q = _conditional_mass(prediction, decoder)

        median = _conditional_median(q)

        p_fail = float(
            np.clip(prediction.probability, 0.0, 1.0)
        )

        predicted_id = (
            median if p_fail >= decoder.tau else -1
        )

        if predicted_id >= 0:
            predicted_id = min(
                max(int(predicted_id), 0),
                road.n - 1,
            )

        diagnostics = {
            "p_fail": p_fail,
            "tau": decoder.tau,
            "alpha": decoder.alpha,
            "gamma": decoder.gamma,
            "localizer_weight": decoder.localizer_weight,
            "survival_failure": prediction.survival_failure,
            "conditional_median": median,
            "conditional_mode": int(np.argmax(q)),
            "conditional_peak_probability": float(q.max()),
            "road_length": float(road.s[-1]),
            "road_points": road.n,
            "oob_threshold": snapshot.oob_threshold,
            "has_pretrained": snapshot.pretrained is not None,
            "has_online": snapshot.online is not None,
            "use_dense_stage1": self.use_dense_stage1,
            "use_noisy_has_failed": self.use_noisy_has_failed,
        }

        return int(predicted_id), diagnostics

    def save(
        self,
        path: str | os.PathLike,
    ) -> None:
        """Atomically save a compact, reproducibly compressed model artifact."""
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)

        artifact = {
            "format_version": _FORMAT_VERSION,
            "fast_mode": self.fast_mode,
            "use_dense_stage1": self.use_dense_stage1,
            "use_noisy_has_failed": self.use_noisy_has_failed,
            "meta_feature_count": _META_WIDTH,
            "state": self._state,
            "training_info": {
                key: value
                for key, value in self.training_info.items()
                if key != "elapsed_sec"
            },
        }

        fd, temporary = tempfile.mkstemp(
            prefix=f".{destination.name}.",
            suffix=".tmp",
            dir=destination.parent,
        )

        try:
            with os.fdopen(fd, "wb") as raw:
                with gzip.GzipFile(
                    filename="",
                    fileobj=raw,
                    mode="wb",
                    compresslevel=4,
                    mtime=0,
                ) as compressed:
                    pickle.dump(
                        artifact,
                        compressed,
                        protocol=5,
                    )

                raw.flush()
                os.fsync(raw.fileno())

            os.replace(temporary, destination)

        except BaseException:
            try:
                os.unlink(temporary)
            except FileNotFoundError:
                pass
            raise

    @classmethod
    def load(
        cls,
        path: str | os.PathLike,
    ) -> LaneCut27Model:
        """Load a trusted LaneCut27 v2 gzip-pickle artifact."""
        with gzip.open(path, "rb") as stream:
            artifact = pickle.load(stream)

        if not isinstance(artifact, dict):
            raise ValueError("Invalid LaneCut27 model artifact")

        if artifact.get("format_version") != _FORMAT_VERSION:
            raise ValueError(
                "Unsupported LaneCut27 model format. "
                "Retrain the artifact using LaneCut27 v2."
            )

        if artifact.get("meta_feature_count") != _META_WIDTH:
            raise ValueError("Incompatible LaneCut27 meta-feature schema")

        state = artifact.get("state")

        if not isinstance(state, _State):
            raise ValueError("Invalid LaneCut27 inference state")

        model = cls(
            fast_mode=bool(artifact.get("fast_mode", False)),
            use_dense_stage1=bool(
                artifact.get("use_dense_stage1", True)
            ),
            use_noisy_has_failed=bool(
                artifact.get("use_noisy_has_failed", False)
            ),
        )

        for stack in (state.pretrained, state.online):
            if stack is None:
                continue

            if not isinstance(stack, _Stack):
                raise ValueError("Invalid LaneCut27 model stack")

            if stack.stage1.enabled != model.use_dense_stage1:
                raise ValueError(
                    "Inconsistent LaneCut27 dense-stage configuration"
                )

            if not 0.0 <= stack.gate.w_lgb <= 1.0:
                raise ValueError("Invalid LaneCut27 gate blend weight")

            if (
                stack.gate.w_lgb > 0.0
                and stack.gate.lgb_model is None
            ):
                raise ValueError("Missing LaneCut27 nonlinear gate")

        model._state = state
        model.training_info = dict(
            artifact.get("training_info", {})
        )

        return model


class LaneCut27Service:
    """gRPC-compatible implementation of the official minimizer RPC methods.

    Pass the generated interface_2027_pb2 module as messages. Register this
    instance with the generated add_*Servicer_to_server function in the
    competition server entry point.
    """

    def __init__(
        self,
        messages,
        model: LaneCut27Model | None = None,
        *,
        initialize_budget_sec: float = 12.0,
    ):
        self.messages = messages
        self.model = model if model is not None else LaneCut27Model()
        self.initialize_budget_sec = float(initialize_budget_sec)

    def Name(self, request, context):
        return self.messages.NameReply(name="LaneCut27")

    def Initialize(self, request_iterator, context):
        self.model.adapt_online(
            request_iterator,
            time_budget_sec=self.initialize_budget_sec,
        )

        return self.messages.InitializationReply(ok=True)

    def Minimize(self, request, context):
        predicted_id, _ = self.model.predict_one(
            request.roadPoints
        )

        return self.messages.MinimizationReply(
            testId=request.testId,
            roadPoint=int(predicted_id),
        )
