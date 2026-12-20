"""Curve-danger strategy: straights are safe, curves are where the driver is tested.

The idea, in plain words:

* On a straight the autopilot keeps its lane, so we never predict an OOB there
  on purpose. All the risk is in the **curves**: how sharp they are, how much
  the road turns, whether the car arrives fast (after a long straight), and
  whether the curve comes right after another one (an S-bend gives the car no
  calm straight to settle).
* Every test has a different road, so we cannot memorize places. We learn
  **shape patterns** instead: a per-road-point "danger" model that sees only the
  local geometry around the point.

How it works:

1. ``find_curves`` splits the road into curves using the curvature profile.
2. ``point_features`` describes every road point by its curve: inside a curve
   or not, how deep into it (entry), how far from its end (exit), sharpness,
   direction, turn angle so far, straight length before the curve (speed
   proxy), and the gap to and direction of the previous curve.
3. A logistic **hazard** model gives ``h[i]``: the probability that the car
   first leaves the lane at point ``i``, given it was still in lane before.
   ``fit`` learns it from the ``Initialize`` executions. Without ``Initialize``,
   weights fitted offline on SensoDat ``campaign_11_frenetic`` are used.
4. From the hazards we get the probability that the *first* OOB is at each
   point, ``P_first[i] = h[i] * prod_{j<i}(1 - h[j])``, and the probability that
   the test passes, ``prod_j (1 - h[j])``. Only the first OOB matters because
   the simulation stops there.
5. Two decisions, matching how we read the rules' "accuracy" (no tolerance is
   published, so the closer to the true point, the better):

   * **Fail or pass?** We predict a failure when ``P(fail) = 1 - P(pass)``
     reaches ``decision_threshold``, else we answer ``-1``. ``fit`` tunes that
     threshold to make the most right pass/fail decisions on the training data.
   * **Where?** We answer the **median** of ``P(first OOB at i | fail)``. The
     median is the answer with the smallest expected distance to the true point.
     The likeliest point (the mode) is only best when nothing but an exact hit
     counts.

6. One check comes first and needs no model: if the car's start position is
   already outside the evaluator's lane polygon, the answer is the road point
   nearest to it (see :mod:`sdc_minimizer.road_start`). ``fit`` leaves those
   roads out of the hazard model's training.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import NDArray

from sdc_minimizer.config import Settings
from sdc_minimizer.domain import Points, Road, TestExecution
from sdc_minimizer.geometry import NO_OOB, cumulative_length, first_oob_road_index, menger_curvature
from sdc_minimizer.road_start import start_outside_lane
from sdc_minimizer.strategies.base import Strategy

logger = logging.getLogger(__name__)

#: Neighbours on each side for the curvature. SensoDat has a point every ~0.9 m.
CURVATURE_WINDOW = 3
#: A point belongs to a curve when its turn radius is below this (metres).
CURVE_RADIUS_M = 60.0
#: Same-direction curve pieces closer than this many points are one curve.
MERGE_GAP_POINTS = 2
#: Shorter curve pieces are noise.
MIN_CURVE_POINTS = 3
#: Points after a curve's end that still count as its exit zone.
EXIT_ZONE_POINTS = 6
#: Two curves closer than this (metres) are "consecutive": no calm straight between.
CONSECUTIVE_GAP_M = 15.0
#: L2 regularization of the logistic hazard model.
L2_PENALTY = 1.0


@dataclass(frozen=True)
class Curve:
    """One curve of the road, as a range of road-point indices.

    Attributes:
        start: First index inside the curve (the entry).
        end: Last index inside the curve (the exit).
        direction: ``+1`` for a left turn, ``-1`` for a right turn.
        apex: Index of the sharpest point.
        min_radius_m: Turn radius at the apex.
        turn_deg: How much the heading changes over the curve, in degrees.
    """

    start: int
    end: int
    direction: int
    apex: int
    min_radius_m: float
    turn_deg: float


FEATURE_NAMES: tuple[str, ...] = (
    "in_curve",  # 1 inside a curve or its exit zone, else 0
    "sharpness",  # 10 / radius at the point (0 on straights)
    "sharpness_ahead",  # 10 / smallest radius in the next 10 points
    "curve_sharpness",  # 10 / radius at the apex of the current curve
    "right_turn",  # 1 in a right turn (the lane is on the right)
    "entry_depth",  # points since the curve start / 10
    "exit_distance",  # points until the curve end / 10 (negative in the exit zone)
    "turn_so_far",  # heading change since the curve start / 90 degrees
    "curve_turn",  # total heading change of the current curve / 90 degrees
    "straight_before",  # metres of straight before the curve / 50 (speed proxy)
    "consecutive",  # 1 if the previous curve ended less than 15 m before
    "s_bend",  # 1 if that previous close curve turned the other way
    "prev_turn",  # total heading change of the previous curve / 90 degrees
    "position",  # distance from the start / 100 m (the car speeds up)
    "curve_index",  # how many curves came before / 3
    # Radius classes of the current curve. On SensoDat the share of curves the
    # car fails in rises steeply as the radius drops to ~18 m and is flat below.
    "radius_below_16",  # 1 if the curve's apex radius is below 16 m
    "radius_16_18",
    "radius_18_20",
    "radius_20_25",
)

#: Upper bounds (metres) of the radius classes above, in the same order.
RADIUS_CLASSES_M: tuple[float, ...] = (16.0, 18.0, 20.0, 25.0)

# Weights fitted on all 866 tests of SensoDat campaign_11_frenetic (OOB 0.5;
# fit leaves out the 5 roads where the car starts outside the lane), used when
# Initialize is never called. Order: intercept, then FEATURE_NAMES,
# applied to standardized features (see _FALLBACK_MEAN / _FALLBACK_STD).
# Regenerate with: uv run python -m sdc_minimizer.strategies.curve_danger
_FALLBACK_WEIGHTS: tuple[float, ...] = (
    -7.3271, -1.35803, 0.898798, -0.318137, 0.294071, 0.531713, 0.068932, -0.585085,
    -0.334478, 0.554947, 0.358151, 0.0650176, 0.0651542, -0.0901784, -0.019623, 0.666152,
    0.781505, 0.762268, 0.492925, 0.3959,
)  # fmt: skip
_FALLBACK_MEAN: tuple[float, ...] = (
    0.764665, 0.27368, 0.349219, 0.398487, 0.366377, 2.16494, 1.94268, 0.46741, 0.893876,
    0.208722, 0.297382, 0.209907, 0.333228, 0.809399, 0.308934, 0.206547, 0.152064,
    0.106466, 0.131518,
)  # fmt: skip
_FALLBACK_STD: tuple[float, ...] = (
    0.424208, 0.177046, 0.170602, 0.253865, 0.481814, 2.5591, 2.62084, 0.577986, 0.855072,
    0.219639, 0.457106, 0.407242, 0.534685, 0.510806, 0.379773, 0.404828, 0.359083,
    0.308433, 0.337966,
)  # fmt: skip
# P(fail) from which a failure is predicted: the most right pass/fail decisions
# on that same data.
_FALLBACK_THRESHOLD: float = 0.53682


def heading_change(points: Points) -> NDArray[np.float64]:
    """Return the signed heading change (radians) at every point; 0 at the ends."""
    n = len(points)
    turn = np.zeros(n)
    if n < 3:
        return turn
    d = np.diff(points, axis=0)
    heading = np.arctan2(d[:, 1], d[:, 0])
    delta = np.diff(heading)
    turn[1 : n - 1] = (delta + np.pi) % (2 * np.pi) - np.pi
    return turn


def find_curves(points: Points) -> tuple[NDArray[np.float64], list[Curve]]:
    """Split the road into curves.

    Returns:
        The signed curvature at every point (1/m, positive = left) and the curves
        in driving order.
    """
    curvature = menger_curvature(points, CURVATURE_WINDOW)
    n = len(curvature)
    sign = np.sign(curvature) * (np.abs(curvature) > 1.0 / CURVE_RADIUS_M)
    pieces: list[list[int]] = []
    i = 0
    while i < n:
        if sign[i] == 0:
            i += 1
            continue
        j = i
        while j + 1 < n and sign[j + 1] == sign[i]:
            j += 1
        if pieces and pieces[-1][2] == sign[i] and i - pieces[-1][1] - 1 <= MERGE_GAP_POINTS:
            pieces[-1][1] = j
        else:
            pieces.append([i, j, int(sign[i])])
        i = j + 1

    turn = heading_change(points)
    curves = []
    for start, end, direction in pieces:
        if end - start + 1 < MIN_CURVE_POINTS:
            continue
        apex = start + int(np.argmax(np.abs(curvature[start : end + 1])))
        curves.append(
            Curve(
                start=start,
                end=end,
                direction=direction,
                apex=apex,
                min_radius_m=float(1.0 / max(abs(curvature[apex]), 1e-9)),
                turn_deg=float(np.degrees(abs(turn[start : end + 1].sum()))),
            )
        )
    return curvature, curves


def curve_zones(curves: Sequence[Curve], n: int) -> Iterator[tuple[Curve, NDArray[np.int64]]]:
    """Yield every curve with its zone: the curve's points plus its exit zone.

    The exit zone is the ``EXIT_ZONE_POINTS`` points after the curve's end, cut
    where the next curve starts. ``n`` is the number of road points.
    """
    for index, curve in enumerate(curves):
        last = min(n - 1, curve.end + EXIT_ZONE_POINTS)
        if index + 1 < len(curves):
            last = min(last, curves[index + 1].start - 1)
        yield curve, np.arange(curve.start, last + 1)


def point_features(
    points: Points, found: tuple[NDArray[np.float64], list[Curve]] | None = None
) -> NDArray[np.float64]:
    """Return an ``(n, len(FEATURE_NAMES))`` matrix describing every road point.

    Args:
        points: The road points.
        found: ``find_curves(points)``, if the caller has already computed it.
    """
    n = len(points)
    features = np.zeros((n, len(FEATURE_NAMES)))
    if n < 2 * CURVATURE_WINDOW + 1:
        return features
    curvature, curves = find_curves(points) if found is None else found
    sharp = 10.0 * np.abs(curvature)
    s = cumulative_length(points)
    turn = np.abs(heading_change(points))
    col = {name: k for k, name in enumerate(FEATURE_NAMES)}

    # The sharpest of the point and the next 10 (fewer at the end of the road).
    ahead = sliding_window_view(np.concatenate([sharp, np.full(10, -np.inf)]), 11).max(axis=1)
    features[:, col["sharpness"]] = sharp
    features[:, col["sharpness_ahead"]] = ahead
    features[:, col["position"]] = s / 100.0

    previous_end_s = 0.0
    previous: Curve | None = None
    for index, (curve, zone) in enumerate(curve_zones(curves, n)):
        straight_m = s[curve.start] - previous_end_s
        close = previous is not None and straight_m < CONSECUTIVE_GAP_M
        features[zone, col["in_curve"]] = 1.0
        features[zone, col["curve_sharpness"]] = 10.0 / curve.min_radius_m
        features[zone, col["right_turn"]] = 1.0 if curve.direction < 0 else 0.0
        features[zone, col["entry_depth"]] = (zone - curve.start) / 10.0
        features[zone, col["exit_distance"]] = (curve.end - zone) / 10.0
        features[zone, col["turn_so_far"]] = np.degrees(np.cumsum(turn[zone])) / 90.0
        features[zone, col["curve_turn"]] = curve.turn_deg / 90.0
        features[zone, col["straight_before"]] = straight_m / 50.0
        features[zone, col["consecutive"]] = 1.0 if close else 0.0
        features[zone, col["s_bend"]] = (
            1.0 if close and previous is not None and previous.direction != curve.direction else 0.0
        )
        features[zone, col["prev_turn"]] = previous.turn_deg / 90.0 if previous else 0.0
        features[zone, col["curve_index"]] = index / 3.0
        radius_class = int(np.searchsorted(RADIUS_CLASSES_M, curve.min_radius_m, side="right"))
        if radius_class < len(RADIUS_CLASSES_M):
            features[zone, col["radius_below_16"] + radius_class] = 1.0
        previous_end_s = s[curve.end]
        previous = curve
    return features


def _sigmoid(z: NDArray[np.float64]) -> NDArray[np.float64]:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def fit_logistic(
    x: NDArray[np.float64], y: NDArray[np.float64], l2: float = L2_PENALTY, iterations: int = 50
) -> NDArray[np.float64]:
    """Fit an L2-regularized logistic regression with Newton's method.

    ``x`` must already contain the intercept column. Returns the weights.
    """
    weights = np.zeros(x.shape[1])
    penalty = np.full(x.shape[1], l2)
    penalty[0] = 0.0  # do not shrink the intercept
    for _ in range(iterations):
        p = _sigmoid(x @ weights)
        gradient = x.T @ (p - y) + penalty * weights
        hessian = (x * (p * (1 - p))[:, None]).T @ x + np.diag(penalty + 1e-9)
        step = np.linalg.solve(hessian, gradient)
        weights -= step
        if np.max(np.abs(step)) < 1e-6:
            break
    return weights


def first_oob_distribution(hazard: NDArray[np.float64]) -> tuple[NDArray[np.float64], float]:
    """Turn per-point hazards into ``(P(first OOB at i) for each i, P(pass))``."""
    survive_before = np.concatenate(([1.0], np.cumprod(1.0 - hazard)[:-1]))
    p_first = hazard * survive_before
    p_pass = float(np.prod(1.0 - hazard))
    return p_first, p_pass


def median_index(p_first: NDArray[np.float64]) -> int:
    """Return the median of ``P(first OOB at i | the test fails)``.

    Of all answers, the median has the smallest expected distance
    ``|answer - true index|``. Example: with 30 % of the probability on point 1
    and 25 % on each of points 4 and 5, the likeliest point is 1, but 4 is
    closer to the truth on average.
    """
    total = float(p_first.sum())
    if total <= 0.0:
        return int(np.argmax(p_first))
    cdf = np.cumsum(p_first) / total
    return min(int(np.searchsorted(cdf, 0.5)), len(p_first) - 1)


class CurveDanger(Strategy):
    """Learn how dangerous each curve point is; answer the median exit point or ``-1``."""

    name = "curve_danger"
    description = (
        "Hazard model on curve shape (sharpness, entry/exit, S-bends); "
        "predicts a failure when it is the likelier outcome."
    )

    def __init__(self, settings: Settings | None = None) -> None:
        super().__init__(settings)
        self.use_builtin_model()

    def use_builtin_model(self) -> None:
        """Use the hazard model fitted offline on SensoDat (``_FALLBACK_WEIGHTS``)."""
        self.weights = np.array(_FALLBACK_WEIGHTS)
        self.mean = np.array(_FALLBACK_MEAN)
        self.std = np.array(_FALLBACK_STD)
        self.decision_threshold = _FALLBACK_THRESHOLD

    @property
    def is_trained(self) -> bool:
        """Whether a hazard model is available (fitted or the built-in fallback)."""
        return len(self.mean) > 0 and len(self.weights) == len(self.mean) + 1

    def point_features(self, points: Points) -> NDArray[np.float64]:
        """Return the hazard model's inputs at every road point.

        Subclasses override this to give the hazard model more inputs; ``fit``
        and ``predict`` use whatever it returns.
        """
        return point_features(points)

    def hazard(self, points: Points) -> NDArray[np.float64]:
        """Return the per-point hazard ``h[i]`` for a road."""
        x = (self.point_features(points) - self.mean) / self.std
        return _sigmoid(self.weights[0] + x @ self.weights[1:])

    def start_answer(self, points: Points) -> int | None:
        """Return the answer if the car starts outside the lane, else ``None``.

        See :func:`~sdc_minimizer.road_start.start_outside_lane`.
        """
        return start_outside_lane(points, oob_threshold=self.settings.oob_threshold)

    def fit(self, executions: Sequence[TestExecution]) -> None:
        """Fit the hazard model and the decision threshold on executed tests."""
        usable = [e for e in executions if len(e.road) >= 2 * CURVATURE_WINDOW + 1]
        if not usable:
            logger.warning("%s: no usable training data; keeping defaults", self.name)
            return
        threshold = self.settings.oob_threshold
        labels = [
            first_oob_road_index(e.road.points, e.trajectory.points, threshold) for e in usable
        ]
        self.fit_hazard(usable, labels)

    def fit_hazard(self, executions: Sequence[TestExecution], labels: Sequence[int]) -> None:
        """Fit the hazard model and the decision threshold, given each test's true answer.

        Roads where the car starts outside the lane are answered by
        :meth:`start_answer`, so the hazard model does not learn from them.

        Args:
            executions: Executed tests whose roads are long enough for ``point_features``.
            labels: The official answer of each test: first-OOB road index or ``-1``.
        """
        kept = [self.start_answer(e.road.points) is None for e in executions]
        if not all(kept):
            logger.info(
                "%s: the car starts outside the lane on %d training roads; "
                "the start rule answers those",
                self.name,
                len(kept) - sum(kept),
            )
        executions = [e for e, keep in zip(executions, kept, strict=True) if keep]
        labels = [label for label, keep in zip(labels, kept, strict=True) if keep]
        if all(label == NO_OOB for label in labels):
            self.decision_threshold = float("inf")
            logger.info("%s: no failing tests in training data; always predicting -1", self.name)
            return

        # Discrete-time hazard rows: every point the car reached in lane is a 0,
        # the first OOB point is a 1, and points after it are unknown (the
        # simulation stopped), so they are left out.
        rows, targets = [], []
        all_features = [self.point_features(e.road.points) for e in executions]
        for features, label in zip(all_features, labels, strict=True):
            last = len(features) - 1 if label == NO_OOB else label
            rows.append(features[: last + 1])
            target = np.zeros(last + 1)
            if label != NO_OOB:
                target[label] = 1.0
            targets.append(target)
        x = np.vstack(rows)
        y = np.concatenate(targets)
        self.mean = x.mean(axis=0)
        self.std = np.where(x.std(axis=0) > 1e-9, x.std(axis=0), 1.0)
        design = np.column_stack([np.ones(len(x)), (x - self.mean) / self.std])
        self.weights = fit_logistic(design, y)

        # Tune the fail/pass threshold for the most right decisions on the training data.
        p_fail = np.array(
            [
                1.0
                - first_oob_distribution(
                    _sigmoid(self.weights[0] + ((f - self.mean) / self.std) @ self.weights[1:])
                )[1]
                for f in all_features
            ]
        )
        self.decision_threshold = self.choose_threshold(p_fail, np.array(labels) != NO_OOB)
        logger.info(
            "%s: fitted on %d tests (%d failing, %d inputs per point); "
            "predict an OOB when P(fail) >= %.3f",
            self.name,
            len(executions),
            sum(label != NO_OOB for label in labels),
            len(self.mean),
            self.decision_threshold,
        )

    def choose_threshold(self, p_fail: NDArray[np.float64], failing: NDArray[np.bool_]) -> float:
        """Return the P(fail) at which ``predict`` starts to predict a failure.

        curve_danger tunes it for the most right decisions on the training roads.

        Args:
            p_fail: The fitted model's P(fail) of every training road.
            failing: Whether each training road failed.
        """
        return _best_threshold(p_fail, failing)

    def predict(self, road: Road) -> int:
        """Return the median first-OOB index if a failure is likely enough, else ``-1``.

        A car that starts outside the lane gets :meth:`start_answer` instead.
        """
        start = self.start_answer(road.points)
        if start is not None:
            return start
        if not self.is_trained or len(road) < 2 * CURVATURE_WINDOW + 1:
            return NO_OOB
        p_first, p_pass = first_oob_distribution(self.hazard(road.points))
        if 1.0 - p_pass < self.decision_threshold:
            return NO_OOB
        return median_index(p_first)


def _best_threshold(p_fail: NDArray[np.float64], failing: NDArray[np.bool_]) -> float:
    """Return the threshold on ``P(fail)`` that makes the most right pass/fail decisions.

    Roads with ``p_fail >= threshold`` get a failure prediction, the others
    ``-1``. Each failing road above the threshold is one more right decision,
    each passing road above it one more wrong one. Ties go to the higher
    threshold (fewer failure predictions); ``inf`` means "always answer -1".
    """
    order = np.argsort(-p_fail, kind="stable")
    gain = np.where(failing[order], 1.0, -1.0)
    cumulative = np.concatenate(([0.0], np.cumsum(gain)))
    best = int(np.argmax(cumulative))  # first maximum: fewest failure predictions
    if best == 0:
        return float("inf")
    return float(p_fail[order][best - 1])


def calibrated_threshold(p_fail: NDArray[np.float64], failing: NDArray[np.bool_]) -> float:
    """Return the ``P(fail)`` at which the roads fail half of the time.

    A logistic calibration of the roads' outcomes, ``P(the road fails) =
    sigmoid(a + b * logit(p_fail))``, reaches 0.5 where ``logit(p_fail) = -a / b``.
    With honest probabilities that is 0.5. :func:`_best_threshold` only counts
    the roads near the threshold; this uses every road, so it moves less from
    one training set to the next. Without both outcomes, or when ``p_fail``
    does not rank the roads, it falls back to :func:`_best_threshold`.
    """
    if failing.all() or not failing.any():
        return _best_threshold(p_fail, failing)
    p = np.clip(p_fail, 1e-6, 1.0 - 1e-6)
    z = np.log(p / (1.0 - p))
    a, b = fit_logistic(np.column_stack([np.ones_like(z), z]), failing.astype(np.float64))
    if not b > 0:
        return _best_threshold(p_fail, failing)
    return float(_sigmoid(np.array(-a / b)))


def _print_fallback() -> None:  # pragma: no cover - maintenance helper
    """Fit on the local SensoDat cache and print constants for the fallback model."""
    from evaluation.dataset import load_executions

    executions, source = load_executions()
    model = CurveDanger()
    model.fit(executions)
    fmt = ", ".join
    print(f"# fitted on {source}")
    print(f"_FALLBACK_WEIGHTS = ({fmt(f'{w:.6g}' for w in model.weights)},)")
    print(f"_FALLBACK_MEAN = ({fmt(f'{w:.6g}' for w in model.mean)},)")
    print(f"_FALLBACK_STD = ({fmt(f'{w:.6g}' for w in model.std)},)")
    print(f"_FALLBACK_THRESHOLD = {model.decision_threshold:.6g}")
    for name, w in zip(FEATURE_NAMES, model.weights[1:], strict=True):
        print(f"#   {name:16s} {w:+.3f}")


if __name__ == "__main__":  # pragma: no cover
    _print_fallback()
