"""KinMin: Physics-informed continuous-excursion and discrete-time survival minimizer."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import joblib
import numpy as np
import shapely
from scipy.ndimage import gaussian_filter1d
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

from features import POINT_FEATURE_NAMES, extract_road_and_point_features

EPS = 1e-9

# Key physical point feature indices fed into Stage-2 survival model alongside Stage-1 predictions
_SURV_PHYS_NAMES = (
    "s_m", "s_rel", "s_rem_m", "nonlocal_min_dist",
    "k_lane", "k_right", "k_left", "pinch_risk", "dk_lane_abs",
    "v_rf15", "ay_signed", "ay_abs", "ay_approach", "brake_deficit",
    "e_us", "e_us_abs", "sagitta_10_right", "sagitta_18_right",
    "k_right_lb15_max", "k_left_lb15_max", "ay_lb15_max",
    "k_right_fw8_max", "k_left_fw8_max",
    "cummax_k_right", "cummax_ay", "cum_sharp_total",
)
SURV_PHYS_IDX = np.array([POINT_FEATURE_NAMES.index(n) for n in _SURV_PHYS_NAMES], dtype=np.int64)


def _causal_max_1d(arr: np.ndarray, width: int) -> np.ndarray:
    n = arr.size
    out = arr.copy()
    for lag in range(1, min(width, n)):
        out[lag:] = np.maximum(out[lag:], arr[:-lag])
    return out


def _preview_max_1d(arr: np.ndarray, width: int) -> np.ndarray:
    return _causal_max_1d(arr[::-1], width)[::-1]


def extract_execution_targets(
    road_points: np.ndarray,
    traj_points: np.ndarray,
    oob_thresh: float = 0.5,
) -> dict[str, np.ndarray | int | float]:
    """Exact official OOB index and continuous per-point excursion targets from a trajectory."""
    rp = np.asarray(road_points, dtype=np.float64)
    tp = np.asarray(traj_points, dtype=np.float64)
    n = rp.shape[0]
    u_oob = np.zeros(n, dtype=np.float32)
    u_left = np.zeros(n, dtype=np.float32)
    u_right = np.zeros(n, dtype=np.float32)
    if n < 2 or tp.shape[0] < 1:
        return {
            "oob_idx": -1,
            "obs_end": max(0, n - 1),
            "max_oob": 0.0,
            "u_oob": u_oob,
            "u_left": u_left,
            "u_right": u_right,
            "traj_oob_ratios": np.zeros(0, dtype=np.float32),
            "traj_rp_idx": np.zeros(0, dtype=np.int32),
        }

    center_line = shapely.LineString(rp)
    right_lane = center_line.buffer(distance=-5.0, single_sided=True)
    shapely.prepare(right_lane)

    tang = np.empty_like(rp)
    tang[0] = rp[1] - rp[0]
    tang[-1] = rp[-1] - rp[-2]
    if n > 2:
        tang[1:-1] = rp[2:] - rp[:-2]
    tang /= np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), EPS)
    left_n = np.column_stack((-tang[:, 1], tang[:, 0]))

    d2 = ((tp[:, None, 0] - rp[None, :, 0]) ** 2) + ((tp[:, None, 1] - rp[None, :, 1]) ** 2)
    rp_idx = np.argmin(d2, axis=1)

    t_len = tp.shape[0]
    oob_ratios = np.zeros(t_len, dtype=np.float32)
    oob_idx = -1
    oob_t = -1
    max_oob = 0.0
    for t in range(t_len):
        px, py = float(tp[t, 0]), float(tp[t, 1])
        box = shapely.box(px - 1.0, py - 1.0, px + 1.0, py + 1.0)
        if not right_lane.contains_properly(box):
            ratio = float(box.difference(right_lane).area / 4.0)
            oob_ratios[t] = ratio
            if ratio > max_oob:
                max_oob = ratio
            if oob_idx == -1 and ratio > oob_thresh:
                oob_idx = int(rp_idx[t])
                oob_t = t
                break

    used_t = (oob_t + 1) if oob_t >= 0 else t_len
    tp_u = tp[:used_t]
    idx_u = rp_idx[:used_t]
    rat_u = oob_ratios[:used_t]

    vec = tp_u - rp[idx_u]
    lat = np.einsum("ij,ij->i", vec, left_n[idx_u])
    left_exc = np.clip((lat + 2.5) / 2.5, 0.0, 1.5)
    right_exc = np.clip((-2.5 - lat) / 2.5, 0.0, 1.5)

    obs_end = oob_idx if oob_idx >= 0 else min(n - 1, int(np.max(idx_u)))
    visited = np.zeros(n, dtype=bool)
    for k in range(used_t):
        i = int(idx_u[k])
        if i <= obs_end:
            visited[i] = True
            if rat_u[k] > u_oob[i]:
                u_oob[i] = float(rat_u[k])
            if left_exc[k] > u_left[i]:
                u_left[i] = float(left_exc[k])
            if right_exc[k] > u_right[i]:
                u_right[i] = float(right_exc[k])

    vis_idx = np.flatnonzero(visited)
    if vis_idx.size >= 2:
        grid = np.arange(obs_end + 1)
        u_oob[: obs_end + 1] = np.interp(grid, vis_idx, u_oob[vis_idx]).astype(np.float32)
        u_left[: obs_end + 1] = np.interp(grid, vis_idx, u_left[vis_idx]).astype(np.float32)
        u_right[: obs_end + 1] = np.interp(grid, vis_idx, u_right[vis_idx]).astype(np.float32)
    if oob_idx >= 0:
        u_oob[oob_idx] = max(float(u_oob[oob_idx]), float(rat_u[-1]))

    return {
        "oob_idx": oob_idx,
        "obs_end": int(obs_end),
        "max_oob": float(max_oob),
        "u_oob": u_oob,
        "u_left": u_left,
        "u_right": u_right,
        "traj_oob_ratios": oob_ratios[:used_t],
        "traj_rp_idx": idx_u.astype(np.int32),
    }


def infer_oob_threshold(max_oobs: np.ndarray, has_failed: np.ndarray, default: float = 0.5) -> float:
    """Infer the active OOB threshold if Initialize executions clearly reflect a shifted threshold."""
    if max_oobs.size < 30 or has_failed.sum() < 5 or (1 - has_failed).sum() < 5:
        return default

    def _f1(th: float) -> float:
        pred = max_oobs > th
        tp = float(np.sum(pred & (has_failed == 1)))
        fp = float(np.sum(pred & (has_failed == 0)))
        fn = float(np.sum((~pred) & (has_failed == 1)))
        return (2.0 * tp) / max(2.0 * tp + fp + fn, 1.0)

    f1_def = _f1(default)
    best_th, best_f1 = default, f1_def
    for th in (0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.60):
        sc = _f1(th)
        if sc > best_f1:
            best_f1, best_th = sc, th
    return best_th if (best_f1 - f1_def) > 0.04 else default


def build_stage2_point_features(
    x_pt: np.ndarray,
    u_hat: np.ndarray,
    u_left_hat: np.ndarray,
    u_right_hat: np.ndarray,
    oob_thresh: float = 0.5,
) -> np.ndarray:
    """Build enriched per-point survival/hazard features combining Stage-1 excursions & physics."""
    n = u_hat.size
    u_clip = np.clip(u_hat, 0.0, 1.2)
    u_s2 = gaussian_filter1d(u_clip, sigma=2.0, mode="nearest")
    u_s5 = gaussian_filter1d(u_clip, sigma=5.0, mode="nearest")
    du = np.gradient(u_s2) if n >= 2 else np.zeros_like(u_s2)

    u_lb5 = _causal_max_1d(u_clip, 5)
    u_lb12 = _causal_max_1d(u_clip, 12)
    u_fw6 = _preview_max_1d(u_clip, 6)
    ul_lb8 = _causal_max_1d(u_left_hat, 8)
    ur_lb8 = _causal_max_1d(u_right_hat, 8)

    # Strictly prior cumulative peak (shifted by 3 road points)
    shift = min(n - 1, 3)
    cummax_prior = np.maximum.accumulate(np.concatenate([np.zeros(shift, dtype=np.float32), u_clip[:-shift]]))
    u_minus_prior = u_clip - cummax_prior
    road_u_max = float(np.max(u_clip)) + 1e-4
    u_over_max = u_clip / road_u_max

    th_lo = max(0.10, oob_thresh - 0.15)
    th_mid = max(0.15, oob_thresh - 0.05)
    cum_exc_lo = np.cumsum(np.maximum(0.0, u_clip - th_lo))
    cum_exc_mid = np.cumsum(np.maximum(0.0, u_clip - th_mid))
    # First-passage proxy: integral of prior exceedance BEFORE point i
    prior_exc_mid = np.concatenate([[0.0], cum_exc_mid[:-1]])

    stage1_cols = np.column_stack(
        [
            u_clip, u_left_hat, u_right_hat, np.maximum(u_left_hat, u_right_hat),
            u_s2, u_s5, du,
            u_lb5, u_lb12, u_fw6, ul_lb8, ur_lb8,
            cummax_prior, u_minus_prior, u_over_max,
            cum_exc_lo, cum_exc_mid, prior_exc_mid,
            np.maximum(0.0, u_clip - oob_thresh),
        ]
    ).astype(np.float32)
    return np.hstack([stage1_cols, x_pt[:, SURV_PHYS_IDX]])


def compute_survival_distribution(hazards: np.ndarray, hazard_scale: float = 1.0) -> tuple[np.ndarray, float]:
    """Convert per-point hazards h_i into discrete-time first-passage PMF p_i and P(FAIL)."""
    h = np.clip(hazards.astype(np.float64) * hazard_scale, 1e-7, 1.0 - 1e-7)
    log_surv = np.cumsum(np.log1p(-h))
    surv_before = np.empty_like(h)
    surv_before[0] = 1.0
    if h.size > 1:
        surv_before[1:] = np.exp(log_surv[:-1])
    pmf = surv_before * h
    p_fail = float(1.0 - np.exp(log_surv[-1]))
    return pmf.astype(np.float64), p_fail


def build_stage3_road_features(
    x_rd: np.ndarray,
    u_hat: np.ndarray,
    u_left_hat: np.ndarray,
    u_right_hat: np.ndarray,
    haz: np.ndarray,
    pmf: np.ndarray,
    p_surv: float,
    oob_thresh: float = 0.5,
) -> np.ndarray:
    """Aggregate Stage-1 and Stage-2 profiles with road-level physics features."""
    n = max(1, u_hat.size)
    u_s2 = gaussian_filter1d(u_hat, sigma=2.0, mode="nearest")
    u_sorted = np.sort(u_hat)
    h_sorted = np.sort(haz)
    top3_u = float(np.mean(u_sorted[-min(3, n) :]))
    top8_u = float(np.mean(u_sorted[-min(8, n) :]))
    top3_h = float(np.mean(h_sorted[-min(3, n) :]))
    top8_h = float(np.mean(h_sorted[-min(8, n) :]))

    pmf_sum = float(np.sum(pmf))
    if pmf_sum > EPS:
        p_norm = pmf / pmf_sum
        ent = float(-np.sum(p_norm * np.log(np.maximum(p_norm, 1e-12))))
        exp_pos = float(np.sum(p_norm * np.arange(n)) / n)
    else:
        ent, exp_pos = 0.0, 0.5

    th_lo = max(0.10, oob_thresh - 0.15)
    th_mid = max(0.15, oob_thresh - 0.05)
    meta = np.array(
        [
            p_surv,
            float(np.sum(haz)),
            float(np.max(haz)),
            top3_h,
            top8_h,
            float(np.max(pmf)),
            float(np.max(u_hat)),
            float(np.max(u_s2)),
            top3_u,
            top8_u,
            float(np.percentile(u_hat, 95)),
            float(np.percentile(u_hat, 90)),
            float(np.mean(u_hat)),
            float(np.max(u_left_hat)),
            float(np.max(u_right_hat)),
            float(np.sum(np.maximum(0.0, u_hat - th_lo))),
            float(np.sum(np.maximum(0.0, u_hat - th_mid))),
            float(np.sum(u_hat > oob_thresh)),
            float(np.argmax(u_hat) / n),
            float(np.argmax(pmf) / n),
            exp_pos,
            ent,
            # Early road excursion (first 25 points)
            float(np.max(u_hat[: min(25, n)])),
            float(np.max(haz[: min(25, n)])),
        ],
        dtype=np.float32,
    )
    return np.concatenate([meta, x_rd.astype(np.float32)])


def decode_oob_index(
    pmf: np.ndarray,
    u_hat: np.ndarray,
    strategy: str = "window_mode",
    window_radius: int = 8,
) -> int:
    """Decode a single roadPoint index from first-passage PMF and excursion profile."""
    n = pmf.size
    if n == 0:
        return -1
    pmf_sum = float(np.sum(pmf))
    if pmf_sum <= EPS:
        return int(np.argmax(u_hat))
    p = pmf / pmf_sum

    if strategy == "median":
        return int(np.searchsorted(np.cumsum(p), 0.5))
    if strategy == "mean":
        return int(np.clip(round(float(np.sum(p * np.arange(n)))), 0, n - 1))
    if strategy == "mode":
        return int(np.argmax(p))
    if strategy == "window_mode":
        # Bayes-optimal center for bounded tolerance hit@w: maximizes posterior mass in [i-w, i+w]
        w = min(window_radius, max(1, n // 10))
        cs = np.concatenate([[0.0], np.cumsum(p)])
        idx = np.arange(n)
        lo = np.maximum(0, idx - w)
        hi = np.minimum(n, idx + w + 1)
        mass = cs[hi] - cs[lo]
        best = int(np.argmax(mass))
        # Refine to conditional median inside the winning cluster [best-w, best+w]
        c_lo, c_hi = max(0, best - w), min(n, best + w + 1)
        sub = p[c_lo:c_hi]
        sub_sum = float(np.sum(sub))
        if sub_sum > EPS:
            return int(c_lo + np.searchsorted(np.cumsum(sub) / sub_sum, 0.5))
        return best
    raise ValueError(f"Unknown decoder strategy: {strategy}")


@dataclass
class RoadSample:
    x_pt: np.ndarray       # (N, D_pt)
    x_rd: np.ndarray       # (D_rd,)
    u_oob: np.ndarray      # (N,)
    u_left: np.ndarray     # (N,)
    u_right: np.ndarray    # (N,)
    oob_idx: int           # -1 if PASS, else 0..N-1
    obs_end: int           # last observed road index (right-censoring cutoff)
    group_id: str = ""


class KinMinCore:
    """Three-stage physics-informed excursion + discrete-time survival + road calibrator model."""

    def __init__(
        self,
        oob_thresh: float = 0.5,
        decoder_strategy: str = "window_mode",
        window_radius: int = 8,
        fast_mode: bool = False,
        random_state: int = 42,
    ) -> None:
        self.oob_thresh = float(oob_thresh)
        self.decoder_strategy = decoder_strategy
        self.window_radius = int(window_radius)
        self.fast_mode = bool(fast_mode)
        self.random_state = int(random_state)

        self.reg_oob: HistGradientBoostingRegressor | None = None
        self.reg_left: HistGradientBoostingRegressor | None = None
        self.reg_right: HistGradientBoostingRegressor | None = None
        self.clf_haz: HistGradientBoostingClassifier | None = None
        self.clf_road_gb: HistGradientBoostingClassifier | None = None
        self.clf_road_lr: LogisticRegression | None = None
        self.road_scaler: StandardScaler | None = None
        self.hazard_scale: float = 1.0
        self.fail_threshold: float = 0.5
        self.fitted: bool = False

    def _make_reg(self, seed_offset: int = 0, oof_stage: bool = False) -> HistGradientBoostingRegressor:
        if self.fast_mode:
            iters = 65 if oof_stage else 110
            lr = 0.09
        else:
            iters = 110 if oof_stage else 200
            lr = 0.075 if oof_stage else 0.06
        return HistGradientBoostingRegressor(
            max_iter=iters,
            max_depth=6,
            max_leaf_nodes=31,
            learning_rate=lr,
            min_samples_leaf=25,
            l2_regularization=1.0,
            random_state=self.random_state + seed_offset,
        )

    def _make_haz_clf(self, oof_stage: bool = False) -> HistGradientBoostingClassifier:
        if self.fast_mode:
            iters = 60 if oof_stage else 100
            lr = 0.08
        else:
            iters = 95 if oof_stage else 160
            lr = 0.07 if oof_stage else 0.055
        return HistGradientBoostingClassifier(
            max_iter=iters,
            max_depth=5,
            max_leaf_nodes=25,
            learning_rate=lr,
            min_samples_leaf=30,
            l2_regularization=2.0,
            random_state=self.random_state + 10,
        )

    def _make_road_clf(self) -> HistGradientBoostingClassifier:
        return HistGradientBoostingClassifier(
            max_iter=90 if self.fast_mode else 150,
            max_depth=4,
            max_leaf_nodes=15,
            learning_rate=0.05 if not self.fast_mode else 0.06,
            min_samples_leaf=15,
            l2_regularization=3.0,
            random_state=self.random_state + 20,
        )

    def _assemble_stage1_rows(
        self,
        samples: Sequence[RoadSample],
        max_rows: int = 120_000,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        rng = np.random.default_rng(self.random_state)
        xs, yo, yl, yr, ws = [], [], [], [], []
        total_obs = sum(s.obs_end + 1 for s in samples)
        stride = max(1, int(np.ceil(total_obs / max_rows)))

        for s in samples:
            end = min(s.x_pt.shape[0], s.obs_end + 1)
            idx = np.arange(end)
            # Always keep high-excursion points & points near OOB; stride-sample calm interior
            important = s.u_oob[:end] > 0.15
            if s.oob_idx >= 0:
                important |= np.abs(idx - s.oob_idx) <= 12
            if stride > 1:
                offset = int(rng.integers(0, stride))
                keep = important | ((idx % stride) == offset)
            else:
                keep = np.ones(end, dtype=bool)
            sel = idx[keep]
            w = np.where(important[sel], 1.5, float(stride))
            xs.append(s.x_pt[sel])
            yo.append(s.u_oob[sel])
            yl.append(s.u_left[sel])
            yr.append(s.u_right[sel])
            ws.append(w)

        return (
            np.vstack(xs),
            np.concatenate(yo),
            np.concatenate(yl),
            np.concatenate(yr),
            np.concatenate(ws),
        )

    def _assemble_stage2_rows(
        self,
        samples: Sequence[RoadSample],
        s1_preds: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]],
        pos_half_window: int = 2,
        max_neg_rows: int = 90_000,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        rng = np.random.default_rng(self.random_state + 7)
        # Estimate negative subsampling stride
        total_neg = 0
        for s in samples:
            total_neg += (s.oob_idx if s.oob_idx >= 0 else s.x_pt.shape[0])
        neg_stride = max(1, int(np.ceil(total_neg / max_neg_rows)))

        xs, ys, ws = [], [], []
        for s, (u_hat, ul_hat, ur_hat) in zip(samples, s1_preds):
            x2 = build_stage2_point_features(s.x_pt, u_hat, ul_hat, ur_hat, self.oob_thresh)
            n = x2.shape[0]
            if s.oob_idx < 0:
                # PASS road: all points survived
                if neg_stride > 1:
                    off = int(rng.integers(0, neg_stride))
                    sel = np.arange(off, n, neg_stride)
                else:
                    sel = np.arange(n)
                xs.append(x2[sel])
                ys.append(np.zeros(sel.size, dtype=np.int8))
                ws.append(np.full(sel.size, float(neg_stride), dtype=np.float64))
            else:
                # FAIL road: strictly right-censored after oob_idx + pos_half_window!
                i_star = s.oob_idx
                # Negative survived points strictly before the failure zone
                neg_end = max(0, i_star - pos_half_window - 1)
                if neg_end > 0:
                    if neg_stride > 1:
                        off = int(rng.integers(0, neg_stride))
                        neg_sel = np.arange(off, neg_end, neg_stride)
                    else:
                        neg_sel = np.arange(neg_end)
                    if neg_sel.size > 0:
                        xs.append(x2[neg_sel])
                        ys.append(np.zeros(neg_sel.size, dtype=np.int8))
                        ws.append(np.full(neg_sel.size, float(neg_stride), dtype=np.float64))
                # Positive failure cluster centered on exact oob_idx
                p_lo = max(0, i_star - pos_half_window)
                p_hi = min(n, i_star + pos_half_window + 1)
                pos_sel = np.arange(p_lo, p_hi)
                # Triangular kernel weights peaking at exact oob_idx, normalized so road positive mass = 1.0
                kern = np.maximum(0.25, 1.0 - np.abs(pos_sel - i_star) / (pos_half_window + 1.0))
                kern /= np.sum(kern)
                xs.append(x2[pos_sel])
                ys.append(np.ones(pos_sel.size, dtype=np.int8))
                ws.append(kern)
        return np.vstack(xs), np.concatenate(ys), np.concatenate(ws)

    def _fit_stage1(self, samples: Sequence[RoadSample], oof_stage: bool = False) -> tuple[
        HistGradientBoostingRegressor, HistGradientBoostingRegressor, HistGradientBoostingRegressor
    ]:
        if self.fast_mode:
            max_rows = 30_000 if oof_stage else 55_000
        else:
            max_rows = 60_000 if oof_stage else 120_000
        x1, yo, yl, yr, w1 = self._assemble_stage1_rows(samples, max_rows=max_rows)
        ro = self._make_reg(0, oof_stage=oof_stage).fit(x1, yo, sample_weight=w1)
        rl = self._make_reg(1, oof_stage=oof_stage).fit(x1, yl, sample_weight=w1)
        rr = self._make_reg(2, oof_stage=oof_stage).fit(x1, yr, sample_weight=w1)
        return ro, rl, rr

    @staticmethod
    def _predict_stage1_sample(
        ro: HistGradientBoostingRegressor,
        rl: HistGradientBoostingRegressor,
        rr: HistGradientBoostingRegressor,
        x_pt: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        u = np.clip(ro.predict(x_pt), 0.0, 1.2).astype(np.float32)
        ul = np.clip(rl.predict(x_pt), 0.0, 1.5).astype(np.float32)
        ur = np.clip(rr.predict(x_pt), 0.0, 1.5).astype(np.float32)
        return u, ul, ur

    def _calibrate_hazard_scale(
        self,
        haz_list: Sequence[np.ndarray],
        y_fail: np.ndarray,
    ) -> float:
        """Find scalar gamma > 0 so discrete-time survival 1 - prod(1 - gamma*h_i) maximizes road log-likelihood."""
        best_g = 1.0
        best_nll = float("inf")
        for g in np.geomspace(0.15, 6.0, 35):
            nll = 0.0
            for haz, yf in zip(haz_list, y_fail):
                _, pf = compute_survival_distribution(haz, float(g))
                pf = min(max(pf, 1e-6), 1.0 - 1e-6)
                nll -= np.log(pf) if yf == 1 else np.log(1.0 - pf)
            if nll < best_nll:
                best_nll = nll
                best_g = float(g)
        return best_g

    def _tune_fail_threshold(
        self,
        p_fail: np.ndarray,
        y_fail: np.ndarray,
        pmfs: Sequence[np.ndarray],
        u_hats: Sequence[np.ndarray],
        obs_oob: np.ndarray,
    ) -> float:
        """Select optimal PASS/FAIL decision threshold balancing binary F1 and joint localization accuracy."""
        pred_idxs = np.array(
            [decode_oob_index(p, u, self.decoder_strategy, self.window_radius) for p, u in zip(pmfs, u_hats)],
            dtype=np.int32,
        )
        best_th = 0.5
        best_score = -1.0
        for th in np.linspace(0.25, 0.75, 51):
            is_fail_pred = p_fail >= th
            tp = np.sum(is_fail_pred & (y_fail == 1))
            fp = np.sum(is_fail_pred & (y_fail == 0))
            fn = np.sum((~is_fail_pred) & (y_fail == 1))
            f1 = (2.0 * tp) / max(2.0 * tp + fp + fn, 1.0)
            # Joint tolerance@15 accuracy: exact on PASS, within 15 road points on FAIL
            pass_ok = np.sum((~is_fail_pred) & (y_fail == 0))
            fail_ok = np.sum(is_fail_pred & (y_fail == 1) & (np.abs(pred_idxs - obs_oob) <= 15))
            joint15 = (pass_ok + fail_ok) / max(len(y_fail), 1)
            score = 0.5 * f1 + 0.5 * joint15
            if score > best_score:
                best_score = float(score)
                best_th = float(th)
        return best_th

    def fit(self, samples: Sequence[RoadSample]) -> "KinMinCore":
        n_roads = len(samples)
        y_fail = np.array([1 if s.oob_idx >= 0 else 0 for s in samples], dtype=np.int8)
        obs_oob = np.array([s.oob_idx for s in samples], dtype=np.int32)
        if n_roads < 10 or y_fail.sum() < 3 or (1 - y_fail).sum() < 3:
            self.fitted = False
            return self

        # Internal out-of-fold cross-fitting so Stage-2 & Stage-3 have zero in-sample leakage
        n_splits = 2 if (self.fast_mode or n_roads < 60) else 3
        groups = [s.group_id or str(i) for i, s in enumerate(samples)]
        if len(set(groups)) >= n_splits and len(set(groups)) < n_roads:
            splitter = GroupKFold(n_splits=n_splits).split(np.zeros(n_roads), y_fail, groups)
        else:
            splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.random_state).split(
                np.zeros(n_roads), y_fail
            )
        folds = list(splitter)

        # Stage-1 OOF predictions
        oof_s1: list[tuple[np.ndarray, np.ndarray, np.ndarray] | None] = [None] * n_roads
        for tr_idx, va_idx in folds:
            ro, rl, rr = self._fit_stage1([samples[i] for i in tr_idx], oof_stage=True)
            for i in va_idx:
                oof_s1[i] = self._predict_stage1_sample(ro, rl, rr, samples[i].x_pt)
        # Fit final full Stage-1 models
        self.reg_oob, self.reg_left, self.reg_right = self._fit_stage1(samples, oof_stage=False)

        # Stage-2 OOF hazard predictions
        oof_haz: list[np.ndarray | None] = [None] * n_roads
        for tr_idx, va_idx in folds:
            x2_tr, y2_tr, w2_tr = self._assemble_stage2_rows(
                [samples[i] for i in tr_idx],
                [oof_s1[i] for i in tr_idx],  # type: ignore[misc]
                max_neg_rows=28_000 if self.fast_mode else 55_000,
            )
            clf_h = self._make_haz_clf(oof_stage=True).fit(x2_tr, y2_tr, sample_weight=w2_tr)
            for i in va_idx:
                u_h, ul_h, ur_h = oof_s1[i]  # type: ignore[misc]
                x2_va = build_stage2_point_features(samples[i].x_pt, u_h, ul_h, ur_h, self.oob_thresh)
                oof_haz[i] = clf_h.predict_proba(x2_va)[:, 1].astype(np.float32)

        # Fit final full Stage-2 hazard classifier
        x2_all, y2_all, w2_all = self._assemble_stage2_rows(
            samples,
            oof_s1,  # type: ignore[arg-type]
            max_neg_rows=45_000 if self.fast_mode else 95_000,
        )
        self.clf_haz = self._make_haz_clf(oof_stage=False).fit(x2_all, y2_all, sample_weight=w2_all)

        # Calibrate hazard scale on OOF hazards
        self.hazard_scale = self._calibrate_hazard_scale(oof_haz, y_fail)  # type: ignore[arg-type]

        # Build Stage-3 road meta-features on OOF predictions
        oof_pmfs: list[np.ndarray] = []
        x3_rows = []
        for i, s in enumerate(samples):
            u_h, ul_h, ur_h = oof_s1[i]  # type: ignore[misc]
            haz_i = oof_haz[i]  # type: ignore[assignment]
            pmf_i, p_surv_i = compute_survival_distribution(haz_i, self.hazard_scale)
            oof_pmfs.append(pmf_i)
            x3_rows.append(
                build_stage3_road_features(s.x_rd, u_h, ul_h, ur_h, haz_i, pmf_i, p_surv_i, self.oob_thresh)
            )
        x3 = np.vstack(x3_rows)

        # Out-of-fold Stage-3 road probability predictions for unbiased threshold tuning
        oof_p_fail = np.zeros(n_roads, dtype=np.float64)
        for tr_idx, va_idx in folds:
            gb = self._make_road_clf().fit(x3[tr_idx], y_fail[tr_idx])
            sc = StandardScaler().fit(x3[tr_idx])
            lr = LogisticRegression(alpha=4.0, max_iter=500).fit(sc.transform(x3[tr_idx]), y_fail[tr_idx])
            p_gb = gb.predict_proba(x3[va_idx])[:, 1]
            p_lr = lr.predict_proba(sc.transform(x3[va_idx]))[:, 1]
            oof_p_fail[va_idx] = 0.65 * p_gb + 0.35 * p_lr

        # Final Stage-3 road ensemble
        self.clf_road_gb = self._make_road_clf().fit(x3, y_fail)
        self.road_scaler = StandardScaler().fit(x3)
        self.clf_road_lr = LogisticRegression(alpha=4.0, max_iter=500).fit(self.road_scaler.transform(x3), y_fail)

        self.fail_threshold = self._tune_fail_threshold(
            oof_p_fail,
            y_fail,
            oof_pmfs,
            [p[0] for p in oof_s1],  # type: ignore[index]
            obs_oob,
        )
        self.fitted = True
        return self

    def predict_components(self, x_pt: np.ndarray, x_rd: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        """Return (p_fail, first_passage_pmf, u_oob_hat) for one road."""
        if not self.fitted or self.reg_oob is None or self.clf_haz is None:
            return self._physics_fallback(x_pt)

        u_hat, ul_hat, ur_hat = self._predict_stage1_sample(self.reg_oob, self.reg_left, self.reg_right, x_pt)  # type: ignore[arg-type]
        x2 = build_stage2_point_features(x_pt, u_hat, ul_hat, ur_hat, self.oob_thresh)
        haz = self.clf_haz.predict_proba(x2)[:, 1].astype(np.float32)
        pmf, p_surv = compute_survival_distribution(haz, self.hazard_scale)
        x3 = build_stage3_road_features(x_rd, u_hat, ul_hat, ur_hat, haz, pmf, p_surv, self.oob_thresh).reshape(1, -1)

        p_gb = float(self.clf_road_gb.predict_proba(x3)[0, 1])  # type: ignore[union-attr]
        p_lr = float(self.clf_road_lr.predict_proba(self.road_scaler.transform(x3))[0, 1])  # type: ignore[union-attr]
        p_fail = 0.65 * p_gb + 0.35 * p_lr
        return p_fail, pmf, u_hat

    def predict_index(self, x_pt: np.ndarray, x_rd: np.ndarray) -> int:
        p_fail, pmf, u_hat = self.predict_components(x_pt, x_rd)
        if p_fail < self.fail_threshold:
            return -1
        return decode_oob_index(pmf, u_hat, self.decoder_strategy, self.window_radius)

    @staticmethod
    def _physics_fallback(x_pt: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        """Deterministic zero-model physics fallback using lateral accel + right-turn + sagitta."""
        idx_ay = POINT_FEATURE_NAMES.index("ay_abs")
        idx_kr = POINT_FEATURE_NAMES.index("k_right")
        idx_eu = POINT_FEATURE_NAMES.index("e_us_abs")
        idx_sg = POINT_FEATURE_NAMES.index("sagitta_10_right")
        score = 0.04 * x_pt[:, idx_ay] + 5.0 * x_pt[:, idx_kr] + 0.2 * x_pt[:, idx_eu] + 0.15 * x_pt[:, idx_sg]
        haz = 1.0 / (1.0 + np.exp(-3.5 * (score - 1.05)))
        pmf, p_surv = compute_survival_distribution(haz, 0.12)
        return p_surv, pmf, np.clip(score * 0.45, 0.0, 1.0).astype(np.float32)


class AdaptiveKinMin:
    """Competition-facing minimizer combining a pre-trained prior with online Initialize() adaptation."""

    def __init__(self, pretrained_path: str | None = None) -> None:
        self.pretrained: KinMinCore | None = None
        if pretrained_path is not None:
            try:
                loaded = joblib.load(pretrained_path)
                if isinstance(loaded, KinMinCore) and loaded.fitted:
                    self.pretrained = loaded
            except Exception:
                self.pretrained = None
        self.online: KinMinCore | None = None
        self.blend_alpha: float = 0.0

    def reset_online(self) -> None:
        self.online = None
        self.blend_alpha = 0.0

    def initialize_from_executions(
        self,
        executions: Iterable[tuple[np.ndarray, np.ndarray, bool]],
    ) -> dict[str, float | int]:
        """Adapt online from streamed (road_points, traj_points, has_failed) executions."""
        raw = list(executions)
        n_exec = len(raw)
        if n_exec < 25:
            self.reset_online()
            return {"n_exec": n_exec, "adapted": 0, "oob_thresh": 0.5}

        # Pass 1: extract max_oob ratios to infer whether evaluator shifted OOB threshold (e.g., 0.3 vs 0.5)
        targets_50 = [extract_execution_targets(rp, tp, oob_thresh=0.5) for rp, tp, _ in raw]
        max_oobs = np.array([float(t["max_oob"]) for t in targets_50], dtype=np.float64)
        has_failed = np.array([1 if hf else 0 for _, _, hf in raw], dtype=np.int8)
        oob_th = infer_oob_threshold(max_oobs, has_failed, default=0.5)

        if abs(oob_th - 0.5) > 1e-6:
            targets = [extract_execution_targets(rp, tp, oob_thresh=oob_th) for rp, tp, _ in raw]
        else:
            targets = targets_50

        samples: list[RoadSample] = []
        for (rp, _, _), tgt in zip(raw, targets):
            if rp.shape[0] < 3:
                continue
            x_pt, x_rd = extract_road_and_point_features(rp)
            samples.append(
                RoadSample(
                    x_pt=x_pt,
                    x_rd=x_rd,
                    u_oob=tgt["u_oob"],      # type: ignore[arg-type]
                    u_left=tgt["u_left"],    # type: ignore[arg-type]
                    u_right=tgt["u_right"],  # type: ignore[arg-type]
                    oob_idx=int(tgt["oob_idx"]),
                    obs_end=int(tgt["obs_end"]),
                )
            )

        y_fail = np.array([1 if s.oob_idx >= 0 else 0 for s in samples], dtype=np.int8)
        if len(samples) < 25 or y_fail.sum() < 5 or (1 - y_fail).sum() < 5:
            self.reset_online()
            return {"n_exec": len(samples), "adapted": 0, "oob_thresh": oob_th}

        online_model = KinMinCore(oob_thresh=oob_th, fast_mode=True, random_state=42)
        online_model.fit(samples)
        if not online_model.fitted:
            self.reset_online()
            return {"n_exec": len(samples), "adapted": 0, "oob_thresh": oob_th}

        self.online = online_model
        # If OOB threshold shifted away from pre-trained 0.50 prior, rely purely on online model;
        # otherwise use smooth shrinkage blending with the multi-campaign prior.
        if abs(oob_th - 0.5) > 1e-6 or self.pretrained is None:
            self.blend_alpha = 1.0
        else:
            self.blend_alpha = float(len(samples) / (len(samples) + 120.0))

        return {
            "n_exec": len(samples),
            "adapted": 1,
            "oob_thresh": oob_th,
            "blend_alpha": round(self.blend_alpha, 3),
        }

    def predict(self, road_points: np.ndarray) -> int:
        pts = np.asarray(road_points, dtype=np.float64)
        n = pts.shape[0]
        if n < 3:
            return -1
        x_pt, x_rd = extract_road_and_point_features(pts)

        if self.online is not None and self.blend_alpha >= 0.999:
            return int(np.clip(self.online.predict_index(x_pt, x_rd), -1, n - 1))
        if self.online is not None and self.pretrained is not None and self.blend_alpha > 0.0:
            a = self.blend_alpha
            pf_on, pmf_on, u_on = self.online.predict_components(x_pt, x_rd)
            pf_pr, pmf_pr, u_pr = self.pretrained.predict_components(x_pt, x_rd)
            p_fail = a * pf_on + (1.0 - a) * pf_pr
            th = a * self.online.fail_threshold + (1.0 - a) * self.pretrained.fail_threshold
            if p_fail < th:
                return -1
            # Normalize conditional first-passage distributions before blending
            p1 = pmf_on / max(float(np.sum(pmf_on)), EPS)
            p2 = pmf_pr / max(float(np.sum(pmf_pr)), EPS)
            pmf_blend = a * p1 + (1.0 - a) * p2
            u_blend = a * u_on + (1.0 - a) * u_pr
            return int(np.clip(decode_oob_index(pmf_blend, u_blend, "window_mode", 8), 0, n - 1))
        if self.pretrained is not None:
            return int(np.clip(self.pretrained.predict_index(x_pt, x_rd), -1, n - 1))

        # Safety net fallback
        p_fail, pmf, u_hat = KinMinCore._physics_fallback(x_pt)
        if p_fail < 0.5:
            return -1
        return int(np.clip(decode_oob_index(pmf, u_hat, "window_mode", 8), 0, n - 1))
