"""Physics-informed road geometry, kinematic envelope, and lateral-dynamics features."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, uniform_filter1d

EPS = 1e-9
LANE_HALF_WIDTH = 2.5  # BeamNG right lane is center_line.buffer(-5, single_sided=True)
V_MAX = 33.3333  # 120 km/h in m/s


def _causal_max(arr: np.ndarray, width: int) -> np.ndarray:
    """Sliding maximum over [i - width + 1, i] in O(N)."""
    if width <= 1 or arr.size == 0:
        return arr.copy()
    # scipy origin = -(width // 2) aligns window right edge near i; exact padding is safer and fast.
    pad = width - 1
    padded = np.pad(arr, (pad, 0), mode="edge")
    # maximum_filter1d with origin=(width-1)//2 centers at left; compute via exact index slice
    out = maximum_filter1d(padded, size=width, mode="nearest")
    # For window of size W, center index in maximum_filter1d is idx - W//2 .. idx + (W-1)//2
    # Wait: verify exact offset: element at k covers [k - W//2, k + (W-1)//2].
    # We want window [i, i + W - 1] in padded (which corresponds to [i-W+1, i] in arr).
    # Setting k = i + W//2 covers [i, i + W - 1]!
    start = width // 2
    return out[start : start + arr.size]


def _causal_mean(arr: np.ndarray, width: int) -> np.ndarray:
    """Sliding mean over [i - width + 1, i] in O(N) via cumulative sum."""
    n = arr.size
    if width <= 1 or n == 0:
        return arr.copy()
    cs = np.empty(n + 1, dtype=np.float64)
    cs[0] = 0.0
    np.cumsum(arr, out=cs[1:])
    idx = np.arange(n)
    lo = np.maximum(0, idx - width + 1)
    return (cs[idx + 1] - cs[lo]) / (idx - lo + 1)


def _preview_max(arr: np.ndarray, width: int) -> np.ndarray:
    """Sliding maximum over [i, i + width - 1] in O(N)."""
    return _causal_max(arr[::-1], width)[::-1]


def _preview_mean(arr: np.ndarray, width: int) -> np.ndarray:
    """Sliding mean over [i, i + width - 1] in O(N)."""
    return _causal_mean(arr[::-1], width)[::-1]


def _speed_profile(
    abs_k: np.ndarray,
    ds: float,
    v0: float,
    a_acc: float,
    a_brk: float,
    ay_lim: float,
    preview_steps: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Forward-backward kinematic speed envelope with finite braking lookahead."""
    n = abs_k.size
    v_lim = np.minimum(V_MAX, np.sqrt(ay_lim / np.maximum(abs_k, 1e-4)))

    # Pure causal approach speed (accelerates along straights, only respects prior curve speed limits)
    v_approach = np.empty(n, dtype=np.float64)
    v_approach[0] = min(v0, v_lim[0])
    two_a_ds = 2.0 * a_acc * ds
    for i in range(1, n):
        v_prev = min(v_approach[i - 1], v_lim[i - 1])
        v_approach[i] = min(V_MAX, np.sqrt(v_prev * v_prev + two_a_ds))

    # Finite-horizon backward braking speed cap: at step i, look ahead up to preview_steps
    # v_cap[i] = min_{0 <= h <= H} sqrt(v_lim[i+h]^2 + 2 * a_brk * h * ds)
    v_lim_sq = v_lim * v_lim
    v_cap_sq = v_lim_sq.copy()
    two_b_ds = 2.0 * a_brk * ds
    max_h = min(preview_steps, n - 1)
    for h in range(1, max_h + 1):
        cand = v_lim_sq[h:] + two_b_ds * h
        np.minimum(v_cap_sq[:-h], cand, out=v_cap_sq[:-h])
    v_cap = np.sqrt(v_cap_sq)

    # Forward pass respecting acceleration and lookahead-braking cap
    v_opt = np.empty(n, dtype=np.float64)
    v_opt[0] = min(v0, v_cap[0])
    for i in range(1, n):
        v_next = np.sqrt(v_opt[i - 1] * v_opt[i - 1] + two_a_ds)
        v_opt[i] = v_next if v_next < v_cap[i] else v_cap[i]

    return v_opt, v_approach, v_lim


def _simulate_lateral_dynamics(
    k_lane: np.ndarray,
    dk_lane: np.ndarray,
    v: np.ndarray,
    ds: float,
    ay_thresh: float = 5.5,
    wn: float = 0.12,
    zeta: float = 0.55,
) -> tuple[np.ndarray, np.ndarray]:
    """Lightweight causal 2-DOF spatial lateral tracking-error proxy.

    Positive e_us corresponds to drifting LEFT (across centerline on right turns, k < 0);
    Negative e_us corresponds to drifting RIGHT (off shoulder on left turns, k > 0).
    """
    n = k_lane.size
    e_us = np.zeros(n, dtype=np.float64)
    de = 0.0
    ey = 0.0
    wn2 = wn * wn
    damp = 2.0 * zeta * wn
    # Centrifugal force pushes opposite to turn sign: right turn (k < 0) pushes left (+), left turn (k > 0) pushes right (-)
    ay = v * v * k_lane
    excess_mag = np.maximum(0.0, np.abs(ay) - ay_thresh)
    forcing = -np.sign(k_lane) * (0.018 * excess_mag + 0.0022 * np.abs(ay)) - 0.12 * v * dk_lane / np.maximum(v, 5.0)
    # Clip extreme forcing for stability
    forcing = np.clip(forcing, -1.5, 1.5)
    for i in range(1, n):
        acc = forcing[i] - damp * de - wn2 * ey
        de = float(np.clip(de + acc * ds, -1.5, 1.5))
        ey = float(np.clip(ey + de * ds, -6.0, 6.0))
        e_us[i] = ey
    return e_us, np.abs(e_us)


def _pure_pursuit_sagitta(pts_u: np.ndarray, headings_u: np.ndarray, lookahead_m: int) -> np.ndarray:
    """Signed lateral offset of lookahead point p(s + Ld) in vehicle frame (models RF=1.5 corner-cutting).

    Positive = road curves left ahead; Negative = road curves right ahead (car cuts right inside edge!).
    """
    n = pts_u.shape[0]
    idx_ahead = np.minimum(n - 1, np.arange(n) + lookahead_m)
    dp = pts_u[idx_ahead] - pts_u
    # Left unit normal (-sin(theta), cos(theta))
    nx = -np.sin(headings_u)
    ny = np.cos(headings_u)
    # Signed lateral offset of lookahead target divided by 2 (chord midpoint deviation proxy)
    return 0.5 * (dp[:, 0] * nx + dp[:, 1] * ny)


def _min_nonlocal_dist(pts_u: np.ndarray, min_sep: int = 18) -> np.ndarray:
    """Distance from each 1m point to nearest non-adjacent road point (detects self-intersection/hairpin overlap)."""
    n = pts_u.shape[0]
    if n <= min_sep + 1:
        return np.full(n, 50.0, dtype=np.float64)
    # Downsample by 2m for O((N/2)^2) ~ 100x100 vectorized distance matrix (<0.05ms)
    step = 2 if n > 120 else 1
    sub = pts_u[::step]
    m = sub.shape[0]
    sep = max(1, min_sep // step)
    diff = sub[:, None, :] - sub[None, :, :]
    dmat = np.sqrt(np.einsum("ijk,ijk->ij", diff, diff))
    idx = np.arange(m)
    mask = np.abs(idx[:, None] - idx[None, :]) < sep
    dmat[mask] = 50.0
    min_d = np.minimum(50.0, dmat.min(axis=1))
    if step == 1:
        return min_d
    return np.interp(np.arange(n), np.arange(m) * step, min_d)


POINT_FEATURE_NAMES: tuple[str, ...] = (
    # Position & spacing
    "s_m", "s_rel", "s_rem_m", "road_len_m", "ds_local", "nonlocal_min_dist",
    # Multi-scale centerline & exact right-lane curvature
    "k_s15", "k_s4", "k_s8", "k_s16",
    "k_lane", "k_lane_fine", "k_lane_abs", "k_right", "k_left", "k_right_fine", "k_left_fine",
    "pinch_risk", "dk_lane", "dk_lane_abs", "ddk_lane_abs",
    # Kinematic speed envelopes & lateral acceleration / braking dynamics
    "v_rf15", "v_fast", "v_approach", "v_lim_rf15",
    "ay_signed", "ay_abs", "ay_right", "ay_left",
    "ay_fast_abs", "ay_approach", "brake_deficit", "brake_deficit_fast",
    "steer_rate", "steer_rate_signed",
    # 2-DOF lateral dynamics & pure-pursuit corner-cutting sagitta
    "e_us", "e_us_abs", "e_us_left", "e_us_right",
    "sagitta_10", "sagitta_18", "sagitta_10_right", "sagitta_18_right",
    # Causal lookback windows (6m, 15m, 30m)
    "k_right_lb6_max", "k_right_lb15_max", "k_right_lb30_max",
    "k_left_lb6_max", "k_left_lb15_max", "k_left_lb30_max",
    "k_lane_lb15_mean", "k_abs_lb15_mean",
    "ay_lb6_max", "ay_lb15_max", "ay_lb30_max",
    "ay_right_lb15_max", "ay_left_lb15_max",
    "brake_def_lb15_max", "e_us_abs_lb15_max",
    "dtheta_lb10", "dtheta_lb25", "abs_turn_lb20",
    "chicane_r2l", "chicane_l2r",
    # Downstream preview windows (8m, 20m)
    "k_right_fw8_max", "k_right_fw20_max", "k_left_fw8_max", "k_left_fw20_max",
    "k_lane_fw12_mean", "ay_fw12_max",
    # Cumulative prior exposure (first-passage survival context)
    "cummax_k_right", "cummax_k_left", "cummax_ay", "cummax_e_us",
    "cum_sharp_right", "cum_sharp_left", "cum_sharp_total",
    "k_abs_over_roadmax", "ay_over_roadmax",
)

ROAD_FEATURE_NAMES: tuple[str, ...] = (
    "road_len_m", "direct_dist_m", "sinuosity", "n_points",
    "k_right_max", "k_right_p95", "k_right_p90", "k_right_mean",
    "k_left_max", "k_left_p95", "k_left_p90", "k_left_mean",
    "k_abs_max", "k_abs_p95", "k_abs_std",
    "pinch_max", "nonlocal_min_dist",
    "ay_max", "ay_p95", "ay_right_max", "ay_left_max",
    "ay_fast_max", "ay_approach_max", "brake_deficit_max",
    "e_us_max", "e_us_left_max", "e_us_right_max",
    "sagitta10_right_max", "sagitta18_right_max",
    "chicane_max", "total_abs_turn", "sharp_right_m", "sharp_left_m",
    "s_of_k_right_max", "s_of_ay_max",
    # Early-road curvature (first 25m) to capture immediate spawn/early-turn OOBs
    "early_k_abs_max", "early_pinch_max",
)


def extract_road_and_point_features(
    road_points: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-point (N, D_pt) and road-level (D_rd,) physics features.

    Works for any N >= 2 and any waypoint spacing via internal 1 m arc-length resampling.
    """
    pts = np.asarray(road_points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] < 2:
        pts = np.zeros((2, 2), dtype=np.float64)
    else:
        pts = pts[:, :2]
    n = pts.shape[0]
    if n < 2 or not np.all(np.isfinite(pts)):
        pts = np.nan_to_num(pts, nan=0.0, posinf=0.0, neginf=0.0)
        if n < 2:
            return (
                np.zeros((max(n, 1), len(POINT_FEATURE_NAMES)), dtype=np.float32),
                np.zeros(len(ROAD_FEATURE_NAMES), dtype=np.float32),
            )

    raw_diffs = np.diff(pts, axis=0)
    raw_ds = np.linalg.norm(raw_diffs, axis=1)
    s_raw = np.empty(n, dtype=np.float64)
    s_raw[0] = 0.0
    np.cumsum(raw_ds, out=s_raw[1:])
    road_len = float(s_raw[-1])

    if road_len < 1e-3:
        return (
            np.zeros((n, len(POINT_FEATURE_NAMES)), dtype=np.float32),
            np.zeros(len(ROAD_FEATURE_NAMES), dtype=np.float32),
        )

    # Deduplicate strictly monotonic arc-length samples for clean resampling
    keep = np.concatenate([[True], raw_ds > 1e-6])
    s_clean = s_raw[keep]
    pts_clean = pts[keep]
    if s_clean.size < 2:
        return (
            np.zeros((n, len(POINT_FEATURE_NAMES)), dtype=np.float32),
            np.zeros(len(ROAD_FEATURE_NAMES), dtype=np.float32),
        )

    # Uniform 1.0 m grid
    m = max(4, int(round(road_len)) + 1)
    s_u = np.linspace(0.0, road_len, m)
    ds_u = road_len / (m - 1)
    xu = np.interp(s_u, s_clean, pts_clean[:, 0])
    yu = np.interp(s_u, s_clean, pts_clean[:, 1])
    pts_u = np.column_stack((xu, yu))

    # Tangent heading & multi-scale signed curvature (rad / m)
    dx = np.gradient(xu, ds_u)
    dy = np.gradient(yu, ds_u)
    headings = np.unwrap(np.arctan2(dy, dx))

    k_s15 = np.gradient(gaussian_filter1d(headings, sigma=1.5 / ds_u, mode="nearest"), ds_u)
    k_s4 = np.gradient(gaussian_filter1d(headings, sigma=4.0 / ds_u, mode="nearest"), ds_u)
    k_s8 = np.gradient(gaussian_filter1d(headings, sigma=8.0 / ds_u, mode="nearest"), ds_u)
    k_s16 = np.gradient(gaussian_filter1d(headings, sigma=16.0 / ds_u, mode="nearest"), ds_u)

    # Exact right-lane effective curvature (lane center offset d = -2.5 m to the right)
    # Right turn (k < 0) shrinks radius R -> R - 2.5 => denominator 1 + 2.5*k < 1 => larger |k_lane|!
    k_lane = k_s4 / np.maximum(0.15, 1.0 + LANE_HALF_WIDTH * k_s4)
    k_lane_fine = k_s15 / np.maximum(0.15, 1.0 + LANE_HALF_WIDTH * k_s15)
    k_lane_abs = np.abs(k_lane)
    k_right = np.maximum(0.0, -k_lane)
    k_left = np.maximum(0.0, k_lane)
    k_right_fine = np.maximum(0.0, -k_lane_fine)
    k_left_fine = np.maximum(0.0, k_lane_fine)

    pinch_risk = np.maximum(0.0, -5.0 * k_s15 - 0.35)
    dk_lane = np.gradient(k_lane, ds_u)
    dk_lane_abs = np.abs(dk_lane)
    ddk_lane_abs = np.abs(np.gradient(dk_lane, ds_u))
    nonlocal_d = _min_nonlocal_dist(pts_u, min_sep=max(6, int(round(18.0 / ds_u))))

    # Kinematic speed envelopes
    v_rf15, v_approach, v_lim_rf15 = _speed_profile(
        k_lane_abs, ds_u, v0=1.5, a_acc=3.8, a_brk=6.5, ay_lim=9.5, preview_steps=int(round(22.0 / ds_u))
    )
    v_fast, v_approach_fast, v_lim_fast = _speed_profile(
        k_lane_abs, ds_u, v0=2.0, a_acc=4.8, a_brk=7.5, ay_lim=13.0, preview_steps=int(round(12.0 / ds_u))
    )

    ay_signed = (v_rf15 * v_rf15) * k_lane
    ay_abs = np.abs(ay_signed)
    ay_right = np.maximum(0.0, -ay_signed)
    ay_left = np.maximum(0.0, ay_signed)
    ay_fast_abs = (v_fast * v_fast) * k_lane_abs
    ay_approach = (v_approach * v_approach) * np.abs(k_lane_fine)
    brake_deficit = np.maximum(0.0, v_approach * v_approach - v_lim_rf15 * v_lim_rf15) / 200.0
    brake_deficit_fast = np.maximum(0.0, v_approach_fast * v_approach_fast - v_lim_fast * v_lim_fast) / 200.0
    steer_rate_signed = v_rf15 * dk_lane
    steer_rate = np.abs(steer_rate_signed)

    # 2-DOF lateral drift & pure-pursuit corner-cutting sagitta
    e_us, e_us_abs = _simulate_lateral_dynamics(k_lane, dk_lane, v_rf15, ds_u)
    e_us_left = np.maximum(0.0, e_us)
    e_us_right = np.maximum(0.0, -e_us)

    sagitta_10 = _pure_pursuit_sagitta(pts_u, headings, max(2, int(round(10.0 / ds_u))))
    sagitta_18 = _pure_pursuit_sagitta(pts_u, headings, max(3, int(round(18.0 / ds_u))))
    sagitta_10_right = np.maximum(0.0, -sagitta_10)
    sagitta_18_right = np.maximum(0.0, -sagitta_18)

    # Multi-scale causal lookback windows
    w6 = max(2, int(round(6.0 / ds_u)))
    w10 = max(2, int(round(10.0 / ds_u)))
    w15 = max(3, int(round(15.0 / ds_u)))
    w20 = max(4, int(round(20.0 / ds_u)))
    w25 = max(5, int(round(25.0 / ds_u)))
    w30 = max(6, int(round(30.0 / ds_u)))
    w8 = max(2, int(round(8.0 / ds_u)))
    w12 = max(3, int(round(12.0 / ds_u)))

    k_right_lb6 = _causal_max(k_right, w6)
    k_right_lb15 = _causal_max(k_right, w15)
    k_right_lb30 = _causal_max(k_right, w30)
    k_left_lb6 = _causal_max(k_left, w6)
    k_left_lb15 = _causal_max(k_left, w15)
    k_left_lb30 = _causal_max(k_left, w30)
    k_lane_lb15_mean = _causal_mean(k_lane, w15)
    k_abs_lb15_mean = _causal_mean(k_lane_abs, w15)

    ay_lb6 = _causal_max(ay_abs, w6)
    ay_lb15 = _causal_max(ay_abs, w15)
    ay_lb30 = _causal_max(ay_abs, w30)
    ay_right_lb15 = _causal_max(ay_right, w15)
    ay_left_lb15 = _causal_max(ay_left, w15)
    brake_def_lb15 = _causal_max(brake_deficit, w15)
    e_us_abs_lb15 = _causal_max(e_us_abs, w15)

    idx_u = np.arange(m)
    dtheta_lb10 = headings - headings[np.maximum(0, idx_u - w10)]
    dtheta_lb25 = headings - headings[np.maximum(0, idx_u - w25)]
    abs_turn_lb20 = _causal_mean(k_lane_abs, w20) * (w20 * ds_u)

    # S-curve / chicane reversal shock
    chicane_r2l = k_right_lb15 * k_left * 100.0
    chicane_l2r = k_left_lb15 * k_right * 100.0

    # Downstream preview windows
    k_right_fw8 = _preview_max(k_right, w8)
    k_right_fw20 = _preview_max(k_right, w20)
    k_left_fw8 = _preview_max(k_left, w8)
    k_left_fw20 = _preview_max(k_left, w20)
    k_lane_fw12_mean = _preview_mean(k_lane, w12)
    ay_fw12 = _preview_max(ay_abs, w12)

    # Cumulative prior exposure (shifted by 3m so it strictly reflects prior road before current point)
    shift = min(m - 1, max(1, int(round(3.0 / ds_u))))
    cummax_k_right = np.maximum.accumulate(np.concatenate([np.zeros(shift), k_right[:-shift]]))
    cummax_k_left = np.maximum.accumulate(np.concatenate([np.zeros(shift), k_left[:-shift]]))
    cummax_ay = np.maximum.accumulate(np.concatenate([np.zeros(shift), ay_abs[:-shift]]))
    cummax_e_us = np.maximum.accumulate(np.concatenate([np.zeros(shift), e_us_abs[:-shift]]))

    cum_sharp_right = np.cumsum(np.maximum(0.0, k_right - 0.04)) * ds_u
    cum_sharp_left = np.cumsum(np.maximum(0.0, k_left - 0.04)) * ds_u
    cum_sharp_total = cum_sharp_right + cum_sharp_left

    road_k_max = float(np.max(k_lane_abs)) + 1e-4
    road_ay_max = float(np.max(ay_abs)) + 1e-4
    k_abs_over_roadmax = k_lane_abs / road_k_max
    ay_over_roadmax = ay_abs / road_ay_max

    # Local spacing at original road points
    ds_local_raw = np.empty(n, dtype=np.float64)
    ds_local_raw[0] = raw_ds[0]
    ds_local_raw[-1] = raw_ds[-1]
    if n > 2:
        ds_local_raw[1:-1] = 0.5 * (raw_ds[:-1] + raw_ds[1:])

    # Stack 1m grid channels and interpolate back onto exact input road point arc-lengths s_raw
    grid_channels = (
        nonlocal_d,
        k_s15, k_s4, k_s8, k_s16,
        k_lane, k_lane_fine, k_lane_abs, k_right, k_left, k_right_fine, k_left_fine,
        pinch_risk, dk_lane, dk_lane_abs, ddk_lane_abs,
        v_rf15, v_fast, v_approach, v_lim_rf15,
        ay_signed, ay_abs, ay_right, ay_left,
        ay_fast_abs, ay_approach, brake_deficit, brake_deficit_fast,
        steer_rate, steer_rate_signed,
        e_us, e_us_abs, e_us_left, e_us_right,
        sagitta_10, sagitta_18, sagitta_10_right, sagitta_18_right,
        k_right_lb6, k_right_lb15, k_right_lb30,
        k_left_lb6, k_left_lb15, k_left_lb30,
        k_lane_lb15_mean, k_abs_lb15_mean,
        ay_lb6, ay_lb15, ay_lb30,
        ay_right_lb15, ay_left_lb15,
        brake_def_lb15, e_us_abs_lb15,
        dtheta_lb10, dtheta_lb25, abs_turn_lb20,
        chicane_r2l, chicane_l2r,
        k_right_fw8, k_right_fw20, k_left_fw8, k_left_fw20,
        k_lane_fw12_mean, ay_fw12,
        cummax_k_right, cummax_k_left, cummax_ay, cummax_e_us,
        cum_sharp_right, cum_sharp_left, cum_sharp_total,
        k_abs_over_roadmax, ay_over_roadmax,
    )

    n_feat = len(POINT_FEATURE_NAMES)
    x_pt = np.empty((n, n_feat), dtype=np.float32)
    x_pt[:, 0] = s_raw
    x_pt[:, 1] = s_raw / max(road_len, EPS)
    x_pt[:, 2] = road_len - s_raw
    x_pt[:, 3] = road_len
    x_pt[:, 4] = ds_local_raw
    # Fast vectorized linear interpolation from uniform 1m grid s_u to s_raw
    pos = np.clip(s_raw / ds_u, 0.0, m - 1.0 - 1e-9)
    idx0 = pos.astype(np.int64)
    frac = pos - idx0
    idx1 = idx0 + 1
    for j, ch in enumerate(grid_channels, start=5):
        x_pt[:, j] = (ch[idx0] * (1.0 - frac) + ch[idx1] * frac).astype(np.float32)

    # Road-level summary features
    direct_dist = float(np.linalg.norm(pts[-1] - pts[0]))
    early_end = min(m, max(4, int(round(25.0 / ds_u))))
    x_rd = np.array(
        [
            road_len,
            direct_dist,
            road_len / max(direct_dist, 1e-3),
            float(n),
            float(np.max(k_right)),
            float(np.percentile(k_right, 95)),
            float(np.percentile(k_right, 90)),
            float(np.mean(k_right)),
            float(np.max(k_left)),
            float(np.percentile(k_left, 95)),
            float(np.percentile(k_left, 90)),
            float(np.mean(k_left)),
            float(np.max(k_lane_abs)),
            float(np.percentile(k_lane_abs, 95)),
            float(np.std(k_lane_abs)),
            float(np.max(pinch_risk)),
            float(np.min(nonlocal_d)),
            float(np.max(ay_abs)),
            float(np.percentile(ay_abs, 95)),
            float(np.max(ay_right)),
            float(np.max(ay_left)),
            float(np.max(ay_fast_abs)),
            float(np.max(ay_approach)),
            float(np.max(brake_deficit)),
            float(np.max(e_us_abs)),
            float(np.max(e_us_left)),
            float(np.max(e_us_right)),
            float(np.max(sagitta_10_right)),
            float(np.max(sagitta_18_right)),
            float(np.max(np.maximum(chicane_r2l, chicane_l2r))),
            float(np.sum(k_lane_abs) * ds_u),
            float(np.sum(k_right > 0.045) * ds_u),
            float(np.sum(k_left > 0.045) * ds_u),
            float(s_u[int(np.argmax(k_right))] / max(road_len, EPS)),
            float(s_u[int(np.argmax(ay_abs))] / max(road_len, EPS)),
            float(np.max(k_lane_abs[:early_end])),
            float(np.max(pinch_risk[:early_end])),
        ],
        dtype=np.float32,
    )
    return x_pt, x_rd
