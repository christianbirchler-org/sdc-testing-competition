"""IM4SDC 道路几何解析、官方口径 OOB 标注与一维动力学/侧滑先验特征提取。"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterator, Sequence

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from shapely.geometry import LineString, box as shapely_box
from shapely.prepared import prep as shapely_prep


# 官方 BeamNG.tech 评测配置参数（RF=1.5, 最高速度 120 km/h, 车道宽 5m）
MAX_SPEED_MPS = 120.0 / 3.6  # 33.3333 m/s
LANE_WIDTH_M = 5.0
LANE_HALF_WIDTH_M = 2.5
CAR_HALF_SIZE_M = 1.0  # 官方评估器中车身为 2m x 2m 方框
RESAMPLE_STEP_M = 1.0
MIN_SEGMENT_M = 1e-6


@dataclass(frozen=True)
class RoadFeatureBundle:
    """单条道路的逐点特征、1m 等弧长序列特征与全局汇总特征。"""

    point_features: np.ndarray  # 形状: (N, F_point), float32（映射到原始路点）
    road_features: np.ndarray  # 形状: (F_road,), float32（无生成器指纹的纯物理/几何全局特征）
    arc_length: np.ndarray  # 形状: (N,), float64，原始路点累计弧长（米）
    physics_risk: np.ndarray  # 形状: (N,), float32，无监督物理先验风险（兜底/校准用）
    grid_features: np.ndarray  # 形状: (M, F_point), float32（1m 等弧长网格，供 1D 序列网络使用）
    grid_arc: np.ndarray  # 形状: (M,), float64（1m 等弧长网格坐标）


def is_valid_road(road: np.ndarray) -> bool:
    """Check that the road contains at least one usable segment."""
    return (
        road.ndim == 2
        and road.shape[1] == 2
        and len(road) >= 2
        and bool(np.all(np.isfinite(road)))
        and bool(np.any(np.linalg.norm(np.diff(road.astype(np.float64), axis=0), axis=1) > MIN_SEGMENT_M))
    )


def _iter_oob_ratios(road: np.ndarray, trajectory: np.ndarray) -> Iterator[float]:
    right_lane = LineString(road).buffer(distance=-LANE_WIDTH_M, single_sided=True)
    covered = shapely_prep(right_lane)
    for x, y in trajectory:
        car = shapely_box(
            x - CAR_HALF_SIZE_M,
            y - CAR_HALF_SIZE_M,
            x + CAR_HALF_SIZE_M,
            y + CAR_HALF_SIZE_M,
        )
        yield 0.0 if covered.covers(car) else car.difference(right_lane).area / car.area


def _closest_road_point(road: np.ndarray, position: np.ndarray) -> int:
    # The evaluator compares Euclidean norms and retains the first index on ties.
    return min(range(len(road)), key=lambda index: np.linalg.norm(road[index] - position))


def compute_road_oob_profile(
    road_points: Sequence[tuple[float, float]] | np.ndarray,
    trajectory_points: Sequence[tuple[float, float]] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the OOB fraction and the nearest road index for each partially OOB frame."""
    road = np.asarray(road_points, dtype=np.float32).astype(np.float64)
    trajectory = np.asarray(trajectory_points, dtype=np.float32).astype(np.float64)
    if len(road) < 2 or len(trajectory) == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.int64)

    ratios = np.fromiter(_iter_oob_ratios(road, trajectory), dtype=np.float64, count=len(trajectory))
    nearest = np.full(len(trajectory), -1, dtype=np.int64)
    for i in np.flatnonzero(ratios > 0.0):
        nearest[i] = _closest_road_point(road, trajectory[i])
    return ratios, nearest


def compute_oob_index(
    road_points: Sequence[tuple[float, float]] | np.ndarray,
    trajectory_points: Sequence[tuple[float, float]] | np.ndarray,
    oob_threshold: float = 0.5,
) -> int:
    """Return the road list index at the first OOB frame, or -1 for an in-lane run."""
    road = np.asarray(road_points, dtype=np.float32).astype(np.float64)
    trajectory = np.asarray(trajectory_points, dtype=np.float32).astype(np.float64)
    if len(road) < 2 or len(trajectory) == 0:
        return -1
    for position, ratio in zip(trajectory, _iter_oob_ratios(road, trajectory)):
        if ratio > oob_threshold:
            return _closest_road_point(road, position)
    return -1


def _compute_arc_length(road: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """计算原始折线的每段长度与累计弧长。"""
    seg = np.diff(road, axis=0)
    seg_len = np.linalg.norm(seg, axis=1)
    arc = np.concatenate(([0.0], np.cumsum(seg_len)))
    return seg_len, arc


def _resample_uniform(road: np.ndarray, step: float = RESAMPLE_STEP_M) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """将任意点距的道路折线重采样到等弧长网格，消除不同生成器采样密度差异。"""
    seg_len, raw_arc = _compute_arc_length(road)
    total_len = float(raw_arc[-1])
    # 剔除完全重合的相邻路点以免插值退化
    keep = np.concatenate(([True], seg_len > MIN_SEGMENT_M))
    clean_road = road[keep]
    clean_arc = raw_arc[keep]
    if len(clean_road) < 2:
        return clean_road, clean_arc, raw_arc

    n_samples = max(int(np.floor(total_len / step)) + 1, 3)
    s_grid = np.linspace(0.0, total_len, n_samples)

    # 使用保形分段三次插值（PCHIP）或线性插值保证平滑且不过冲
    try:
        from scipy.interpolate import PchipInterpolator

        if len(clean_road) >= 4:
            fx = PchipInterpolator(clean_arc, clean_road[:, 0])
            fy = PchipInterpolator(clean_arc, clean_road[:, 1])
            pts = np.column_stack([fx(s_grid), fy(s_grid)])
        else:
            pts = np.column_stack(
                [
                    np.interp(s_grid, clean_arc, clean_road[:, 0]),
                    np.interp(s_grid, clean_arc, clean_road[:, 1]),
                ]
            )
    except Exception:
        pts = np.column_stack(
            [
                np.interp(s_grid, clean_arc, clean_road[:, 0]),
                np.interp(s_grid, clean_arc, clean_road[:, 1]),
            ]
        )
    return pts, s_grid, raw_arc


def _gaussian_smooth_1d(arr: np.ndarray, sigma_pts: float) -> np.ndarray:
    """轻量纯 NumPy 一维高斯平滑，保持边界不畸变。"""
    if sigma_pts <= 0.25 or len(arr) < 3:
        return arr.copy()
    radius = max(int(np.ceil(3.0 * sigma_pts)), 1)
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (x / sigma_pts) ** 2)
    kernel /= kernel.sum()
    padded = np.pad(arr, radius, mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def _rolling_window_stats(
    arr: np.ndarray,
    step: float,
    back_m: float,
    fwd_m: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """计算 [s - back_m, s + fwd_m] 弧长窗口内的均值、最大值与能量（L2 均方根）。"""
    n = len(arr)
    b = max(int(round(back_m / step)), 0)
    f = max(int(round(fwd_m / step)), 0)
    idx = np.arange(n)
    left = np.maximum(idx - b, 0)
    right = np.minimum(idx + f + 1, n)
    counts = np.maximum(right - left, 1)

    prefix = np.concatenate(([0.0], np.cumsum(arr)))
    prefix_sq = np.concatenate(([0.0], np.cumsum(arr * arr)))
    mean_v = (prefix[right] - prefix[left]) / counts
    rms_v = np.sqrt(np.maximum((prefix_sq[right] - prefix_sq[left]) / counts, 0.0))

    # 利用 scipy.ndimage.maximum_filter1d 或纯 NumPy 滑动最大值
    win = b + f + 1
    if win <= 1:
        max_v = arr.copy()
    else:
        # 使用滑动块最大值的向量化实现（对于单条道路 ~200-500m 极快）
        padded = np.pad(arr, (b, f), mode="edge")
        # 利用 stride_tricks 构造只读窗口视图
        from numpy.lib.stride_tricks import sliding_window_view

        max_v = np.max(sliding_window_view(padded, win), axis=1)
    return mean_v, max_v, rms_v


def _simulate_speed_and_drift(
    kappa_lane: np.ndarray,
    dkappa_ds: np.ndarray,
    step: float,
    a_lat_plan: float,
    a_lat_grip: float,
    a_acc_base: float,
    a_brake: float,
    lookahead_m: float,
) -> dict[str, np.ndarray]:
    """一维前向-后向动力学速度剖面与有限视距自动驾驶侧向漂移仿真器。

    模拟 BeamNG.tech 内置 autopilot（RF=1.5, max_speed=120km/h）：
    1. 计算理想安全速度剖面 v_safe（全局前瞻制动约束）；
    2. 计算有限视距 + 激进规划横向加速度下的自动驾驶实际速度 v_auto；
    3. 计算每米的离心加速度、横向冲击（jerk）、制动赤字与带阻尼积分的横向漂移量。
    """
    n = len(kappa_lane)
    abs_k = np.abs(kappa_lane)
    eps = 1e-4

    # 1. 理想安全速度剖面（真实轮胎抓地力极限 a_lat_grip）
    v_curv_safe = np.minimum(MAX_SPEED_MPS, np.sqrt(a_lat_grip / (abs_k + eps)))
    two_ab_step = 2.0 * a_brake * step
    v_bwd_list = v_curv_safe.tolist()
    for i in range(n - 2, -1, -1):
        v_prev = math.sqrt(v_bwd_list[i + 1] * v_bwd_list[i + 1] + two_ab_step)
        if v_prev < v_bwd_list[i]:
            v_bwd_list[i] = v_prev

    inv_vmax_sq = 1.0 / (MAX_SPEED_MPS * MAX_SPEED_MPS)
    v_safe_list = [0.0] * n
    for i in range(1, n):
        v_curr = v_safe_list[i - 1]
        a_eff = a_acc_base * max(0.25, 1.0 - 0.55 * v_curr * v_curr * inv_vmax_sq)
        v_next = math.sqrt(v_curr * v_curr + 2.0 * a_eff * step)
        vb = v_bwd_list[i]
        v_safe_list[i] = vb if vb < v_next else v_next
    v_safe = np.asarray(v_safe_list, dtype=np.float64)

    # 2. 有限视距激进 autopilot 速度剖面（向量化计算每点前瞻制动目标速）
    v_curv_plan = np.minimum(MAX_SPEED_MPS, np.sqrt(a_lat_plan / (abs_k + eps)))
    h_pts = max(int(round(lookahead_m / step)), 1)
    padded_plan_sq = np.pad(v_curv_plan * v_curv_plan, (0, h_pts), mode="edge")
    win_sq = sliding_window_view(padded_plan_sq, h_pts + 1)
    brake_allowance = 2.0 * a_brake * (np.arange(h_pts + 1, dtype=np.float64) * step)
    v_target_list = np.sqrt(np.min(win_sq + brake_allowance[None, :], axis=1)).tolist()

    v_auto_list = [0.0] * n
    for i in range(1, n):
        v_curr = v_auto_list[i - 1]
        v_sq = v_curr * v_curr
        a_eff = a_acc_base * max(0.25, 1.0 - 0.55 * v_sq * inv_vmax_sq)
        v_cap = math.sqrt(v_sq + 2.0 * a_eff * step)
        v_floor = math.sqrt(v_sq - two_ab_step) if v_sq > two_ab_step else 0.0
        vt = v_target_list[i]
        if vt < v_floor:
            v_auto_list[i] = v_floor
        elif vt > v_cap:
            v_auto_list[i] = v_cap
        else:
            v_auto_list[i] = vt
    v_auto = np.asarray(v_auto_list, dtype=np.float64)

    # 3. 动力学失稳指标与滞后侧滑漂移积分（捕捉弯心后 5~25m 的实际出界滞后）
    signed_lat_acc = (v_auto * v_auto) * kappa_lane
    abs_lat_acc = np.abs(signed_lat_acc)
    lat_jerk = (v_auto ** 3) * np.abs(dkappa_ds)
    v_excess = np.maximum(0.0, v_auto - v_safe)
    overspeed_ratio = v_auto / np.maximum(v_safe, 1.5)
    kinetic_excess = np.maximum(0.0, v_auto * v_auto - v_safe * v_safe)

    # 简化二阶侧滑/横向偏移动力学模型 + 模拟行驶时间与时间积分侧向冲量（单条道路 < 0.3ms）
    y_drift_list = [0.0] * n
    signed_y_list = [0.0] * n
    sim_time_list = [0.0] * n
    lat_impulse_list = [0.0] * n
    vy_prev = 0.0
    sy_prev = 0.0
    svy_prev = 0.0
    yd_prev = 0.0
    t_cum = 0.0
    imp_prev = 0.0
    kp_center = 1.6
    kd_damp = 2.4

    abs_lat_list = abs_lat_acc.tolist()
    sgn_lat_list = signed_lat_acc.tolist()
    dk_list = dkappa_ds.tolist()
    jerk_list = lat_jerk.tolist()

    for i in range(1, n):
        va = v_auto_list[i]
        dt = step / (va if va > 2.5 else 2.5)
        t_cum += dt
        sim_time_list[i] = t_cum

        excess_mag = abs_lat_list[i] - a_lat_grip
        if excess_mag < 0.0:
            excess_mag = 0.0
        # 指数衰减时间积分侧向冲量（衰减时间常数 ~1.0s，直接刻画高速持续超限漂移积累）
        decay = math.exp(-dt)
        imp_prev = imp_prev * decay + excess_mag * dt
        lat_impulse_list[i] = imp_prev

        sgn_l = sgn_lat_list[i]
        excess_signed = excess_mag if sgn_l > 0.0 else (-excess_mag if sgn_l < 0.0 else 0.0)
        dk_i = dk_list[i]
        jk_i = jerk_list[i]
        if jk_i > 150.0:
            jk_i = 150.0
        steer_lag = 0.015 * jk_i * (1.0 if dk_i > 0.0 else (-1.0 if dk_i < 0.0 else 0.0))
        ay = excess_signed + steer_lag - kp_center * sy_prev - kd_damp * svy_prev
        svy_prev += ay * dt
        sy_prev += svy_prev * dt
        signed_y_list[i] = sy_prev

        ay_abs = excess_mag - 1.2 * yd_prev - 2.0 * vy_prev
        vy_prev += ay_abs * dt
        if vy_prev < 0.0:
            vy_prev = 0.0
        yd_prev += vy_prev * dt
        if yd_prev < 0.0:
            yd_prev = 0.0
        y_drift_list[i] = yd_prev

    y_drift = np.asarray(y_drift_list, dtype=np.float64)
    signed_y_drift = np.asarray(signed_y_list, dtype=np.float64)
    sim_time = np.asarray(sim_time_list, dtype=np.float64)
    lat_impulse = np.asarray(lat_impulse_list, dtype=np.float64)

    return {
        "v_safe": v_safe,
        "v_auto": v_auto,
        "v_excess": v_excess,
        "overspeed_ratio": overspeed_ratio,
        "kinetic_excess": kinetic_excess,
        "signed_lat_acc": signed_lat_acc,
        "abs_lat_acc": abs_lat_acc,
        "lat_jerk": lat_jerk,
        "y_drift": y_drift,
        "abs_signed_drift": np.abs(signed_y_drift),
        "signed_y_drift": signed_y_drift,
        "sim_time": sim_time,
        "lat_impulse": lat_impulse,
    }


def extract_road_features(road_points: Sequence[tuple[float, float]] | np.ndarray) -> RoadFeatureBundle:
    """提取融合几何先验、右车道非对称性与三套车辆动力学侧滑剖面的逐点、等弧长序列及全局特征。

    所有坐标先按 protobuf float32 截断，再经 1m 等弧长重采样；全局特征严格剔除原始点距等生成器指纹，
    确保跨道路生成器（frenetic / frenetic_v / ambiegen 及隐藏生成器）强泛化。
    """
    road = np.asarray(road_points, dtype=np.float32).astype(np.float64)
    n_orig = len(road)
    pts_u, s_u, raw_arc = _resample_uniform(road) if n_orig else (road, np.empty(0), np.empty(0))
    if len(s_u) < 3:
        zero_pt = np.zeros((n_orig, 76), dtype=np.float32)
        zero_rd = np.zeros((32,), dtype=np.float32)
        arc = np.zeros(n_orig, dtype=np.float64)
        return RoadFeatureBundle(zero_pt, zero_rd, arc, np.zeros(n_orig, dtype=np.float32), zero_pt, arc)

    # Bound the feature windows when a road is shorter than a vehicle.
    total_len = float(raw_arc[-1])
    step = max(float(s_u[1] - s_u[0]), 0.1)

    # 2. 计算平滑切向量、航向角、带符号曲率 kappa 与曲率变化率 dkappa/ds
    seg_u = np.diff(pts_u, axis=0)
    seg_len_u = np.maximum(np.linalg.norm(seg_u, axis=1), 1e-6)
    heading = np.arctan2(seg_u[:, 1], seg_u[:, 0])
    dtheta = (np.diff(heading) + np.pi) % (2.0 * np.pi) - np.pi
    kappa_raw = np.zeros(len(pts_u), dtype=np.float64)
    kappa_raw[1:-1] = dtheta / np.maximum(0.5 * (seg_len_u[1:] + seg_len_u[:-1]), 1e-6)
    kappa_raw[0] = kappa_raw[1]
    kappa_raw[-1] = kappa_raw[-2]

    # 多尺度平滑曲率（抑制离散折线噪声，同时保留急弯峰值）
    kappa_s1 = _gaussian_smooth_1d(kappa_raw, sigma_pts=1.5 / step)
    kappa_s3 = _gaussian_smooth_1d(kappa_raw, sigma_pts=4.0 / step)
    abs_k1 = np.abs(kappa_s1)
    abs_k3 = np.abs(kappa_s3)

    # 3. 右车道非对称有效曲率（右转时右车道在内侧半径缩减 2.5m，左转时在外侧增大 2.5m）
    denom_lane = np.maximum(1.0 + LANE_HALF_WIDTH_M * kappa_s1, 0.12)
    kappa_lane = kappa_s1 / denom_lane
    abs_k_lane = np.abs(kappa_lane)
    # 右边界 5m 处几何自交/挤扁风险指标
    right_pinch = np.maximum(0.0, -(1.0 + LANE_WIDTH_M * kappa_s1))
    is_right_turn = (kappa_s1 < 0.0).astype(np.float64)

    # 曲率一阶与二阶导数（弯道切入冲击与曲率加速度）
    dkappa_ds = np.gradient(kappa_lane, step)
    abs_dkappa = np.abs(dkappa_ds)
    d2kappa_ds2 = np.gradient(dkappa_ds, step)

    # 航向角累计变化量与 S 弯（变向弯道）检测指标
    unwrapped_heading = np.unwrap(heading)
    heading_at_pt = np.concatenate((unwrapped_heading[:1], unwrapped_heading))
    # 过去 25m 与 50m 的净转角 vs 绝对累计转角（差值大意味着连续 S 弯摆动）
    cum_abs_turn = np.concatenate(([0.0], np.cumsum(np.abs(dtheta)), [0.0]))
    if len(cum_abs_turn) > len(pts_u):
        cum_abs_turn = cum_abs_turn[: len(pts_u)]
    elif len(cum_abs_turn) < len(pts_u):
        cum_abs_turn = np.pad(cum_abs_turn, (0, len(pts_u) - len(cum_abs_turn)), mode="edge")

    s_curve_25 = np.zeros(len(pts_u), dtype=np.float64)
    net_turn_25 = np.zeros(len(pts_u), dtype=np.float64)
    net_turn_50 = np.zeros(len(pts_u), dtype=np.float64)
    w25 = max(int(round(25.0 / step)), 1)
    w50 = max(int(round(50.0 / step)), 1)
    idx_u = np.arange(len(pts_u))
    l25 = np.maximum(idx_u - w25, 0)
    l50 = np.maximum(idx_u - w50, 0)
    net_turn_25 = np.abs(heading_at_pt - heading_at_pt[l25])
    net_turn_50 = np.abs(heading_at_pt - heading_at_pt[l50])
    total_turn_25 = cum_abs_turn - cum_abs_turn[l25]
    s_curve_25 = np.maximum(0.0, total_turn_25 - net_turn_25)

    # 曲率变号强度（前 15m 最小与最大符号曲率的乘积负部，专抓急变向 S 弯）
    _, k_max_b15, _ = _rolling_window_stats(kappa_lane, step, back_m=15.0, fwd_m=0.0)
    _, k_negmax_b15, _ = _rolling_window_stats(-kappa_lane, step, back_m=15.0, fwd_m=0.0)
    k_min_b15 = -k_negmax_b15
    chicane_intensity = np.maximum(0.0, -k_max_b15 * k_min_b15)

    # 4. 三套物理动力学速度与侧滑仿真器（覆盖 ETK800 真实加速、RF=1.5 激进过弯与短视急弯失控）
    sim_rf15 = _simulate_speed_and_drift(
        kappa_lane=kappa_lane,
        dkappa_ds=dkappa_ds,
        step=step,
        a_lat_plan=11.5,  # RF=1.5 激进过弯规划
        a_lat_grip=7.2,  # 实际车道稳定横向极限
        a_acc_base=4.8,
        a_brake=7.5,
        lookahead_m=32.0,
    )
    sim_myopic = _simulate_speed_and_drift(
        kappa_lane=kappa_lane,
        dkappa_ds=dkappa_ds,
        step=step,
        a_lat_plan=13.5,  # 更短视/更激进情景（捕捉突发急弯失控）
        a_lat_grip=6.0,
        a_acc_base=5.2,
        a_brake=6.5,
        lookahead_m=18.0,
    )
    sim_etk = _simulate_speed_and_drift(
        kappa_lane=kappa_lane,
        dkappa_ds=dkappa_ds,
        step=step,
        a_lat_plan=10.5,  # 贴近 BeamNG 默认 ETK800 轿车真实纵横向加速度曲线
        a_lat_grip=6.5,
        a_acc_base=3.2,
        a_brake=7.0,
        lookahead_m=28.0,
    )

    # 5. 多尺度前瞻/回溯几何与动力学窗口特征（专门捕捉弯道入口 -> 弯心 -> 滞后出界的全过程）
    # 回溯窗口（过去已经历的曲率与离心力累积，捕捉漂移滞后）
    k_mean_b10, k_max_b10, _ = _rolling_window_stats(abs_k_lane, step, back_m=10.0, fwd_m=0.0)
    k_mean_b25, k_max_b25, k_rms_b25 = _rolling_window_stats(abs_k_lane, step, back_m=25.0, fwd_m=0.0)
    k_mean_b50, k_max_b50, _ = _rolling_window_stats(abs_k_lane, step, back_m=50.0, fwd_m=0.0)
    # 前瞻窗口（前方即将进入的曲率，捕捉入弯前制动压力）
    k_mean_f15, k_max_f15, _ = _rolling_window_stats(abs_k_lane, step, back_m=0.0, fwd_m=15.0)
    k_mean_f35, k_max_f35, _ = _rolling_window_stats(abs_k_lane, step, back_m=0.0, fwd_m=35.0)
    # 过去直道助跑长度代理：前 60m 内平均曲率的倒数感（低曲率代表长直道高速助跑）
    k_mean_b80, _, _ = _rolling_window_stats(abs_k_lane, step, back_m=80.0, fwd_m=0.0)
    straight_runup_proxy = 1.0 / (k_mean_b80 + 0.005)

    # 动力学指标回溯滞后特征（物理上 OOB 往往在最大横向加速度/超速后的 5~25m 出现）
    lat_mean_b15, lat_max_b15, _ = _rolling_window_stats(sim_rf15["abs_lat_acc"], step, back_m=15.0, fwd_m=0.0)
    lat_mean_b30, lat_max_b30, _ = _rolling_window_stats(sim_rf15["abs_lat_acc"], step, back_m=30.0, fwd_m=0.0)
    exc_mean_b20, exc_max_b20, _ = _rolling_window_stats(sim_rf15["v_excess"], step, back_m=20.0, fwd_m=0.0)
    drift_mean_b15, drift_max_b15, _ = _rolling_window_stats(sim_rf15["y_drift"], step, back_m=15.0, fwd_m=0.0)
    drift_m_b15, drift_m_max_b15, _ = _rolling_window_stats(sim_myopic["y_drift"], step, back_m=15.0, fwd_m=0.0)
    jerk_mean_b15, jerk_max_b15, _ = _rolling_window_stats(sim_rf15["lat_jerk"], step, back_m=15.0, fwd_m=0.0)

    # 6. 累计历史风险暴露（已行驶路程中遇到过的最大横向加速度/最大曲率，帮助生存模型理解“能否活到这里”）
    cummax_k = np.maximum.accumulate(abs_k_lane)
    cummax_lat = np.maximum.accumulate(sim_rf15["abs_lat_acc"])
    cummax_drift = np.maximum.accumulate(sim_rf15["y_drift"])
    cum_excess_energy = np.cumsum(sim_rf15["kinetic_excess"]) * step
    # 相对全路极值比例（突出本条路上的最危险弯道）
    road_max_k = max(float(np.max(abs_k_lane)), 1e-6)
    road_max_lat = max(float(np.max(sim_rf15["abs_lat_acc"])), 1e-6)
    road_max_drift = max(float(np.max(sim_rf15["y_drift"])), 1e-6)

    # 距道路终点/起点距离、曲率峰值滞后特征（当前点与过去 20m 内最大曲率的比值）
    rel_k_to_b25 = abs_k_lane / np.maximum(k_max_b25, 1e-6)
    rel_lat_to_b15 = sim_rf15["abs_lat_acc"] / np.maximum(lat_max_b15, 1e-6)

    # 拼接等弧长网格上的逐点特征矩阵（共 64 维网格特征 + 2 维原始采样局部特征 = 66 维）
    grid_cols = [
        # --- 空间位置与几何基础 (12) ---
        s_u,
        s_u / total_len,
        total_len - s_u,
        np.full_like(s_u, total_len),
        kappa_s1,
        abs_k1,
        kappa_s3,
        abs_k3,
        kappa_lane,
        abs_k_lane,
        right_pinch,
        is_right_turn,
        # --- 曲率导数与 S 弯摆动 (8) ---
        dkappa_ds,
        abs_dkappa,
        d2kappa_ds2,
        np.abs(d2kappa_ds2),
        net_turn_25,
        net_turn_50,
        s_curve_25,
        chicane_intensity,
        # --- 多尺度回溯/前瞻曲率窗口 (12) ---
        k_mean_b10,
        k_max_b10,
        k_mean_b25,
        k_max_b25,
        k_rms_b25,
        k_mean_b50,
        k_max_b50,
        k_mean_f15,
        k_max_f15,
        k_mean_f35,
        k_max_f35,
        straight_runup_proxy,
        # --- RF=1.5 动力学仿真特征 (11) ---
        sim_rf15["v_safe"],
        sim_rf15["v_auto"],
        sim_rf15["v_excess"],
        sim_rf15["overspeed_ratio"],
        sim_rf15["kinetic_excess"],
        sim_rf15["signed_lat_acc"],
        sim_rf15["abs_lat_acc"],
        sim_rf15["lat_jerk"],
        sim_rf15["y_drift"],
        sim_rf15["abs_signed_drift"],
        sim_rf15["signed_y_drift"],
        # --- 短视激进动力学仿真特征 (5) ---
        sim_myopic["v_excess"],
        sim_myopic["abs_lat_acc"],
        sim_myopic["y_drift"],
        sim_myopic["abs_signed_drift"],
        sim_myopic["kinetic_excess"],
        # --- 动力学滞后窗口特征 (10) ---
        lat_mean_b15,
        lat_max_b15,
        lat_mean_b30,
        lat_max_b30,
        exc_mean_b20,
        exc_max_b20,
        drift_mean_b15,
        drift_max_b15,
        drift_m_b15,
        drift_m_max_b15,
        # --- 历史累计暴露与相对极值 (6) ---
        jerk_max_b15,
        cummax_k,
        cummax_lat,
        cummax_drift,
        cum_excess_energy,
        abs_k_lane / road_max_k,
        # 补足到 64 维网格特征
    ]
    # 额外再加入 12 个高区分度特征：相对比值 + ETK800 真实加速动力学 + 原始离散曲率尖峰 + 时间积分侧向冲量（共 76 维）
    grid_cols.extend(
        [
            sim_rf15["abs_lat_acc"] / road_max_lat,
            rel_k_to_b25,
            kappa_raw,
            np.abs(kappa_raw),
            sim_etk["v_auto"],
            sim_etk["v_excess"],
            sim_etk["abs_lat_acc"],
            sim_etk["signed_lat_acc"],
            sim_etk["y_drift"],
            sim_etk["abs_signed_drift"],
            sim_etk["sim_time"],
            sim_etk["lat_impulse"],
        ]
    )
    grid_mat = np.column_stack(grid_cols)  # (M, 76)

    # 7. 将等弧长网格特征线性插值映射回每个原始路点 raw_arc
    # 注意：用 searchsorted + 线性插值一次完成全列向量化，速度极快
    pos_idx = np.searchsorted(s_u, raw_arc, side="right") - 1
    pos_idx = np.clip(pos_idx, 0, max(len(s_u) - 2, 0))
    if len(s_u) > 1:
        denom = np.maximum(s_u[pos_idx + 1] - s_u[pos_idx], 1e-9)
        alpha = np.clip((raw_arc - s_u[pos_idx]) / denom, 0.0, 1.0)[:, None]
        point_feats = (1.0 - alpha) * grid_mat[pos_idx] + alpha * grid_mat[pos_idx + 1]
    else:
        point_feats = np.repeat(grid_mat, n_orig, axis=0)

    # 8. 无监督物理先验风险（结合侧滑漂移滞后 + 过弯超速 + 横向加速度）
    # 用于极端冷启动（无预训练且无 Initialize 数据）兜底，同时可作模型辅助特征
    phys_grid = (
        0.40 * np.clip(drift_max_b15 / 1.8, 0.0, 3.0)
        + 0.25 * np.clip(sim_rf15["abs_signed_drift"] / 1.5, 0.0, 3.0)
        + 0.20 * np.clip((lat_max_b15 - 6.5) / 4.5, 0.0, 3.0)
        + 0.15 * np.clip(exc_max_b20 / 6.0, 0.0, 3.0)
    )
    # 抑制前 12m（起步加速阶段极少真正 OOB）
    phys_grid *= np.clip((s_u - 5.0) / 12.0, 0.0, 1.0)
    if len(s_u) > 1:
        phys_risk = (1.0 - alpha[:, 0]) * phys_grid[pos_idx] + alpha[:, 0] * phys_grid[pos_idx + 1]
    else:
        phys_risk = np.zeros(n_orig, dtype=np.float64)

    # 9. 提取无生成器指纹的纯物理/几何道路级全局汇总特征（严格剔除 n_orig / 原始点距，提升跨生成器泛化）
    direct_dist = float(np.linalg.norm(road[-1] - road[0]))
    tortuosity = total_len / max(direct_dist, 1.0)
    right_k = np.maximum(0.0, -kappa_lane)
    left_k = np.maximum(0.0, kappa_lane)

    road_feats = np.array(
        [
            total_len,
            direct_dist,
            tortuosity,
            float(np.max(sim_etk["y_drift"])),
            float(np.max(sim_etk["abs_lat_acc"])),
            float(np.max(sim_etk["lat_impulse"])),
            float(np.max(abs_k_lane)),
            float(np.percentile(abs_k_lane, 95)),
            float(np.percentile(abs_k_lane, 90)),
            float(np.mean(abs_k_lane)),
            float(np.max(right_k)),
            float(np.max(left_k)),
            float(np.max(right_pinch)),
            float(np.max(abs_dkappa)),
            float(np.percentile(abs_dkappa, 95)),
            float(np.max(s_curve_25)),
            float(np.max(chicane_intensity)),
            float(np.max(sim_rf15["v_auto"])),
            float(np.max(sim_rf15["v_excess"])),
            float(np.percentile(sim_rf15["v_excess"], 95)),
            float(np.sum(sim_rf15["v_excess"] > 1.0) * step),
            float(np.max(sim_rf15["abs_lat_acc"])),
            float(np.percentile(sim_rf15["abs_lat_acc"], 95)),
            float(np.sum(sim_rf15["abs_lat_acc"] > 7.2) * step),
            float(np.max(sim_rf15["lat_jerk"])),
            float(np.max(sim_rf15["y_drift"])),
            float(np.max(sim_rf15["abs_signed_drift"])),
            float(np.max(sim_myopic["y_drift"])),
            float(np.max(sim_myopic["abs_lat_acc"])),
            float(np.sum(sim_rf15["kinetic_excess"]) * step),
            float(np.max(phys_grid)),
            float(np.sum(phys_grid > 0.6) * step),
        ],
        dtype=np.float32,
    )

    # 清理极端 NaN/Inf 数值确保推理零崩溃
    grid_feats = np.nan_to_num(grid_mat, nan=0.0, posinf=1e4, neginf=-1e4).astype(np.float32)
    point_feats = np.nan_to_num(point_feats, nan=0.0, posinf=1e4, neginf=-1e4).astype(np.float32)
    road_feats = np.nan_to_num(road_feats, nan=0.0, posinf=1e4, neginf=-1e4).astype(np.float32)
    phys_risk = np.nan_to_num(phys_risk, nan=0.0, posinf=10.0, neginf=0.0).astype(np.float32)

    return RoadFeatureBundle(
        point_features=point_feats,
        road_features=road_feats,
        arc_length=raw_arc,
        physics_risk=phys_risk,
        grid_features=grid_feats,
        grid_arc=s_u,
    )
