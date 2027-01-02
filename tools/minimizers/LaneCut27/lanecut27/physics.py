"""Fast road geometry, vehicle dynamics and exact trajectory supervision.

Coordinates and distances are in metres. Positive curvature denotes a left
turn. Positive lateral displacement denotes motion towards the right shoulder.

The feature matrix retains the individual statistics for all nine requested
spatial windows, including algebraically redundant statistics useful to trees.

LaneCut27 v2 adds global axis-aligned vehicle-box orientation, signed
lookahead chord deviations, multi-horizon acceleration and curvature
exposure integrals, and pre-corner entry-speed interactions.

All spatial features are evaluated in road arc-length coordinates. Dynamic
tracking is integrated in right-lane arc-length coordinates. Consecutive
duplicate road points share geometric and dynamic states.
"""

from __future__ import annotations

import numpy as np
import shapely
from scipy.signal import lfilter
from scipy.spatial.distance import cdist


_EPS = 1.0e-9

_ROAD_WINDOWS = (
    (-40.0, 0.0),
    (-20.0, 0.0),
    (-10.0, 0.0),
    (-5.0, 0.0),
    (0.0, 5.0),
    (0.0, 10.0),
    (0.0, 20.0),
    (-4.0, 4.0),
    (-8.0, 8.0),
)

_WINDOW_NAMES = (
    "back40",
    "back20",
    "back10",
    "back5",
    "fwd5",
    "fwd10",
    "fwd20",
    "center4",
    "center8",
)

_DYNAMICS_WINDOWS = ((-8.0, 0.0), (-15.0, 0.0))

_CHORD_SPANS = (10.0, 20.0, 30.0)
_CHORD_HALF_SPANS = np.asarray(
    _CHORD_SPANS,
    dtype=np.float64,
)[:, None] * 0.5

_EXCESS_HORIZONS = (10.0, 20.0)
_TURN_HORIZONS = (12.0, 25.0)

_EXCESS_THRESHOLDS = (7.5, 10.0)
_EXCESS_THRESHOLD_NAMES = ("7p5", "10p0")


def _as_xy(points, *, trajectory: bool = False) -> np.ndarray:
    """Convert numeric coordinates or protobuf repeated points to an Nx2 array."""
    if points is None:
        return np.empty((0, 2), dtype=np.float64)

    if isinstance(points, np.ndarray):
        a = np.asarray(points, dtype=np.float64)
    else:
        try:
            if len(points) == 0:
                return np.empty((0, 2), dtype=np.float64)
            if hasattr(points[0], "x"):
                a = np.asarray(
                    [(p.x, p.y) for p in points],
                    dtype=np.float64,
                )
            else:
                a = np.asarray(points, dtype=np.float64)
        except (TypeError, IndexError):
            a = np.asarray(
                [(p.x, p.y) for p in points],
                dtype=np.float64,
            )

    if a.size == 0:
        return np.empty((0, 2), dtype=np.float64)

    if a.ndim != 2 or a.shape[1] < 2:
        raise ValueError("Expected coordinates with shape (N, 2)")

    a = np.ascontiguousarray(a[:, :2], dtype=np.float64)
    good = np.isfinite(a).all(axis=1)

    if good.all():
        return a

    if trajectory:
        return np.ascontiguousarray(a[good])

    # Preserve road indices while repairing invalid coordinates.
    a = a.copy()
    idx = np.arange(len(a), dtype=np.float64)

    for j in range(2):
        finite = np.isfinite(a[:, j])
        if finite.any():
            a[:, j] = np.interp(idx, idx[finite], a[finite, j])
        else:
            a[:, j] = 0.0

    return a


def _arc_coordinates(p: np.ndarray) -> np.ndarray:
    if len(p) == 0:
        return np.empty(0, dtype=np.float64)

    d = np.diff(p, axis=0)
    ds = np.hypot(d[:, 0], d[:, 1])

    return np.concatenate(([0.0], np.cumsum(ds)))


def _spatial_derivative(
    x: np.ndarray,
    s: np.ndarray,
) -> np.ndarray:
    """Nonuniform three-point derivative with duplicate-safe endpoints."""
    n = len(x)

    if n < 2:
        return np.zeros(n, dtype=np.float64)

    h = np.diff(s)
    slope = np.divide(
        np.diff(x),
        h,
        out=np.zeros(n - 1, dtype=np.float64),
        where=h > _EPS,
    )

    out = np.empty(n, dtype=np.float64)
    out[0] = slope[0]
    out[-1] = slope[-1]

    if n > 2:
        den = h[:-1] + h[1:]
        out[1:-1] = np.divide(
            h[1:] * slope[:-1] + h[:-1] * slope[1:],
            den,
            out=np.zeros(n - 2, dtype=np.float64),
            where=den > _EPS,
        )

    return out


class _SpatialWindows:
    """Distance-weighted interval statistics on an irregular arc-length grid.

    Samples represent Voronoi cells along the road. Integrals account for
    partial cells at both interval boundaries. Extrema use a sparse table.
    """

    __slots__ = (
        "s",
        "edges",
        "widths",
        "lo",
        "hi",
        "left",
        "right",
        "length",
        "levels",
        "other",
        "n",
    )

    def __init__(self, s: np.ndarray, ranges):
        self.s = s
        self.n = len(s)

        if self.n == 0:
            raise ValueError("Spatial windows require a nonempty grid")

        self.edges = np.concatenate(
            ([s[0]], 0.5 * (s[:-1] + s[1:]), [s[-1]])
        )
        self.widths = np.diff(self.edges)

        bounds = np.asarray(ranges, dtype=np.float64)

        self.lo = np.clip(
            s[None, :] + bounds[:, 0, None],
            s[0],
            s[-1],
        )
        self.hi = np.clip(
            s[None, :] + bounds[:, 1, None],
            s[0],
            s[-1],
        )

        mid = self.edges[1:-1]

        self.left = np.searchsorted(mid, self.lo, side="right")
        self.right = np.searchsorted(mid, self.hi, side="right")
        self.right = np.maximum(self.left, self.right)

        self.length = self.hi - self.lo

        count = self.right - self.left + 1
        self.levels = np.frexp(count)[1].astype(np.intp) - 1
        self.other = self.right - (1 << self.levels) + 1

    def integral(self, x: np.ndarray) -> np.ndarray:
        prefix = np.empty(self.n + 1, dtype=np.float64)
        prefix[0] = 0.0
        np.cumsum(x * self.widths, out=prefix[1:])

        left_value = (
            prefix[self.left]
            + x[self.left] * (self.lo - self.edges[self.left])
        )
        right_value = (
            prefix[self.right]
            + x[self.right] * (self.hi - self.edges[self.right])
        )

        return right_value - left_value

    def mean(
        self,
        x: np.ndarray,
        integral: np.ndarray | None = None,
    ) -> np.ndarray:
        if integral is None:
            integral = self.integral(x)

        return np.divide(
            integral,
            self.length,
            out=np.broadcast_to(x, self.length.shape).copy(),
            where=self.length > _EPS,
        )

    def extrema(
        self,
        x: np.ndarray,
        *,
        minimum: bool = False,
    ) -> np.ndarray:
        op = np.minimum if minimum else np.maximum
        depth = int(self.levels.max()) + 1

        table = np.empty((depth, self.n), dtype=np.float64)
        table[0] = x

        for level in range(1, depth):
            half = 1 << (level - 1)
            valid = self.n - 2 * half + 1

            if valid > 0:
                op(
                    table[level - 1, :valid],
                    table[level - 1, half:half + valid],
                    out=table[level, :valid],
                )

        return op(
            table[self.levels, self.left],
            table[self.levels, self.other],
        )


def _backward_integrals(
    x: np.ndarray,
    s: np.ndarray,
    edges: np.ndarray,
    widths: np.ndarray,
    horizons: tuple[float, ...],
) -> np.ndarray:
    """Integrate multiple nonnegative signals over backward metric windows.

    Parameters
    ----------
    x
        Array of shape (C, N) containing C spatial signals.
    s
        Strictly increasing road arc coordinates, or a singleton grid.
    edges, widths
        Voronoi-cell boundaries and widths from _SpatialWindows.
    horizons
        Backward window lengths in metres.

    Returns
    -------
    np.ndarray
        Array of shape (C, H, N). Each entry is the unnormalized integral
        over [max(s[0], s[i] - horizon), s[i]].

    The current-point primitive and cumulative integrals are shared across
    horizons. Partial boundary cells are included exactly under the same
    piecewise-constant spatial convention as _SpatialWindows.integral.
    """
    signals = np.asarray(x, dtype=np.float64)

    if signals.ndim == 1:
        signals = signals[None, :]

    spans = np.asarray(horizons, dtype=np.float64)[:, None]
    lo = np.maximum(s[None, :] - spans, s[0])

    left = np.searchsorted(edges[1:-1], lo, side="right")
    left_offset = lo - edges[left]

    prefix = np.empty(
        (signals.shape[0], len(s) + 1),
        dtype=np.float64,
    )
    prefix[:, 0] = 0.0

    np.cumsum(
        signals * widths[None, :],
        axis=1,
        out=prefix[:, 1:],
    )

    # s[i] lies in its own Voronoi cell. The right boundary is shared
    # by every backward horizon and needs to be evaluated only once.
    current = (
        prefix[:, :-1]
        + signals * (s - edges[:-1])[None, :]
    )

    lower = (
        prefix[:, left]
        + signals[:, left] * left_offset[None, :, :]
    )

    result = current[:, None, :] - lower

    # Suppress negative roundoff from subtracting cumulative integrals.
    np.maximum(result, 0.0, out=result)

    return result


def _signed_chord_deviations(
    p: np.ndarray,
    s: np.ndarray,
) -> np.ndarray:
    """Signed perpendicular deviations from centred metric chords.

    The chord endpoints are linearly interpolated at s-L/2 and s+L/2,
    clamped to the available road extent. A positive deviation places
    the sampled road point to the right of the directed chord, consistent
    with positive curvature for an ordinary left-turn arc.

    Degenerate chords have zero deviation. The returned shape is
    (3, N) for spans of 10, 20 and 30 metres.
    """
    lo = np.maximum(s[None, :] - _CHORD_HALF_SPANS, s[0])
    hi = np.minimum(s[None, :] + _CHORD_HALF_SPANS, s[-1])

    x0 = np.interp(lo, s, p[:, 0])
    y0 = np.interp(lo, s, p[:, 1])
    x1 = np.interp(hi, s, p[:, 0])
    y1 = np.interp(hi, s, p[:, 1])

    dx = x1 - x0
    dy = y1 - y0

    chord_length = np.hypot(dx, dy)

    # Dot the point-to-chord-origin displacement with the unit right
    # normal (dy, -dx) / ||chord||.
    signed_area = (
        dy * (p[None, :, 0] - x0)
        - dx * (p[None, :, 1] - y0)
    )

    return np.divide(
        signed_area,
        chord_length,
        out=np.zeros_like(signed_area),
        where=chord_length > _EPS,
    )


def _road_geometry(
    p: np.ndarray,
    s: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return signed turn, curvature, unit tangent and unit right normal."""
    n = len(p)

    if n < 2:
        return (
            np.zeros(n),
            np.zeros(n),
            np.tile(np.array([1.0, 0.0]), (n, 1)),
            np.tile(np.array([0.0, -1.0]), (n, 1)),
        )

    d = np.diff(p, axis=0)
    h = np.diff(s)
    heading_seg = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))

    heading = np.empty(n, dtype=np.float64)
    heading[0] = heading_seg[0]
    heading[-1] = heading_seg[-1]

    turn = np.zeros(n, dtype=np.float64)
    kappa = np.zeros(n, dtype=np.float64)

    if n > 2:
        turn[1:-1] = np.diff(heading_seg)

        span = np.maximum(h[:-1] + h[1:], _EPS)

        heading[1:-1] = (
            h[1:] * heading_seg[:-1]
            + h[:-1] * heading_seg[1:]
        ) / span

        kappa[1:-1] = 2.0 * turn[1:-1] / span
        kappa[0] = kappa[1]
        kappa[-1] = kappa[-2]

    c = np.cos(heading)
    z = np.sin(heading)

    tangent = np.column_stack((c, z))
    right = np.column_stack((z, -c))

    return turn, kappa, tangent, right


def _nonadjacent_distance(
    lane: np.ndarray,
    p: np.ndarray,
    s: np.ndarray,
) -> np.ndarray:
    """Distance to road points outside a five-metre adjacency neighbourhood."""
    n = len(p)
    fallback = max(10.0, float(s[-1]) + 2.5)

    if n < 3 or s[-1] < 5.0:
        return np.full(n, fallback, dtype=np.float64)

    # Bounded temporary memory even for very long roads.
    chunk = max(1, min(n, 262144 // n))
    result = np.full(n, np.inf, dtype=np.float64)

    ids = np.arange(n)

    for start in range(0, n, chunk):
        stop = min(n, start + chunk)
        dist = cdist(lane[start:stop], p, metric="sqeuclidean")

        near = np.abs(s[start:stop, None] - s[None, :]) < 5.0

        # Immediate index neighbours are excluded even when sparse
        # sampling places them more than five metres apart.
        rows = np.arange(stop - start)
        cols = ids[start:stop]

        near[rows, np.maximum(cols - 1, 0)] = True
        near[rows, np.minimum(cols + 1, n - 1)] = True

        dist[near] = np.inf

        result[start:stop] = np.sqrt(dist.min(axis=1))

    result[~np.isfinite(result)] = fallback
    return result


def _straight_run(s: np.ndarray, kappa: np.ndarray, threshold: float):
    last = np.maximum.accumulate(
        np.where(np.abs(kappa) > threshold, s, 0.0)
    )
    return s - last


def _tracking_response(
    lane_s: np.ndarray,
    lane_xy: np.ndarray,
    tangent: np.ndarray,
    kappa_lane: np.ndarray,
    v2: np.ndarray,
    lookahead: float,
    grip: float,
    relaxation: float,
) -> np.ndarray:
    """Causal spatial pure-pursuit model with saturated steering and slip.

    The Frenet states are rightward position error e and relative rightward
    heading u. The linearized pursuit equations are integrated with an exact
    zero-order-hold transition on a uniform lane-distance grid.

        de/ds = u
        du/ds = k_lane - k_command + slip
        k_command = k_pursuit + 2*e/L² + 2*u/L

    Three causal feedback refinements approximate steering saturation. The
    slip state has a finite spatial relaxation length.
    """
    total = float(lane_s[-1])

    if total <= _EPS or len(lane_s) < 2:
        return np.zeros_like(lane_s)

    n_grid = min(
        max(2, int(np.ceil(total / 0.75)) + 1),
        max(2048, 8 * len(lane_s)),
    )

    grid = np.linspace(0.0, total, n_grid)
    step = total / (n_grid - 1)

    target_s = lane_s + lookahead
    beyond = np.maximum(target_s - total, 0.0)

    target_x = (
        np.interp(target_s, lane_s, lane_xy[:, 0])
        + beyond * tangent[-1, 0]
    )
    target_y = (
        np.interp(target_s, lane_s, lane_xy[:, 1])
        + beyond * tangent[-1, 1]
    )

    dx = target_x - lane_xy[:, 0]
    dy = target_y - lane_xy[:, 1]

    cross = tangent[:, 0] * dy - tangent[:, 1] * dx
    chord2 = np.maximum(dx * dx + dy * dy, 1.0)

    pursuit = np.clip(2.0 * cross / chord2, -1.0, 1.0)

    k_ref = np.interp(grid, lane_s, kappa_lane)
    k_pp = np.interp(grid, lane_s, pursuit)
    speed2 = np.interp(grid, lane_s, v2)

    k_limit = np.minimum(0.55, grip / np.maximum(speed2, 1.0))

    L = lookahead
    angle = step / L
    decay = np.exp(-angle)
    sin_angle = np.sin(angle)
    cos_angle = np.cos(angle)

    a00 = decay * (cos_angle + sin_angle)
    a01 = decay * L * sin_angle
    a10 = -2.0 * decay * sin_angle / L
    a11 = decay * (cos_angle - sin_angle)

    b0 = (1.0 - a00) * L * L * 0.5
    b1 = -a10 * L * L * 0.5

    denominator = np.array(
        [1.0, -(a00 + a11), decay * decay],
        dtype=np.float64,
    )

    numerator_e = np.array(
        [0.0, b0, a01 * b1 - a11 * b0],
        dtype=np.float64,
    )
    numerator_u = np.array(
        [0.0, b1, a10 * b0 - a00 * b1],
        dtype=np.float64,
    )

    slip_decay = np.exp(-step / relaxation)
    slip_num = np.array([1.0 - slip_decay], dtype=np.float64)
    slip_den = np.array([1.0, -slip_decay], dtype=np.float64)

    e = np.zeros(n_grid, dtype=np.float64)
    u = np.zeros(n_grid, dtype=np.float64)

    for _ in range(3):
        command = k_pp + (2.0 / (L * L)) * e + (2.0 / L) * u
        achieved = np.clip(command, -k_limit, k_limit)

        saturation = command - achieved
        slip = lfilter(slip_num, slip_den, saturation)

        forcing = k_ref - k_pp + slip

        e = lfilter(numerator_e, denominator, forcing)
        u = lfilter(numerator_u, denominator, forcing)

        np.clip(e, -30.0, 30.0, out=e)
        np.clip(u, -1.5, 1.5, out=u)

    return np.interp(lane_s, grid, e)


def _simulate(
    s: np.ndarray,
    lane_s: np.ndarray,
    lane_xy: np.ndarray,
    tangent: np.ndarray,
    kappa_lane: np.ndarray,
    windows: _SpatialWindows,
    *,
    ay_plan: float,
    vmax: float,
    accel: float,
    brake: float,
    grip: float,
    lookahead: float,
    relaxation: float,
) -> dict[str, np.ndarray]:
    """Vectorized squared-speed planning followed by causal tracking."""
    abs_k = np.abs(kappa_lane)
    cap = np.minimum(vmax * vmax, ay_plan / np.maximum(abs_k, 1.0e-7))

    # A small planning lead supplements the braking envelope.
    ahead_cap = np.interp(lane_s + 1.5, lane_s, cap)
    cap = np.minimum(cap, ahead_cap)
    cap[0] = 0.0

    acceleration_term = 2.0 * accel * lane_s
    braking_term = 2.0 * brake * lane_s

    v2 = (
        acceleration_term
        + np.minimum.accumulate(cap - acceleration_term)
    )

    v2 = (
        np.minimum.accumulate((v2 + braking_term)[::-1])[::-1]
        - braking_term
    )

    np.clip(v2, 0.0, vmax * vmax, out=v2)
    v2[0] = 0.0

    speed = np.sqrt(v2)
    entry_speed = np.interp(s - 8.0, s, speed)

    ay = v2 * kappa_lane
    abs_ay = np.abs(ay)

    excess = np.maximum(abs_ay - grip, 0.0)
    accumulated = np.maximum(windows.integral(excess), 0.0)

    error = _tracking_response(
        lane_s,
        lane_xy,
        tangent,
        kappa_lane,
        v2,
        lookahead,
        grip,
        relaxation,
    )

    abs_error = np.abs(error)

    return {
        "v_sim": speed,
        "v_entry8": entry_speed,
        "ay_req": ay,
        "abs_ay_req": abs_ay,
        "excess_ay": excess,
        "excess_integral8": accumulated[0],
        "excess_integral15": accumulated[1],
        "ey_sim": error,
        "abs_ey_sim": abs_error,
        "oob_proxy": np.maximum(abs_error - 1.5, 0.0),
        "cummax_abs_ey": np.maximum.accumulate(abs_error),
        "cummax_abs_ay": np.maximum.accumulate(abs_ay),
    }


def extract_road_features(road_points: np.ndarray) -> dict:
    """Extract per-road-point physics features without polygon operations.

    Returns X with shape (N, F), feature_names, and original arc coordinates.
    Consecutive duplicate coordinates share geometric and dynamic states.

    Existing feature columns retain their original names and order. The v2
    features are appended after the original dynamic-regime columns.

    The box proxy approximates lateral overlap using the projected half-width
    of the evaluator's global axis-aligned square. Exact polygon differences
    remain confined to execution-target extraction.
    """
    original = _as_xy(road_points)

    if len(original) == 0:
        raise ValueError("A road must contain at least one point")

    original_s = _arc_coordinates(original)

    keep = np.concatenate(
        ([True], np.diff(original_s) > 0.0)
    )
    inverse = np.cumsum(keep, dtype=np.intp) - 1

    p = original[keep]
    s = original_s[keep]
    n = len(s)
    total = float(s[-1])

    turn, kappa, tangent, right = _road_geometry(p, s)

    lane_factor = np.clip(1.0 + 2.5 * kappa, 0.15, 3.0)
    kappa_lane = kappa / lane_factor
    abs_k = np.abs(kappa)

    dk = _spatial_derivative(kappa, s)
    d2k = _spatial_derivative(dk, s)

    ds = np.concatenate(([0.0], np.diff(s)))

    features: dict[str, np.ndarray] = {
        "s": s,
        "progress": s / max(total, _EPS),
        "remaining": total - s,
        "ds": ds,
        "heading_change": turn,
        "kappa": kappa,
        "abs_kappa": abs_k,
        "kappa_lane": kappa_lane,
        "dk_ds": dk,
        "d2k_ds2": d2k,
    }

    windows = _SpatialWindows(s, _ROAD_WINDOWS)

    integral = windows.integral(kappa)
    means = windows.mean(kappa, integral)
    maxima = windows.extrema(kappa)
    minima = windows.extrema(kappa, minimum=True)
    max_abs = np.maximum(maxima, -minima)

    for j, name in enumerate(_WINDOW_NAMES):
        features[f"{name}_mean_kappa"] = means[j]
        features[f"{name}_max_kappa"] = maxima[j]
        features[f"{name}_min_kappa"] = minima[j]
        features[f"{name}_max_abs_kappa"] = max_abs[j]
        features[f"{name}_delta_heading"] = integral[j]

    features["straight_run025"] = _straight_run(s, kappa, 0.025)
    features["straight_run040"] = _straight_run(s, kappa, 0.04)

    features["reversal_left_right"] = np.maximum(
        maxima[2] - minima[5], 0.0
    )
    features["reversal_right_left"] = np.maximum(
        maxima[5] - minima[2], 0.0
    )

    features["curvature_energy16"] = np.maximum(
        windows.integral(kappa * kappa)[8],
        0.0,
    )

    lane_xy = p + 2.5 * right

    features["lane_nonadjacent_distance"] = _nonadjacent_distance(
        lane_xy, p, s
    )
    features["right_pinch"] = (kappa < -0.2).astype(np.float64)

    lo = np.maximum(s - 8.0, 0.0)
    hi = np.minimum(s + 8.0, total)

    dx = np.interp(hi, s, p[:, 0]) - np.interp(lo, s, p[:, 0])
    dy = np.interp(hi, s, p[:, 1]) - np.interp(lo, s, p[:, 1])

    features["chord_arc_ratio16"] = np.clip(
        np.divide(
            np.hypot(dx, dy),
            hi - lo,
            out=np.ones(n, dtype=np.float64),
            where=(hi - lo) > _EPS,
        ),
        0.0,
        1.0,
    )

    lane_ds = (
        np.diff(s) * 0.5 * (lane_factor[:-1] + lane_factor[1:])
    )
    lane_s = np.concatenate(([0.0], np.cumsum(lane_ds)))

    dyn_windows = _SpatialWindows(s, _DYNAMICS_WINDOWS)

    regimes = (
        (
            "nominal",
            dict(
                ay_plan=8.5,
                vmax=33.3,
                accel=3.6,
                brake=6.0,
                grip=8.0,
                lookahead=9.0,
                relaxation=2.5,
            ),
        ),
        (
            "aggressive",
            dict(
                ay_plan=11.5,
                vmax=33.3,
                accel=4.7,
                brake=7.5,
                grip=9.5,
                lookahead=11.0,
                relaxation=3.5,
            ),
        ),
    )

    for name, params in regimes:
        simulation = _simulate(
            s,
            lane_s,
            lane_xy,
            tangent,
            kappa_lane,
            dyn_windows,
            **params,
        )

        for key, value in simulation.items():
            features[f"{name}_{key}"] = value

    # ------------------------------------------------------------------
    # LaneCut27 v2: evaluator-aligned vehicle-box orientation.
    # ------------------------------------------------------------------
    # The evaluator uses a global axis-aligned 2 m x 2 m square.
    # Its support along the local road normal is |cos(theta)|+|sin(theta)|.
    # The projected half-width therefore varies between 1 and sqrt(2).
    tx = tangent[:, 0]
    ty = tangent[:, 1]

    box_half_width = np.abs(tx) + np.abs(ty)
    sin2_abs = np.abs(2.0 * tx * ty)
    effective_clearance_margin = 2.5 - box_half_width

    features["box_half_width"] = box_half_width
    features["sin2_abs"] = sin2_abs
    features["effective_clearance_margin"] = effective_clearance_margin

    box_full_width = 2.0 * box_half_width

    for name, _ in regimes:
        abs_error = features[f"{name}_abs_ey_sim"]

        box_proxy = np.clip(
            (abs_error + box_half_width - 2.5) / box_full_width,
            0.0,
            1.0,
        )

        features[f"sim_oob_box_proxy_{name}"] = box_proxy
        features[f"cummax_sim_oob_box_proxy_{name}"] = (
            np.maximum.accumulate(box_proxy)
        )

    # ------------------------------------------------------------------
    # LaneCut27 v2: signed multi-scale lookahead chord deviations.
    # ------------------------------------------------------------------
    # Interpolate in metres so nonuniform waypoint density does not alter
    # the physical span of a chord.
    chord_deviations = _signed_chord_deviations(p, s)

    for j, span in enumerate(_CHORD_SPANS):
        features[f"chord_signed_deviation{int(span)}"] = (
            chord_deviations[j]
        )

    # ------------------------------------------------------------------
    # LaneCut27 v2: aggressive lateral-acceleration exposure.
    # ------------------------------------------------------------------
    # Integrate excess demand above both physical thresholds independently
    # of the aggressive regime's steering saturation parameter.
    aggressive_abs_ay = features["aggressive_abs_ay_req"]

    excess_signals = np.maximum(
        aggressive_abs_ay[None, :]
        - np.asarray(_EXCESS_THRESHOLDS, dtype=np.float64)[:, None],
        0.0,
    )

    excess_integrals = _backward_integrals(
        excess_signals,
        s,
        windows.edges,
        windows.widths,
        _EXCESS_HORIZONS,
    )

    for j, threshold_name in enumerate(_EXCESS_THRESHOLD_NAMES):
        for h, horizon in enumerate(_EXCESS_HORIZONS):
            features[
                f"aggressive_excess_ay_{threshold_name}_integral{int(horizon)}"
            ] = excess_integrals[j, h]

    # ------------------------------------------------------------------
    # LaneCut27 v2: asymmetric right-turn and left-turn exposure.
    # ------------------------------------------------------------------
    # Negative curvature tightens the right-offset lane. Separate integral
    # channels retain directional exposure through alternating turns.
    turn_signals = np.stack(
        (
            np.maximum(-kappa_lane, 0.0),
            np.maximum(kappa_lane, 0.0),
        ),
        axis=0,
    )

    turn_integrals = _backward_integrals(
        turn_signals,
        s,
        windows.edges,
        windows.widths,
        _TURN_HORIZONS,
    )

    for h, horizon in enumerate(_TURN_HORIZONS):
        features[f"right_turn_exposure{int(horizon)}"] = (
            turn_integrals[0, h]
        )
        features[f"left_turn_exposure{int(horizon)}"] = (
            turn_integrals[1, h]
        )

    # The raw offset-curve scale factor preserves the severity of tight
    # right turns, including values below the simulation's stability floor.
    # The affine transformation is monotone, so the existing back10
    # curvature minimum gives the same spatial minimum without another RMQ.
    features["back10_min_lane_factor"] = 1.0 + 2.5 * minima[2]

    # ------------------------------------------------------------------
    # LaneCut27 v2: pre-corner entry-speed and curvature interactions.
    # ------------------------------------------------------------------
    # Interpolate speed before squaring. This evaluates lateral demand
    # at the current curvature if the vehicle retained its entry speed
    # from ten metres upstream.
    entry_s10 = s - 10.0
    abs_kappa_lane = np.abs(kappa_lane)

    for name, _ in regimes:
        entry_speed10 = np.interp(
            entry_s10,
            s,
            features[f"{name}_v_sim"],
        )

        entry_speed2 = entry_speed10 * entry_speed10

        features[f"{name}_v_entry10"] = entry_speed10
        features[f"{name}_entry10_abs_ay"] = (
            entry_speed2 * abs_kappa_lane
        )
        features[f"{name}_entry10_signed_ay"] = (
            entry_speed2 * kappa_lane
        )

    names = list(features)
    matrix = np.column_stack(tuple(features.values()))

    if len(original) != n:
        matrix = matrix[inverse]
        matrix[:, 3] = np.concatenate(([0.0], np.diff(original_s)))

    np.nan_to_num(
        matrix,
        copy=False,
        nan=0.0,
        posinf=1.0e10,
        neginf=-1.0e10,
    )
    np.clip(matrix, -1.0e10, 1.0e10, out=matrix)

    return {
        "X": np.ascontiguousarray(matrix, dtype=np.float32),
        "feature_names": names,
        "s": original_s,
    }


def _trajectory_ratios(
    road: np.ndarray,
    trajectory: np.ndarray,
    stop_threshold: float | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact evaluator ratios, optionally stopping at first OOB."""
    m = len(trajectory)

    if m == 0:
        return trajectory, np.empty(0, dtype=np.float64)

    if len(road) < 2:
        ratios = np.ones(m, dtype=np.float64)
        if stop_threshold is not None and stop_threshold < 1.0:
            return trajectory[:1], ratios[:1]
        return trajectory, ratios

    center_line = shapely.LineString(road)
    right_lane = center_line.buffer(distance=-5.0, single_sided=True)
    shapely.prepare(right_lane)

    ratios = np.zeros(m, dtype=np.float64)

    # Most boxes are entirely covered by the prepared lane. Only the
    # uncovered boxes require an overlay operation.
    block_size = 256 if stop_threshold is not None else 1024

    for start in range(0, m, block_size):
        stop = min(start + block_size, m)
        block = trajectory[start:stop]

        x = block[:, 0]
        y = block[:, 1]

        boxes = shapely.box(x - 1.0, y - 1.0, x + 1.0, y + 1.0)

        uncovered = ~shapely.covers(right_lane, boxes)

        if uncovered.any():
            differences = shapely.difference(
                boxes[uncovered],
                right_lane,
            )
            block_ratios = ratios[start:stop]
            block_ratios[uncovered] = shapely.area(differences) / 4.0

        if stop_threshold is not None:
            hit = np.flatnonzero(ratios[start:stop] > stop_threshold)
            if hit.size:
                end = start + int(hit[0]) + 1
                return trajectory[:end], ratios[:end]

    return trajectory, ratios


def _nearest_indices(
    road: np.ndarray,
    trajectory: np.ndarray,
) -> np.ndarray:
    """Euclidean nearest road points with first-index tie breaking."""
    n = len(road)
    m = len(trajectory)

    out = np.empty(m, dtype=np.intp)
    chunk = max(1, min(m, 524288 // max(n, 1)))

    for start in range(0, m, chunk):
        stop = min(m, start + chunk)
        d2 = cdist(
            trajectory[start:stop],
            road,
            metric="sqeuclidean",
        )
        out[start:stop] = np.argmin(d2, axis=1)

    return out


def _targets_from_ratios(
    road: np.ndarray,
    trajectory: np.ndarray,
    ratios: np.ndarray,
    oob_threshold: float,
) -> dict:
    """Map chronological ratios and vehicle offsets to the traversed road."""
    n = len(road)

    visited = np.zeros(n, dtype=bool)
    point_oob_ratio = np.zeros(n, dtype=np.float32)
    point_signed_lat = np.zeros(n, dtype=np.float32)
    point_abs_lat = np.zeros(n, dtype=np.float32)

    result = {
        "observed_oob_id": -1,
        "visited": visited,
        "point_oob_ratio": point_oob_ratio,
        "point_abs_lat": point_abs_lat,
        "point_signed_lat": point_signed_lat,
    }

    if n == 0 or len(trajectory) == 0:
        return result

    hits = np.flatnonzero(ratios > oob_threshold)
    failed = bool(hits.size)

    if failed:
        stop = int(hits[0]) + 1
        trajectory = trajectory[:stop]
        ratios = ratios[:stop]

    nearest = _nearest_indices(road, trajectory)

    if failed:
        observed = int(nearest[-1])
        result["observed_oob_id"] = observed
        upper = observed
    else:
        upper = int(nearest.max())

    # Earlier samples can map past the first-hit index on a folded road.
    # Such samples must not create post-event training targets.
    valid = nearest <= upper
    ids = nearest[valid]
    samples = trajectory[valid]
    sample_ratios = np.clip(ratios[valid], 0.0, 1.0)

    if ids.size == 0:
        return result

    s = _arc_coordinates(road)

    keep = np.concatenate(([True], np.diff(s) > 0.0))
    inverse = np.cumsum(keep, dtype=np.intp) - 1

    _, _, _, unique_right = _road_geometry(road[keep], s[keep])
    right = unique_right[inverse]

    displacement = samples - road[ids]
    signed = np.einsum("ij,ij->i", displacement, right[ids]) - 2.5

    signed = np.nan_to_num(
        signed,
        nan=0.0,
        posinf=1.0e6,
        neginf=-1.0e6,
    )
    np.clip(signed, -1.0e6, 1.0e6, out=signed)

    observed_ratio = np.full(n, -1.0, dtype=np.float64)
    np.maximum.at(observed_ratio, ids, sample_ratios)

    # Keep the sign corresponding to the largest observed absolute drift.
    abs_peak = np.full(n, -1.0, dtype=np.float64)
    np.maximum.at(abs_peak, ids, np.abs(signed))

    peak_sample = np.abs(signed) == abs_peak[ids]
    peak_index = np.full(n, -1, dtype=np.intp)

    np.maximum.at(
        peak_index,
        ids[peak_sample],
        np.flatnonzero(peak_sample),
    )

    known = np.flatnonzero(observed_ratio >= 0.0)
    if known.size == 0:
        return result

    first = int(known[0])
    last = int(known[-1])

    target_ids = np.arange(first, last + 1, dtype=np.intp)
    visited[target_ids] = True

    known_signed = signed[peak_index[known]]

    # Interpolate between observed road points in metres. Exact observations
    # are restored after interpolation, including repeated arc coordinates.
    if known.size == 1:
        interpolated_ratio = np.full(
            len(target_ids),
            observed_ratio[known[0]],
        )
        interpolated_signed = np.full(
            len(target_ids),
            known_signed[0],
        )
    else:
        unique_arc = np.concatenate(
            ([True], np.diff(s[known]) > 0.0)
        )

        anchor_s = s[known[unique_arc]]
        anchor_ratio = observed_ratio[known[unique_arc]]
        anchor_signed = known_signed[unique_arc]

        interpolated_ratio = np.interp(
            s[target_ids],
            anchor_s,
            anchor_ratio,
        )
        interpolated_signed = np.interp(
            s[target_ids],
            anchor_s,
            anchor_signed,
        )

    point_oob_ratio[target_ids] = np.clip(
        interpolated_ratio,
        0.0,
        1.0,
    )
    point_signed_lat[target_ids] = interpolated_signed

    point_oob_ratio[known] = observed_ratio[known]
    point_signed_lat[known] = known_signed
    point_abs_lat[:] = np.abs(point_signed_lat)

    return result


def extract_execution_targets(
    road_points: np.ndarray,
    traj_points: np.ndarray,
    oob_threshold: float = 0.5,
) -> dict:
    """Reproduce the official first-OOB oracle and extract dense supervision.

    The oracle uses the chronological input order, the single-sided negative
    five-metre buffer, axis-aligned two-metre vehicle boxes, strict threshold
    comparison and Euclidean nearest-index tie breaking.

    Unvisited points have zero-valued targets and must be excluded from
    dense regression training using the returned visited mask.
    """
    threshold = float(oob_threshold)

    if not np.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError("oob_threshold must be finite and in [0, 1]")

    road = _as_xy(road_points)
    trajectory = _as_xy(traj_points, trajectory=True)

    if len(road) == 0:
        return _targets_from_ratios(
            road,
            trajectory[:0],
            np.empty(0, dtype=np.float64),
            threshold,
        )

    truncated, ratios = _trajectory_ratios(
        road,
        trajectory,
        threshold,
    )

    return _targets_from_ratios(
        road,
        truncated,
        ratios,
        threshold,
    )
