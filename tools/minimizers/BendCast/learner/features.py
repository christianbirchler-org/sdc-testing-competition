"""Multi-scale geometry, computed only from the input road."""

from __future__ import annotations

import numpy as np

from .geometry import Route

_WINDOW = np.arange(-90.0, 41.0, 5.0)
_BANDS = (
    (-75, -30),
    (-50, -20),
    (-45, -5),
    (-40, 0),
    (-30, -5),
    (-25, 0),
    (-20, 0),
    (-20, 10),
    (-15, 5),
    (-10, 10),
    (-5, 15),
)


def make_features(route: Route) -> tuple[np.ndarray, np.ndarray]:
    """Return lane stations and a row of route features at each station."""
    length = route.station[-1]
    count = min(512, max(5, int(np.ceil(length / 3.0)) + 1))
    grid = np.linspace(0.0, length, count)
    angles = np.interp(grid[:, None] + _WINDOW, route.station, route.heading)

    # Unit of angular load is a sustained turn of radius 25 over the band.
    def bend(lo: int, hi: int) -> np.ndarray:
        left = (lo + 90) // 5
        right = (hi + 90) // 5
        return (angles[:, right] - angles[:, left]) * (25.0 / (hi - lo))

    context = np.column_stack(
        (
            np.minimum(grid / 60.0, 1.0),
            np.minimum((length - grid) / 14.0, 1.0),
            np.minimum(grid / 6.0, 1.0),
            np.minimum(grid / 100.0, 1.0),
            np.minimum((length - grid) / 28.0, 1.0),
        )
    )
    local = np.column_stack(
        (
            bend(-90, -65),
            bend(-65, -55),
            bend(-55, -45),
            np.diff(angles[:, 9:24], axis=1) * 5.0,
            bend(25, 40),
        )
    )
    pressure = np.column_stack(
        (
            *(bend(lo, hi) for lo, hi in _BANDS),
            bend(-40, -20) - bend(-20, 0),
            bend(-30, -10) - bend(-10, 10),
            bend(-25, -5) - bend(-5, 15),
            bend(-15, 5) - bend(5, 25),
        )
    )
    columns = [context, local, np.abs(local), np.abs(pressure), pressure**2]
    # These are alternative kinematic features, not a fit of the simulator's
    # controller. Work in squared speed to apply acceleration and braking
    # envelopes with two cumulative minima in place of a time integration.
    curvature = np.abs(bend(-5, 5)) / 25.0
    for lateral_limit, braking in ((10.0, 6.0), (12.0, 2.5)):
        cap = np.minimum(1100.0, lateral_limit / np.maximum(0.001, curvature))
        start = np.minimum(cap, 8.0 * grid)
        reachable = np.minimum.accumulate(start - 8.0 * grid) + 8.0 * grid
        extra = 2.0 * braking * grid
        speed2 = np.minimum.accumulate((reachable + extra)[::-1])[::-1] - extra
        speed2 = speed2.clip(0.0, 1100.0) / 250.0
        lag = np.interp(grid - 12.0, grid, speed2)
        approach = np.interp(grid - 24.0, grid, speed2)
        columns.extend(
            (
                speed2,
                lag,
                approach,
                lag * bend(-25, 0),
                approach * bend(-25, 0),
                lag * bend(-10, 10),
                approach * bend(-10, 10),
            )
        )
    return grid, np.column_stack(columns).astype(np.float32)


def cold_start(route: Route, grid: np.ndarray) -> tuple[int, float]:
    """Use a fixed bend heuristic when a stream contains too few events."""
    # Short secants preserve sparse corners even when the segment on either
    # side of a vertex is much longer than the 22-unit support window.
    lo = grid - 3.0
    hi = grid + 3.0
    dx, dy = (
        np.interp(hi, route.station, column) - np.interp(lo, route.station, column)
        for column in route.points.T
    )
    theta = np.unwrap(np.arctan2(dy, dx))
    past = np.interp(grid - 22.0, grid, theta)
    earlier = np.interp(grid - 44.0, grid, theta)
    # A sustained turn and a sudden reversal both require a large correction.
    strength = np.abs(theta - past) + 0.45 * np.abs(theta - 2 * past + earlier)
    strength *= np.minimum(1.0, grid / 50.0)
    peak = int(strength.argmax())
    return peak, float(strength[peak])
