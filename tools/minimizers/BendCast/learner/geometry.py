"""Geometry for the SDC test minimization protocol.

The public evaluator uses an axis-aligned box, a right-side lane and a strict
area inequality. Keeping this operation separate makes the target auditable.
Coordinates are in the simulator's coordinate system.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import shapely


@dataclass(frozen=True, slots=True)
class Route:
    """Polyline with zero-length segments removed and original indices retained."""

    points: np.ndarray
    source: np.ndarray
    station: np.ndarray
    heading: np.ndarray
    tangent: np.ndarray


def points(values) -> np.ndarray:
    a = np.asarray(values, dtype=np.float64)
    if not a.size:
        return np.empty((0, 2))
    if a.ndim != 2 or a.shape[1] != 2 or not np.isfinite(a).all():
        raise ValueError("Expected finite (x, y) pairs")
    return a


def make_route(values) -> Route | None:
    a = points(values)
    if len(a) < 2:
        return None
    original = np.flatnonzero(np.r_[True, np.any(a[1:] != a[:-1], axis=1)])
    if len(original) < 2:
        return None
    road = a[original]
    segments = np.diff(road, axis=0)
    ds = np.hypot(segments[:, 0], segments[:, 1])
    s = np.r_[0.0, np.cumsum(ds)]
    if s[-1] < 1e-7:
        return None

    angles = np.unwrap(np.arctan2(segments[:, 1], segments[:, 0]))
    heading = np.interp(s, s[:-1] + ds * 0.5, angles)
    tangent = np.column_stack((np.cos(heading), np.sin(heading)))
    # For the parallel curve on the right, ds_lane = ds + 2.5 d(theta).
    # Bound the increment on degenerate or very sharp corners to keep order.
    lane_steps = np.maximum(0.2 * ds, ds + 2.5 * np.diff(heading))
    station = np.r_[0.0, np.cumsum(lane_steps)]
    return Route(road, original, station, heading, tangent)


def first_departure(road: np.ndarray, trajectory: np.ndarray) -> tuple[int, int]:
    """Return the nearest road index and sample time of the first observed OOB."""
    lane = shapely.LineString(road).buffer(-5.0, single_sided=True)
    shapely.prepare(lane)
    # Fully covered boxes are guaranteed in-lane. Only the remaining boxes
    # need a polygon overlay. Chunks bound work on long initialization streams.
    for start in range(0, len(trajectory), 256):
        x, y = trajectory[start : start + 256].T
        cars = shapely.box(x - 1.0, y - 1.0, x + 1.0, y + 1.0)
        maybe = np.flatnonzero(~shapely.covers(lane, cars))
        if not len(maybe):
            continue
        candidates = cars[maybe]
        outside = shapely.area(shapely.difference(candidates, lane))
        hits = np.flatnonzero(outside > 0.5 * shapely.area(candidates))
        if len(hits):
            tick = int(start + maybe[hits[0]])
            index = int(np.linalg.norm(road - trajectory[tick], axis=1).argmin())
            return index, tick
    return -1, -1


def motion_targets(route: Route, observed: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Auxiliary supervision from training traces, unavailable at query time.

    Match positions to local road tangents, project onto the longitudinal
    coordinate and interpolate signed displacement from the middle of the lane.
    Advance is measured per observation. The protocol has no clock for speed.
    """
    road = route.points
    nearest = []
    # Avoid constructing the whole trajectory x vertices array for dense cases.
    chunk = max(1, min(256, 100_000 // len(road)))
    for start in range(0, len(observed), chunk):
        data = observed[start : start + chunk]
        d2 = (data[:, None, 0] - road[None, :, 0]) ** 2
        d2 += (data[:, None, 1] - road[None, :, 1]) ** 2
        nearest.append(d2.argmin(axis=1))
    vertex = np.concatenate(nearest)
    rel = observed - road[vertex]
    unit = route.tangent[vertex]
    progress = route.station[vertex] + (rel * unit).sum(axis=1)
    progress = np.maximum.accumulate(progress)
    drift = 2.5 + rel[:, 1] * unit[:, 0] - rel[:, 0] * unit[:, 1]
    speed = np.r_[0.0, np.diff(progress)]
    smooth = np.convolve(speed, [0.15, 0.2, 0.3, 0.2, 0.15], mode="full")[
        2 : len(speed) + 2
    ]
    offset = np.interp(grid, progress, drift).clip(-3.0, 3.0)
    advance = np.interp(grid, progress, smooth).clip(0.0, 10.0)
    observed_here = (grid >= progress[0] - 2.0) & (grid <= progress[-1] + 1.0)
    return np.column_stack(
        (
            observed_here,
            offset * 0.5,
            (advance - 2.0) * 0.6,
            np.abs(offset) * 0.5,
            np.gradient(offset) * 0.75,
        )
    )
