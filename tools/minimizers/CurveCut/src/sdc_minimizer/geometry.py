"""Road geometry and the official out-of-bounds (OOB) definition.

The OOB rules below reproduce the official evaluator exactly
(``tools/minimizers/tool_evaluator/main.py`` in
https://github.com/christianbirchler-org/sdc-testing-competition, commit 6fdc775):

1. The **centre line** is a ``shapely.LineString`` through the road points.
2. The **lane** is the area to the *right* of the centre line, 5 m wide:
   ``center_line.buffer(distance=-5, single_sided=True)``.
3. The **car** is a 2 m x 2 m axis-aligned box centred on each recorded position.
4. A position is **OOB** when the fraction of the box area outside the lane is
   strictly greater than the threshold (0.5 by default).
5. The **ground-truth index** is the road point nearest (Euclidean) to the
   *first* OOB position, or ``-1`` when no position is OOB.

We use shapely's vectorised functions instead of the evaluator's Python loop.
They call the same GEOS operations per position, so the results are identical;
``make verify-ground-truth`` checks this against the upstream code on SensoDat.

The module is shipped with the tool (not only the evaluation harness) because
strategies need the same labels when they learn from executions in ``Initialize``.
"""

from __future__ import annotations

import numpy as np
import shapely
from numpy.typing import ArrayLike, NDArray

from sdc_minimizer.config import DEFAULT_OOB_THRESHOLD
from sdc_minimizer.domain import Points, to_points

#: Width of the lane to the right of the centre line, in metres.
LANE_WIDTH_M = 5.0
#: Half the side of the square car footprint, in metres (the car is 2 m x 2 m).
CAR_HALF_SIZE_M = 1.0

#: Returned when the test is predicted (or observed) to pass.
NO_OOB = -1


def right_lane_polygon(road_points: ArrayLike) -> shapely.Geometry:
    """Return the lane the car must stay in: the 5 m strip right of the centre line.

    Raises:
        ValueError: If there are fewer than two road points (no line can be drawn).
    """
    points = to_points(road_points)
    if len(points) < 2:
        raise ValueError("a road needs at least two points to define a lane")
    center_line = shapely.LineString(points)
    # A negative distance with single_sided=True buffers to the right-hand side.
    return center_line.buffer(distance=-LANE_WIDTH_M, single_sided=True)


def car_boxes(positions: ArrayLike) -> NDArray[np.object_]:
    """Return one 2 m x 2 m axis-aligned box per car position."""
    p = to_points(positions)
    h = CAR_HALF_SIZE_M
    return shapely.box(p[:, 0] - h, p[:, 1] - h, p[:, 0] + h, p[:, 1] + h)


def oob_fractions(lane: shapely.Geometry, positions: ArrayLike) -> NDArray[np.float64]:
    """Return, for each position, the fraction of the car's area outside the lane.

    0.0 means fully inside the lane, 1.0 fully outside.
    """
    boxes = car_boxes(positions)
    if len(boxes) == 0:
        return np.zeros(0)
    # Divide by each box's own area (as the evaluator does) rather than by 4.0:
    # far from the origin, (x + 1) - (x - 1) is not exactly 2 in floating point.
    return shapely.area(shapely.difference(boxes, lane)) / shapely.area(boxes)


def first_oob_position(
    road_points: ArrayLike,
    trajectory: ArrayLike,
    oob_threshold: float = DEFAULT_OOB_THRESHOLD,
) -> int | None:
    """Return the index *in the trajectory* of the first OOB position, or ``None``."""
    traj = to_points(trajectory)
    if len(traj) == 0 or len(to_points(road_points)) < 2:
        # The official evaluator would crash on a road with < 2 points; we treat it
        # as "no OOB observed" so a single bad record cannot stop an evaluation.
        return None
    fractions = oob_fractions(right_lane_polygon(road_points), traj)
    oob = np.flatnonzero(fractions > oob_threshold)
    return int(oob[0]) if len(oob) else None


def nearest_road_point_index(road_points: ArrayLike, position: ArrayLike) -> int:
    """Return the index of the road point closest (Euclidean) to ``position``.

    On ties the lowest index wins, matching the evaluator's strict ``<`` loop.
    """
    points = to_points(road_points)
    if len(points) == 0:
        raise ValueError("cannot find the nearest point of an empty road")
    distances = np.linalg.norm(points - np.asarray(position, dtype=np.float64), axis=1)
    return int(np.argmin(distances))  # argmin returns the first minimum


def first_oob_road_index(
    road_points: ArrayLike,
    trajectory: ArrayLike,
    oob_threshold: float = DEFAULT_OOB_THRESHOLD,
) -> int:
    """Return the official ground truth: nearest road point to the first OOB, or ``-1``.

    This is the value our ``Minimize`` answer is compared against.
    """
    position_index = first_oob_position(road_points, trajectory, oob_threshold)
    if position_index is None:
        return NO_OOB
    traj = to_points(trajectory)
    return nearest_road_point_index(road_points, traj[position_index])


def menger_curvature(points: ArrayLike, window: int = 1) -> NDArray[np.float64]:
    """Return the signed curvature (1/metres) at every road point.

    Curvature at point ``i`` is that of the circle through points ``i - window``,
    ``i`` and ``i + window`` (Menger curvature): ``4 * area / (a * b * c)``.
    Using a wider ``window`` smooths noise from closely spaced points. The sign
    is positive for left (counter-clockwise) turns and negative for right turns.
    The first and last ``window`` points have no neighbours and get 0.

    The radius of the turn is ``1 / abs(curvature)``.
    """
    p = to_points(points)
    n = len(p)
    curvature = np.zeros(n)
    if window < 1 or n < 2 * window + 1:
        return curvature
    a, b, c = p[: n - 2 * window], p[window : n - window], p[2 * window :]
    ab = np.linalg.norm(b - a, axis=1)
    bc = np.linalg.norm(c - b, axis=1)
    ca = np.linalg.norm(a - c, axis=1)
    # z-component of (b - a) x (c - a) equals twice the signed triangle area.
    cross = (b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0]
    denominator = ab * bc * ca
    with np.errstate(divide="ignore", invalid="ignore"):
        k = np.where(denominator > 0, 2.0 * cross / denominator, 0.0)
    curvature[window : n - window] = k
    return curvature


def cumulative_length(points: ArrayLike) -> NDArray[np.float64]:
    """Return the distance along the road from point 0 to every point, in metres."""
    p: Points = to_points(points)
    if len(p) == 0:
        return np.zeros(0)
    steps = np.linalg.norm(np.diff(p, axis=0), axis=1)
    return np.concatenate(([0.0], np.cumsum(steps)))
