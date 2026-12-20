"""The road start: two ways a test fails before the car has really started.

On SensoDat ``campaign_11_frenetic`` (OOB threshold 0.5), 10 of the 299
failures are labelled at road points 0-2, and all 10 roads come back close to
their own start later on. Two different things happen there:

* **The car starts outside the lane.** The evaluator's lane is a one-sided
  buffer of the centre line (:func:`~sdc_minimizer.geometry.right_lane_polygon`).
  When a later part of the road runs back over the start, that buffer can leave
  out the start of the lane, and the car's very first recorded position is
  already out of bounds. This happens on 5 roads: 4 of the 10, and one whose
  answer is its last point, because the road ends right next to its start.
  It is the evaluator's own geometry, so :func:`start_outside_lane` checks it
  exactly, without any model.
* **The car rolls back off the start.** On the other 6 roads the car rolls 2.6
  to 2.9 m backwards at the start, behind the first road point, where the lane
  ends. On all 6, a later part of the road passes just behind the start. We do
  not know why the car does this, and it does not always happen:
  :func:`passes_behind_start` flags these roads, and ``speed_hazard`` learns
  from ``Initialize`` how often they fail at the start.
"""

from __future__ import annotations

import numpy as np
import shapely
from numpy.typing import ArrayLike, NDArray

from sdc_minimizer.config import DEFAULT_OOB_THRESHOLD
from sdc_minimizer.domain import to_points
from sdc_minimizer.geometry import (
    CAR_HALF_SIZE_M,
    LANE_WIDTH_M,
    cumulative_length,
    nearest_road_point_index,
    oob_fractions,
    right_lane_polygon,
)

#: Where the car starts, relative to the first road point: metres along the
#: road's first direction, and metres to the right of the centre line (2.5 m
#: is the lane centre). In SensoDat the first recorded position is 2.3 to 2.7 m
#: along and 2.3 to 2.7 m to the right in 865 of 866 tests. The start check
#: flags the same 5 roads for any start from 2.3 to 5 m along and 2 to 3 m to
#: the right, so this need not be exact.
START_OFFSET: tuple[float, float] = (2.5, LANE_WIDTH_M / 2)

#: Road points less than this far along the road (metres) are the start itself,
#: not "a later part of the road".
LATER_PART_M = 30.0
#: The lane polygon at the car's start can only differ from a plain 5 m strip
#: where the lane of a later part of the road reaches the car's 2 m box. So
#: when the car starts well inside that strip, :func:`start_outside_lane`
#: builds the polygon (about 1.5 ms) only if a later part of the road comes
#: closer than this to the start (metres, three lane widths: about 5 % of
#: SensoDat's roads).
NEAR_START_M = 3 * LANE_WIDTH_M
#: The point we look at behind the start: this many metres behind the first road point.
BEHIND_START_M = 5.0
#: A later part of the road "passes behind the start" when its centre line comes
#: closer than this (metres, one lane width) to that point.
BEHIND_RADIUS_M = LANE_WIDTH_M


def start_frame(
    road_points: ArrayLike,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]] | None:
    """Return the first road point and the unit vectors forward and to the right there.

    Forward is the direction from the first point to the next distinct one.
    Returns ``None`` when the road has fewer than two distinct points.
    """
    points = to_points(road_points)
    if len(points) < 2:
        return None
    steps = np.linalg.norm(points[1:] - points[0], axis=1)
    distinct = np.flatnonzero(steps > 1e-9)
    if len(distinct) == 0:
        return None
    k = int(distinct[0])
    forward = (points[k + 1] - points[0]) / steps[k]
    right = np.array([forward[1], -forward[0]])
    return points[0], forward, right


def start_position(
    road_points: ArrayLike, offset: tuple[float, float] = START_OFFSET
) -> NDArray[np.float64] | None:
    """Return where the car starts on this road, or ``None`` for a degenerate road."""
    frame = start_frame(road_points)
    if frame is None:
        return None
    origin, forward, right = frame
    return origin + offset[0] * forward + offset[1] * right


def distance_to_later_part(road_points: ArrayLike, position: ArrayLike) -> float:
    """Return the distance (metres) from ``position`` to the later part of the road.

    The later part is the centre line from :data:`LATER_PART_M` metres along
    the road on. Returns ``inf`` for a shorter road.
    """
    points = to_points(road_points)
    later = points[cumulative_length(points) >= LATER_PART_M]
    if len(later) == 0:
        return float("inf")
    line = shapely.LineString(later) if len(later) > 1 else shapely.Point(later[0])
    return float(shapely.distance(line, shapely.Point(np.asarray(position, dtype=np.float64))))


def start_outside_lane(
    road_points: ArrayLike,
    offset: tuple[float, float] = START_OFFSET,
    oob_threshold: float = DEFAULT_OOB_THRESHOLD,
) -> int | None:
    """If the car starts out of bounds, return the road point nearest its start.

    This is the official answer for such a road, whatever the car does next:
    its first recorded position is already out of bounds. Returns ``None``
    when the start is inside the lane, the normal case.
    """
    points = to_points(road_points)
    position = start_position(points, offset)
    if position is None:
        return None
    if _well_inside_strip(offset) and distance_to_later_part(points, position) >= NEAR_START_M:
        return None
    if oob_fractions(right_lane_polygon(points), position[None, :])[0] <= oob_threshold:
        return None
    return nearest_road_point_index(points, position)


def _well_inside_strip(offset: tuple[float, float]) -> bool:
    """Whether the car's box at ``offset`` lies inside a plain lane strip, with room to spare.

    The box is axis-aligned and the strip is not, so we keep the box's half
    diagonal from every edge of the strip.
    """
    along, right = offset
    margin = CAR_HALF_SIZE_M * np.sqrt(2.0)
    return along >= margin and margin <= right <= LANE_WIDTH_M - margin


def passes_behind_start(road_points: ArrayLike) -> bool:
    """Whether a later part of the road passes just behind the road's start.

    True when the centre line, from :data:`LATER_PART_M` metres along the road
    on, comes closer than :data:`BEHIND_RADIUS_M` to the point
    :data:`BEHIND_START_M` metres behind the first road point.
    """
    frame = start_frame(road_points)
    if frame is None:
        return False
    origin, forward, _ = frame
    behind = origin - BEHIND_START_M * forward
    return distance_to_later_part(road_points, behind) < BEHIND_RADIUS_M


def behind_start_input(road_points: ArrayLike) -> NDArray[np.float64]:
    """Return one hazard-model input column: 1 at point 0 if the road passes behind its start.

    Every other entry is 0. A car that rolls back off the start is labelled at
    point 0, so only that point gets the input.
    """
    points = to_points(road_points)
    column = np.zeros((len(points), 1))
    if len(points) > 0 and passes_behind_start(points):
        column[0, 0] = 1.0
    return column
