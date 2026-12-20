"""Plain data types used everywhere outside the gRPC layer.

Strategies, geometry and the evaluation harness only see these classes, never
protobuf messages. That keeps the logic testable without gRPC and means a change
to the ``.proto`` file only touches ``converters.py``.

Points are stored as read-only ``numpy`` arrays of shape ``(n, 2)`` holding
``(x, y)`` in metres, because almost every strategy wants vector maths on them.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from numpy.typing import ArrayLike, NDArray

Points = NDArray[np.float64]
"""An ``(n, 2)`` float64 array of ``(x, y)`` coordinates in metres."""


def to_points(values: ArrayLike | Iterable[tuple[float, float]]) -> Points:
    """Convert anything point-like into a read-only ``(n, 2)`` float64 array.

    Raises:
        ValueError: If the input cannot be shaped as ``(n, 2)``.
    """
    array = np.array(values, dtype=np.float64)
    if array.size == 0:
        array = array.reshape(0, 2)
    if array.ndim != 2 or array.shape[1] != 2:
        raise ValueError(f"expected an (n, 2) array of points, got shape {array.shape}")
    # Read-only so a strategy cannot silently modify shared data.
    array.flags.writeable = False
    return array


# eq=False: numpy arrays do not support a plain boolean ``==``, so value
# equality would raise. Identity comparison is what we want anyway.
@dataclass(frozen=True, eq=False)
class Road:
    """A test case: the road the car will drive on.

    Attributes:
        test_id: Identifier of the test case; echoed back in the reply.
        points: Road points in driving order; the car starts at index 0. The
            index we predict is a position in this array.
    """

    test_id: str
    points: Points

    def __post_init__(self) -> None:
        object.__setattr__(self, "points", to_points(self.points))

    def __len__(self) -> int:
        return len(self.points)


@dataclass(frozen=True, eq=False)
class Trajectory:
    """Positions of the car's centre recorded during a simulation, in time order."""

    points: Points

    def __post_init__(self) -> None:
        object.__setattr__(self, "points", to_points(self.points))

    def __len__(self) -> int:
        return len(self.points)


@dataclass(frozen=True, eq=False)
class TestExecution:
    """An already executed test: training data received in ``Initialize``.

    Attributes:
        road: The test case that was executed.
        trajectory: Where the car actually drove.
        has_failed: The simulator's verdict (``test_outcome != "PASS"``). Note that
            the evaluator scores against a *geometric* ground truth computed from
            the trajectory (see ``geometry.first_oob_road_index``), which does not
            always agree with this flag.
    """

    # Stops pytest from trying to collect this class as a test case.
    __test__: ClassVar[bool] = False

    road: Road
    trajectory: Trajectory
    has_failed: bool

    @property
    def test_id(self) -> str:
        """Identifier of the executed test case."""
        return self.road.test_id
