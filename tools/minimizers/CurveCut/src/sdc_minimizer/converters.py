"""Conversions between protobuf messages and our plain domain objects.

This is the only module (together with ``server.py``) that knows about the
generated protobuf classes. If the organizers change the ``.proto`` file,
the changes should stay inside this file.
"""

from __future__ import annotations

import logging

import numpy as np

from sdc_minimizer.domain import Points, Road, TestExecution, Trajectory, to_points
from sdc_minimizer.generated import interface_2027_pb2 as pb

logger = logging.getLogger(__name__)


def _xy(points: object) -> Points:
    # Proto `float` fields are 32-bit; converting them to float64 here keeps the
    # exact values the evaluator itself sees (it also reads them as Python floats).
    return to_points(np.array([(p.x, p.y) for p in points], dtype=np.float64).reshape(-1, 2))


def road_from_proto(message: pb.SDCTestCase) -> Road:
    """Convert an ``SDCTestCase`` into a :class:`Road`.

    The road keeps the order in which the points arrive. The evaluator computes
    the ground-truth index as a position in that list (``enumerate``), not from
    ``sequenceNumber``, so we must not reorder. We only warn if the sequence
    numbers disagree with the order, which would hint at an evaluator change.
    """
    sequence = [p.sequenceNumber for p in message.roadPoints]
    if sequence != list(range(len(sequence))):
        logger.warning(
            "test %s: road point sequence numbers are not 0..n-1 in order; "
            "using arrival order as the index",
            message.testId,
        )
    return Road(test_id=message.testId, points=_xy(message.roadPoints))


def trajectory_from_proto(message: pb.SDCTrajectory) -> Trajectory:
    """Convert an ``SDCTrajectory`` into a :class:`Trajectory`."""
    return Trajectory(points=_xy(message.trajectoryPoints))


def execution_from_proto(message: pb.SDCTestExecution) -> TestExecution:
    """Convert an ``SDCTestExecution`` (one item of the ``Initialize`` stream)."""
    return TestExecution(
        road=road_from_proto(message.testCase),
        trajectory=trajectory_from_proto(message.trajectory),
        has_failed=message.hasFailed,
    )


def road_to_proto(road: Road) -> pb.SDCTestCase:
    """Convert a :class:`Road` into an ``SDCTestCase`` (used by clients and tests)."""
    return pb.SDCTestCase(
        testId=road.test_id,
        roadPoints=[
            pb.RoadPoint(sequenceNumber=i, x=float(x), y=float(y))
            for i, (x, y) in enumerate(road.points)
        ],
    )


def execution_to_proto(execution: TestExecution) -> pb.SDCTestExecution:
    """Convert a :class:`TestExecution` into an ``SDCTestExecution``.

    The field layout mirrors what the official evaluator sends.
    """
    return pb.SDCTestExecution(
        testCase=road_to_proto(execution.road),
        trajectory=pb.SDCTrajectory(
            testId=execution.test_id,
            trajectoryPoints=[
                pb.TrajectoryPoint(sequenceNumber=i, x=float(x), y=float(y))
                for i, (x, y) in enumerate(execution.trajectory.points)
            ],
        ),
        hasFailed=execution.has_failed,
    )


def minimization_reply(test_id: str, road_point: int) -> pb.MinimizationReply:
    """Build the ``Minimize`` answer."""
    return pb.MinimizationReply(testId=test_id, roadPoint=road_point)
