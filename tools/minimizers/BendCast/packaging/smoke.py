"""Run against the server in the extracted Linux release filesystem."""

import importlib.metadata
import os
import platform
import struct
import sys
from pathlib import Path

import grpc
import interface_2027_pb2 as pb
import interface_2027_pb2_grpc as wire
import numpy as np
import shapely
from learner import BendCast
from server import training_examples

assert os.getuid() == os.getgid() == 10002
assert os.statvfs("/app").f_flag & os.ST_RDONLY
assert os.statvfs("/opt/vendor").f_flag & os.ST_RDONLY
assert sys.version_info[:2] == (3, 12) and platform.machine() == "x86_64"
assert platform.system() == "Linux" and struct.calcsize("P") == 8
assert all(
    os.environ[key] == "1"
    for key in ("MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")
)
for line in Path("requirements.txt").read_text().splitlines():
    package, version = line.split("==")
    assert importlib.metadata.version(package) == version
assert np.dot([2, 3], [4, 5]) == 23
assert shapely.box(0, 0, 2, 3).area == 6
print(
    "Native Python, wheel versions, non-root UID/GID, read-only filesystem and GEOS passed"
)


def training(i):
    points = [pb.RoadPoint(x=5 * j, y=i, sequenceNumber=j) for j in range(22)]
    positions = [
        pb.TrajectoryPoint(
            sequenceNumber=j - 1,
            x=5 * j,
            y=i - 2.5 if not (i % 2 and j >= 13) else i + 1,
        )
        for j in range(1, 19)
    ]
    test = pb.SDCTestCase(testId=str(i), roadPoints=points)
    path = pb.SDCTrajectory(testId=str(i), trajectoryPoints=positions)
    return pb.SDCTestExecution(testCase=test, trajectory=path, hasFailed=bool(i % 2))


with grpc.insecure_channel("127.0.0.1:50051") as channel:
    grpc.channel_ready_future(channel).result(timeout=15)
    client = wire.CompetitionToolStub(channel)
    assert client.Name(pb.Empty(), timeout=5).name == "BendCast"
    samples = [training(i) for i in range(48)]
    reference = BendCast().fit(training_examples(samples))
    assert reference.report.mode == "learned" and reference.report.departures == 24
    assert client.Initialize(iter(samples), timeout=30).ok
    case = pb.SDCTestCase(
        testId="t0",
        roadPoints=[
            pb.RoadPoint(sequenceNumber=i, x=5 * i, y=max(i - 11, 0) ** 2 / 4)
            for i in range(24)
        ],
    )
    answer = client.Minimize(case, timeout=10)
    assert answer.roadPoint == reference.predict([(p.x, p.y) for p in case.roadPoints])
    assert answer.testId == case.testId and -1 <= answer.roadPoint < len(
        case.roadPoints
    )
    case.testId = "different-name"
    again = client.Minimize(case, timeout=10)
    assert again.testId == case.testId and again.roadPoint == answer.roadPoint
    assert client.Minimize(pb.SDCTestCase(testId="empty"), timeout=5).roadPoint == -1
    try:
        client.Initialize(iter([pb.SDCTestExecution()]), timeout=5)
    except grpc.RpcError as error:
        assert error.code() == grpc.StatusCode.INVALID_ARGUMENT
    else:
        raise AssertionError("Malformed training stream was accepted")
    assert again == client.Minimize(case, timeout=10)
print(
    "Name, streaming Initialize, Minimize, ID invariance, empty road and failed reinitialization passed"
)
