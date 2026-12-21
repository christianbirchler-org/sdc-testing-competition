"""Contract tests using real gRPC channels and a transparent test double."""

import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import grpc

import interface_2027_pb2 as pb
import interface_2027_pb2_grpc as rpc
from server import create_server


def case(name="opaque-id", xs=(0, 4, 9)):
    return pb.SDCTestCase(
        testId=name,
        roadPoints=[
            pb.RoadPoint(sequenceNumber=i, x=x, y=-i) for i, x in enumerate(xs)
        ],
    )


def sample(failed=True):
    return pb.SDCTestExecution(
        testCase=case(),
        trajectory=pb.SDCTrajectory(
            trajectoryPoints=[pb.TrajectoryPoint(sequenceNumber=0, x=4, y=-2)]
        ),
        hasFailed=failed,
    )


class Probe:
    def __init__(self):
        self.answer = -1

    def fit(self, examples):
        for road, trace, failed in examples:
            assert road == [(0.0, 0.0), (4.0, -1.0), (9.0, -2.0)]
            assert trace == [(4.0, -2.0)]
            self.answer = 1 if failed else -1

    def predict(self, road):
        assert road == [(0.0, 0.0), (4.0, -1.0), (9.0, -2.0)]
        return self.answer


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.start(Probe)

    def start(self, factory):
        server, port = create_server("127.0.0.1:0", factory)
        server.start()
        self.addCleanup(lambda: server.stop(0).wait(3))
        channel = grpc.insecure_channel(f"127.0.0.1:{port}")
        self.addCleanup(channel.close)
        self.stub = rpc.CompetitionToolStub(channel)

    def init(self, *examples):
        return self.stub.Initialize(iter(examples), timeout=5).ok

    def predict(self, road):
        answer = self.stub.Minimize(road, timeout=5)
        self.assertEqual(answer.testId, road.testId)
        return answer.roadPoint

    def test_public_methods(self):
        self.assertEqual(self.stub.Name(pb.Empty(), timeout=5).name, "BendCast")
        self.assertEqual(self.predict(case()), -1)
        self.assertTrue(self.init(sample()))
        self.assertEqual(self.predict(case("道路 02")), 1)
        self.assertEqual(self.predict(case("different")), 1)
        self.assertTrue(self.init())
        self.assertEqual(self.predict(case()), -1)

    def test_bad_fit_never_replaces_active_model(self):
        self.assertTrue(self.init(sample()))
        bad = sample()
        bad.trajectory.trajectoryPoints[0].x = float("nan")
        with self.assertRaises(grpc.RpcError) as error:
            self.init(sample(False), bad)
        self.assertEqual(error.exception.code(), grpc.StatusCode.INVALID_ARGUMENT)
        self.assertEqual(self.predict(case()), 1)
        self.assertTrue(self.init(sample(False)))
        self.assertEqual(self.predict(case()), -1)

    def test_unsorted_and_absent_ordinals(self):
        self.assertTrue(self.init(sample()))
        road = case()
        road.roadPoints.reverse()
        self.assertEqual(self.predict(road), 1)
        road = case()
        for point in road.roadPoints:
            point.ClearField("sequenceNumber")
        self.assertEqual(self.predict(road), 1)

    def test_invalid_inputs(self):
        for xs in [(), (1,)]:
            self.assertEqual(self.predict(case(xs=xs)), -1)
        for value in [float("inf"), -float("inf"), float("nan")]:
            with self.assertRaises(grpc.RpcError) as error:
                self.predict(case(xs=(1, value, 3)))
            self.assertEqual(error.exception.code(), grpc.StatusCode.INVALID_ARGUMENT)
        for i in [-1, 0, 1, 999]:
            road = case()
            road.roadPoints[-1].sequenceNumber = i
            with self.assertRaises(grpc.RpcError) as error:
                self.predict(road)
            self.assertEqual(error.exception.code(), grpc.StatusCode.INVALID_ARGUMENT)

    def test_inference_during_fit(self):
        inside = Event()
        release = Event()

        class Hold(Probe):
            def fit(self, examples):
                super().fit(examples)
                inside.set()
                assert release.wait(5)

        self.start(Hold)
        with ThreadPoolExecutor(max_workers=1) as pool:
            active = pool.submit(self.init, sample())
            try:
                self.assertTrue(inside.wait(3))
                self.assertEqual(self.predict(case()), -1)
                with self.assertRaises(grpc.RpcError) as error:
                    self.init()
                self.assertEqual(error.exception.code(), grpc.StatusCode.ABORTED)
            finally:
                release.set()
            self.assertTrue(active.result(timeout=5))
        self.assertEqual(self.predict(case()), 1)

    def test_invalid_model_output(self):
        class Bug(Probe):
            def predict(self, road):
                return len(road)

        self.start(Bug)
        with self.assertRaises(grpc.RpcError) as error:
            self.predict(case())
        self.assertEqual(error.exception.code(), grpc.StatusCode.INTERNAL)


if __name__ == "__main__":
    unittest.main()
