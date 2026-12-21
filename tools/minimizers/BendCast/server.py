"""BendCast for simulated SDC regression tests. No vehicle control interface."""

from __future__ import annotations

import argparse
import logging
import math
import os
import signal
from concurrent.futures import ThreadPoolExecutor
from operator import index
from threading import Event, Lock

# Avoid creating a worker pool per tiny matrix on tournament hardware.
for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(name, "1")

import grpc

import interface_2027_pb2 as pb
import interface_2027_pb2_grpc as rpc


def coordinates(points):
    """The protocol supplies sequence numbers. Most clients already send them in order."""
    if any(p.sequenceNumber != i for i, p in enumerate(points)):
        points = sorted(points, key=lambda p: p.sequenceNumber)
        # A client omitting every proto3 zero-default field still has a
        # well-defined wire order. In a partially numbered road, duplicates
        # and gaps make a returned index ambiguous.
        if (
            points
            and points[-1].sequenceNumber != 0
            and any(p.sequenceNumber != i for i, p in enumerate(points))
        ):
            raise ValueError("Sequence numbers must start at zero and increase by one")
        if points and points[0].sequenceNumber < 0:
            raise ValueError("Negative sequence number")
    values = [(p.x, p.y) for p in points]
    if any(not math.isfinite(x) or not math.isfinite(y) for x, y in values):
        raise ValueError("Coordinates must be finite")
    return values


def training_examples(stream):
    for item in stream:
        road = coordinates(item.testCase.roadPoints)
        if len(road) < 2:
            raise ValueError("Training roads need two points")
        yield road, coordinates(item.trajectory.trajectoryPoints), item.hasFailed


class Minimizer(rpc.CompetitionToolServicer):
    """A reader uses a single complete model for the duration of one request."""

    def __init__(self, factory):
        self._factory = factory
        self._active = factory()
        self._fitting = Lock()
        self._swap = Lock()

    def Name(self, request, context):
        return pb.NameReply(name="BendCast")

    def Initialize(self, request_iterator, context):
        # A failed or cancelled stream must leave the last completed fit usable.
        if not self._fitting.acquire(blocking=False):
            context.abort(
                grpc.StatusCode.ABORTED, "An initialization is already running"
            )
        try:
            candidate = self._factory()
            try:
                candidate.fit(training_examples(request_iterator))
            except ValueError as error:
                context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(error))
            if not context.is_active():
                context.abort(grpc.StatusCode.CANCELLED, "Initialization cancelled")
            with self._swap:
                self._active = candidate
            return pb.InitializationReply(ok=True)
        finally:
            self._fitting.release()

    def Minimize(self, request, context):
        try:
            road = coordinates(request.roadPoints)
        except ValueError as error:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(error))
        if len(road) < 2:
            return pb.MinimizationReply(testId=request.testId, roadPoint=-1)
        with self._swap:
            model = self._active
        # Identifiers are echoed only after inference. The learner never
        # receives test IDs or the current simulated trajectory.
        point = index(model.predict(road))
        if not -1 <= point < len(road):
            context.abort(
                grpc.StatusCode.INTERNAL, "Model returned an invalid road index"
            )
        return pb.MinimizationReply(testId=request.testId, roadPoint=point)


def create_server(address, factory=None):
    if factory is None:
        from learner import BendCast

        factory = BendCast
    server = grpc.server(
        ThreadPoolExecutor(max_workers=4),
        options=(
            ("grpc.max_receive_message_length", 64 << 20),
            ("grpc.so_reuseport", 0),
        ),
    )
    rpc.add_CompetitionToolServicer_to_server(Minimizer(factory), server)
    actual = server.add_insecure_port(address)
    if not actual:
        raise OSError("Cannot bind gRPC server")
    return server, actual


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=50051)
    args = parser.parse_args()
    if not 0 <= args.port <= 65535:
        parser.error("--port must be in 0..65535")
    stopping = Event()
    signal.signal(signal.SIGTERM, lambda *_: stopping.set())
    signal.signal(signal.SIGINT, lambda *_: stopping.set())
    server, port = create_server(f"{args.host}:{args.port}")
    server.start()
    try:
        print(f"BendCast listening on {args.host}:{port}", flush=True)
        stopping.wait()
    finally:
        server.stop(3).wait(5)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
