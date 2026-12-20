"""gRPC adapter between the competition evaluator and our strategies.

This layer is deliberately thin. Each RPC converts protobuf to domain objects,
calls the strategy, converts the answer back, and logs. All prediction logic
lives in ``strategies/``.

Robustness rules:

* ``Initialize`` never crashes the server. On any error it logs the traceback,
  keeps the previous strategy, and answers ``ok=False``.
* ``Minimize`` always answers a valid index in ``[-1, len(roadPoints) - 1]``,
  echoes the ``testId``, and answers ``-1`` if anything goes wrong.
* ``Minimize`` works before (or without) ``Initialize``: strategies start in
  their untrained default state.
"""

from __future__ import annotations

import logging
import signal
import threading
import time
from collections.abc import Callable, Iterator
from concurrent import futures

import grpc

from sdc_minimizer.config import TOOL_NAME, Settings
from sdc_minimizer.converters import execution_from_proto, minimization_reply, road_from_proto
from sdc_minimizer.generated import interface_2027_pb2 as pb
from sdc_minimizer.generated import interface_2027_pb2_grpc as pb_grpc
from sdc_minimizer.geometry import NO_OOB
from sdc_minimizer.strategies import Strategy, create_strategy
from sdc_minimizer.strategies.base import sanitize_prediction

logger = logging.getLogger(__name__)

#: Largest message we accept. gRPC's default of 4 MB could be too small for one
#: test execution with a very long trajectory.
MAX_MESSAGE_BYTES = 64 * 1024 * 1024
#: Log a timing summary every this many Minimize calls (each call logs at DEBUG).
SUMMARY_EVERY = 100


class CompetitionToolServicer(pb_grpc.CompetitionToolServicer):
    """Implements the three RPCs of ``interface_2027.proto``.

    Args:
        strategy_factory: Creates a fresh, untrained strategy. ``Initialize``
            fits a new instance and only swaps it in once ``fit`` succeeded, so a
            failed initialization cannot leave a half-trained strategy behind.
        tool_name: Value returned by the ``Name`` RPC.
    """

    def __init__(self, strategy_factory: Callable[[], Strategy], tool_name: str = TOOL_NAME):
        self._strategy_factory = strategy_factory
        self._strategy = strategy_factory()
        self._tool_name = tool_name
        # Serialises predict() with the strategy swap in Initialize, so strategies
        # need not be thread-safe themselves.
        self._lock = threading.Lock()
        self._minimize_calls = 0
        self._minimize_seconds = 0.0

    @property
    def strategy(self) -> Strategy:
        """The strategy currently answering ``Minimize`` requests."""
        return self._strategy

    def Name(self, request: pb.Empty, context: grpc.ServicerContext) -> pb.NameReply:
        """Return the tool name."""
        logger.info("Name -> %r", self._tool_name)
        return pb.NameReply(name=self._tool_name)

    def Initialize(
        self, request_iterator: Iterator[pb.SDCTestExecution], context: grpc.ServicerContext
    ) -> pb.InitializationReply:
        """Receive all executed tests, train a fresh strategy on them, and swap it in."""
        start = time.perf_counter()
        try:
            executions = [execution_from_proto(message) for message in request_iterator]
            received = time.perf_counter()
            strategy = self._strategy_factory()
            strategy.fit(executions)
        except Exception:
            logger.exception(
                "Initialize failed after %.2f s; keeping the previous strategy",
                time.perf_counter() - start,
            )
            return pb.InitializationReply(ok=False)

        with self._lock:
            self._strategy = strategy
        done = time.perf_counter()
        logger.info(
            "Initialize: received %d executions (%d failed) in %.2f s, fitted %r in %.2f s",
            len(executions),
            sum(e.has_failed for e in executions),
            received - start,
            strategy.name,
            done - received,
        )
        return pb.InitializationReply(ok=True)

    def Minimize(
        self, request: pb.SDCTestCase, context: grpc.ServicerContext
    ) -> pb.MinimizationReply:
        """Predict the OOB road-point index for one test case (``-1`` = passes)."""
        start = time.perf_counter()
        try:
            road = road_from_proto(request)
            with self._lock:
                raw = self._strategy.predict(road)
            index = sanitize_prediction(raw, len(road), request.testId)
        except Exception:
            logger.exception("Minimize failed for test %s; answering -1", request.testId)
            index = NO_OOB
        self._record_minimize(request.testId, index, time.perf_counter() - start)
        return minimization_reply(request.testId, index)

    def _record_minimize(self, test_id: str, index: int, seconds: float) -> None:
        self._minimize_calls += 1
        self._minimize_seconds += seconds
        logger.debug("Minimize: test %s -> %d (%.2f ms)", test_id, index, seconds * 1e3)
        if self._minimize_calls % SUMMARY_EVERY == 0:
            self.log_summary()

    def log_summary(self) -> None:
        """Log how many Minimize calls were served and their mean duration."""
        if self._minimize_calls:
            logger.info(
                "Minimize: %d calls served, mean %.2f ms per call",
                self._minimize_calls,
                self._minimize_seconds / self._minimize_calls * 1e3,
            )


def create_servicer(settings: Settings) -> CompetitionToolServicer:
    """Create a servicer whose strategy is chosen by ``settings.strategy``."""
    return CompetitionToolServicer(lambda: create_strategy(settings.strategy, settings))


def build_server(servicer: CompetitionToolServicer, settings: Settings) -> tuple[grpc.Server, int]:
    """Create a (not yet started) gRPC server; return it and the port it bound.

    Use ``settings.port = 0`` to let the OS pick a free port (handy in tests).
    """
    server = grpc.server(
        futures.ThreadPoolExecutor(max_workers=settings.max_workers),
        options=[
            ("grpc.max_receive_message_length", MAX_MESSAGE_BYTES),
            ("grpc.max_send_message_length", MAX_MESSAGE_BYTES),
        ],
    )
    pb_grpc.add_CompetitionToolServicer_to_server(servicer, server)
    address = f"{settings.host}:{settings.port}"
    port = server.add_insecure_port(address)
    if port == 0:
        raise RuntimeError(f"could not bind the gRPC server to {address}")
    return server, port


def serve(settings: Settings) -> None:
    """Run the server until SIGINT (Ctrl+C) or SIGTERM (``docker stop``)."""
    # Fail fast on a bad strategy name, before binding the port.
    create_strategy(settings.strategy, settings)
    servicer = create_servicer(settings)
    server, port = build_server(servicer, settings)
    server.start()
    logger.info(
        "%s listening on %s:%d (strategy=%s, oob_threshold=%.2f)",
        TOOL_NAME,
        settings.host,
        port,
        settings.strategy,
        settings.oob_threshold,
    )

    stop = threading.Event()

    def request_stop(signum: int, _frame: object) -> None:
        logger.info("Received %s, shutting down", signal.Signals(signum).name)
        stop.set()

    # As PID 1 in a container, Python ignores SIGTERM unless a handler is set,
    # and `docker stop` would then wait 10 s and kill us.
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    # Wake up regularly: on Windows a plain wait() is not interrupted by Ctrl+C.
    while not stop.wait(timeout=0.5):
        pass
    server.stop(grace=2).wait()
    servicer.log_summary()
    logger.info("Server stopped")
