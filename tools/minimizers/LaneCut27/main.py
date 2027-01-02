#!/usr/bin/env python3
"""LaneCut27 gRPC server for the IEEE ICST 2027 SDC Testing Competition."""

from __future__ import annotations

import argparse
from concurrent import futures
import logging
import os
from pathlib import Path
import signal
import sys

import grpc

import interface_2027_pb2 as messages
import interface_2027_pb2_grpc as services
from lanecut27.model import LaneCut27Model, LaneCut27Service

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
_LOG = logging.getLogger("LaneCut27")


class LaneCut27Servicer(services.CompetitionToolServicer):
    """Official gRPC servicer wrapping LaneCut27Service."""

    def __init__(self, model: LaneCut27Model, initialize_budget_sec: float = 12.0):
        self._svc = LaneCut27Service(
            messages=messages,
            model=model,
            initialize_budget_sec=initialize_budget_sec,
        )

    def Name(self, request, context):
        return self._svc.Name(request, context)

    def Initialize(self, request_iterator, context):
        return self._svc.Initialize(request_iterator, context)

    def Minimize(self, request, context):
        return self._svc.Minimize(request, context)


def serve(port: int, model_path: Path, init_budget_sec: float) -> None:
    if model_path.exists():
        _LOG.info("Loading pretrained LaneCut27 model from %s", model_path)
        model = LaneCut27Model.load(model_path)
        _LOG.info(
            "Loaded pretrained model (tau=%.4f, alpha=%.2f, oob=%.2f)",
            model.tau,
            model.alpha,
            model.oob_threshold,
        )
    else:
        _LOG.warning(
            "Pretrained artifact %s not found; starting in cold-online/physics mode",
            model_path,
        )
        model = LaneCut27Model(fast_mode=True)

    servicer = LaneCut27Servicer(model=model, initialize_budget_sec=init_budget_sec)
    server = grpc.server(
        futures.ThreadPoolExecutor(max_workers=1),
        options=[
            ("grpc.max_send_message_length", 64 * 1024 * 1024),
            ("grpc.max_receive_message_length", 64 * 1024 * 1024),
        ],
    )
    services.add_CompetitionToolServicer_to_server(servicer, server)
    bind_addr = f"[::]:{port}"
    server.add_insecure_port(bind_addr)
    server.start()
    _LOG.info("LaneCut27 gRPC server listening on %s", bind_addr)

    def _handle_signal(signum, _frame):
        _LOG.info("Received signal %s; shutting down cleanly...", signum)
        server.stop(grace=2.0)

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, _handle_signal)
        except (ValueError, OSError):
            pass

    server.wait_for_termination()


def main() -> None:
    default_model = Path(__file__).resolve().parent / "lanecut27_pretrained_v2.pkl.gz"
    parser = argparse.ArgumentParser(description="LaneCut27 ICST 2027 SDC Minimizer Server")
    parser.add_argument("--port", type=int, default=int(os.environ.get("LANECUT27_PORT", "50051")))
    parser.add_argument("--model", type=Path, default=default_model)
    parser.add_argument("--init-budget", type=float, default=20.0)
    args = parser.parse_args()
    serve(port=args.port, model_path=args.model, init_budget_sec=args.init_budget)


if __name__ == "__main__":
    main()
