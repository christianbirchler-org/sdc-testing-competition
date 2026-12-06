"""IM4SDC (Intra-scenario Minimizer for SDC) 官方 ICST 2027 gRPC 服务端入口。"""

from __future__ import annotations

import argparse
import logging
import os
import threading
import time
from concurrent import futures
from pathlib import Path

import grpc
import numpy as np

import interface_2027_pb2 as messages
import interface_2027_pb2_grpc as services
from geometry import is_valid_road
from model import DEFAULT_META, DEFAULT_ONNX, SUPPORTED_OOB_THRESHOLDS, ExecutionRecord, IM4SDCModel

TOOL_NAME = "IM4SDC"

logging.basicConfig(
    level=os.environ.get("IM4SDC_LOG_LEVEL", "INFO"),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(TOOL_NAME)


def _extract_xy(points) -> np.ndarray:
    # The official evaluator indexes the repeated fields in wire order.
    return np.asarray([(point.x, point.y) for point in points], dtype=np.float32).reshape(-1, 2)


class IM4SDCServicer(services.CompetitionToolServicer):
    """实现 ICST 2027 interface_2027.proto 定义的 CompetitionTool 服务。"""

    def __init__(
        self,
        onnx_path: Path | None = None,
        meta_path: Path | None = None,
        oob_threshold: float = 0.50,
    ) -> None:
        self._lock = threading.Lock()
        self._model = IM4SDCModel(onnx_path=onnx_path, meta_path=meta_path, oob_threshold=oob_threshold)
        logger.info(
            "IM4SDC ready (oob=%.2f, channel=%d, alarm=%.4f)",
            self._model.oob_threshold,
            self._model.active_channel,
            self._model.active_threshold,
        )

    def Name(self, request: messages.Empty, context: grpc.ServicerContext) -> messages.NameReply:
        return messages.NameReply(name=TOOL_NAME)

    def Initialize(
        self,
        request_iterator,
        context: grpc.ServicerContext,
    ) -> messages.InitializationReply:
        started = time.perf_counter()
        try:
            records = [
                ExecutionRecord(
                    test_id=item.testCase.testId,
                    road_points=_extract_xy(item.testCase.roadPoints),
                    trajectory_points=_extract_xy(item.trajectory.trajectoryPoints),
                    has_failed=item.hasFailed,
                )
                for item in request_iterator
            ]
            with self._lock:
                if not context.is_active():
                    return messages.InitializationReply(ok=False)
                threshold, report = self._model.calibrate(records)
                if not context.is_active():
                    return messages.InitializationReply(ok=False)
                self._model.active_threshold = threshold
        except Exception:
            logger.exception("Initialize failed; retaining the previous alarm threshold")
            return messages.InitializationReply(ok=False)

        logger.info(
            "Initialize completed: %d records in %.2fs (alarm=%.4f, %s)",
            len(records),
            time.perf_counter() - started,
            threshold,
            report,
        )
        return messages.InitializationReply(ok=True)

    def Minimize(
        self,
        request: messages.SDCTestCase,
        context: grpc.ServicerContext,
    ) -> messages.MinimizationReply:
        road = _extract_xy(request.roadPoints)
        if not is_valid_road(road):
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, "A road must have finite coordinates and a nonzero segment")
        try:
            with self._lock:
                prediction = self._model.predict(road)
        except Exception:
            logger.exception("Minimize failed for testId=%s", request.testId)
            context.abort(grpc.StatusCode.INTERNAL, "IM4SDC inference failed")
        return messages.MinimizationReply(testId=request.testId, roadPoint=prediction.road_point)


def serve(port: int, onnx_path: Path, meta_path: Path, oob_threshold: float, max_workers: int = 4) -> None:
    """启动 gRPC 服务并监听指定端口（默认 50051）。"""
    options = [
        ("grpc.max_send_message_length", 64 * 1024 * 1024),
        ("grpc.max_receive_message_length", 64 * 1024 * 1024),
    ]
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=max_workers), options=options)
    servicer = IM4SDCServicer(onnx_path=onnx_path, meta_path=meta_path, oob_threshold=oob_threshold)
    services.add_CompetitionToolServicer_to_server(servicer=servicer, server=server)

    bind_addr = f"[::]:{port}"
    server.add_insecure_port(bind_addr)
    server.start()
    logger.info("%s gRPC server listening on %s", TOOL_NAME, bind_addr)
    server.wait_for_termination()


def main() -> None:
    parser = argparse.ArgumentParser(description="IM4SDC ICST 2027 gRPC Minimization Service")
    parser.add_argument(
        "-p",
        "--port",
        type=int,
        default=int(os.environ.get("IM4SDC_PORT", "50051")),
        help="gRPC port (default: 50051)",
    )
    parser.add_argument(
        "--onnx",
        type=Path,
        default=Path(os.environ.get("IM4SDC_ONNX", str(DEFAULT_ONNX))),
        help="Path to pretrained ONNX model",
    )
    parser.add_argument(
        "--meta",
        type=Path,
        default=Path(os.environ.get("IM4SDC_META", str(DEFAULT_META))),
        help="Path to model metadata JSON",
    )
    parser.add_argument(
        "--oob-threshold",
        type=float,
        choices=SUPPORTED_OOB_THRESHOLDS,
        default=os.environ.get("IM4SDC_OOB_THRESHOLD", "0.50"),
        help="Evaluator OOB fraction (default: 0.50)",
    )
    args = parser.parse_args()
    if args.oob_threshold not in SUPPORTED_OOB_THRESHOLDS:
        parser.error("--oob-threshold must be 0.50, 0.35 or 0.25")
    serve(port=args.port, onnx_path=args.onnx, meta_path=args.meta, oob_threshold=args.oob_threshold)


if __name__ == "__main__":
    main()
