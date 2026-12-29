"""gRPC server for KinMin: Physics-Informed Kinematic-Survival SDC Test Minimizer."""
from __future__ import annotations

import argparse
from concurrent import futures
import logging
from pathlib import Path
import threading
import time

import grpc
import numpy as np

import interface_2027_pb2 as messages
import interface_2027_pb2_grpc as services
from model import AdaptiveKinMin

MODEL_PATH = Path(__file__).with_name("kinmin_model.joblib")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
LOGGER = logging.getLogger("kinmin")


def _extract_road_array(road_points) -> tuple[np.ndarray, list[int]]:
    """Return ordered (N, 2) float64 coordinates and corresponding sequenceNumber list."""
    if not road_points:
        return np.zeros((0, 2), dtype=np.float64), []
    ordered = sorted(road_points, key=lambda p: p.sequenceNumber)
    coords = np.array([[float(p.x), float(p.y)] for p in ordered], dtype=np.float64)
    seq_nums = [int(p.sequenceNumber) for p in ordered]
    return coords, seq_nums


def _extract_traj_array(trajectory) -> np.ndarray:
    """Return ordered (T, 2) float64 trajectory coordinates."""
    pts = list(trajectory.trajectoryPoints) if trajectory is not None else []
    if not pts:
        return np.zeros((0, 2), dtype=np.float64)
    ordered = sorted(pts, key=lambda p: p.sequenceNumber)
    return np.array([[float(p.x), float(p.y)] for p in ordered], dtype=np.float64)


class KinMinServicer(services.CompetitionToolServicer):
    """ICST 2027 SDC CompetitionTool implementation."""

    def __init__(self, model_path: Path | None = MODEL_PATH) -> None:
        self._lock = threading.RLock()
        path_str = str(model_path) if (model_path is not None and model_path.exists()) else None
        self.minimizer = AdaptiveKinMin(pretrained_path=path_str)
        LOGGER.info(
            "KinMin initialized (pretrained=%s)",
            "loaded" if self.minimizer.pretrained is not None else "physics-fallback",
        )

    def Name(self, request, context):
        return messages.NameReply(name="KinMin")

    def Initialize(self, request_iterator, context):
        t0 = time.perf_counter()
        executions: list[tuple[np.ndarray, np.ndarray, bool]] = []
        try:
            for item in request_iterator:
                rp, _ = _extract_road_array(item.testCase.roadPoints)
                tp = _extract_traj_array(item.trajectory)
                if rp.shape[0] >= 3 and tp.shape[0] >= 2:
                    executions.append((rp, tp, bool(item.hasFailed)))
            with self._lock:
                stats = self.minimizer.initialize_from_executions(executions)
            LOGGER.info("Initialize complete in %.2fs: %s", time.perf_counter() - t0, stats)
            return messages.InitializationReply(ok=True)
        except Exception as exc:
            LOGGER.exception("Initialize error (falling back to pretrained prior): %s", exc)
            with self._lock:
                self.minimizer.reset_online()
            return messages.InitializationReply(ok=True)

    def Minimize(self, request, context):
        test_id = request.testId
        try:
            rp, seq_nums = _extract_road_array(request.roadPoints)
            if rp.shape[0] < 3:
                return messages.MinimizationReply(testId=test_id, roadPoint=-1)
            with self._lock:
                pred_idx = self.minimizer.predict(rp)
            if pred_idx < 0 or pred_idx >= len(seq_nums):
                road_point = -1
            else:
                road_point = seq_nums[pred_idx]
            return messages.MinimizationReply(testId=test_id, roadPoint=int(road_point))
        except Exception as exc:
            LOGGER.exception("Minimize error for testId=%s: %s", test_id, exc)
            return messages.MinimizationReply(testId=test_id, roadPoint=-1)


def serve(port: int = 50051, max_workers: int = 2) -> None:
    server = grpc.server(
        futures.ThreadPoolExecutor(max_workers=max_workers),
        options=[
            ("grpc.max_receive_message_length", 64 * 1024 * 1024),
            ("grpc.max_send_message_length", 64 * 1024 * 1024),
        ],
    )
    services.add_CompetitionToolServicer_to_server(KinMinServicer(), server)
    bind_addr = f"[::]:{port}"
    server.add_insecure_port(bind_addr)
    server.start()
    LOGGER.info("KinMin gRPC server listening on %s", bind_addr)
    try:
        server.wait_for_termination()
    except KeyboardInterrupt:
        LOGGER.info("Shutting down KinMin gRPC server...")
        server.stop(0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="KinMin gRPC server for ICST 2027 SDC Testing Competition.")
    parser.add_argument("-p", "--port", type=int, default=50051, help="gRPC listening port (default: 50051).")
    args = parser.parse_args()
    serve(port=args.port)
