"""IM4SDC v3 离线 ONNX 序列推理与 Initialize 秒级在线阈值自适应引擎。"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import onnxruntime as ort

from geometry import RoadFeatureBundle, compute_oob_index, extract_road_features, is_valid_road

logger = logging.getLogger("IM4SDC.model")
ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
DEFAULT_ONNX = ARTIFACTS_DIR / "im4sdc_seq_v3_tf.onnx"
DEFAULT_META = ARTIFACTS_DIR / "im4sdc_v3_meta.json"
SUPPORTED_OOB_THRESHOLDS = (0.50, 0.35, 0.25)


@dataclass
class ExecutionRecord:
    """统一的历史执行样本结构（兼容 gRPC 流式输入与离线评测）。"""

    test_id: str
    road_points: np.ndarray  # (N, 2), float32/float64
    trajectory_points: np.ndarray  # (T, 2), float32/float64
    has_failed: bool
    oob_index: int | None = None


@dataclass
class PredictionResult:
    """单条道路的预测结果（包含诊断概率）。"""

    road_point: int  # 预测首次 OOB 路点索引；-1 表示安全不出界
    oob_probability: float  # 融合后的整路 OOB 概率
    candidate_point: int  # 若判定出界时的最优定位点索引
    hazard_oob_prob: float  # 生存头给出的整路 OOB 概率
    road_head_prob: float  # 道路级分类头给出的 OOB 概率


def decode_grid_outputs(
    haz_probs: np.ndarray,
    loc_probs: np.ndarray,
    road_prob: float,
    grid_arc: np.ndarray,
    raw_arc: np.ndarray,
    w_road: float = 0.72,
    w_loc: float = 0.55,
) -> tuple[float, int, float]:
    """将 1m 网格神经网络三头输出映射回原始路点并执行反比误差贝叶斯最优解码。

    最大化期望综合定位得分:
        U(k) = sum_i p_i * (0.65 / (1 + |i - k|) + 0.35 / (1 + |s_i - s_k| / 5.0))
    """
    m = len(haz_probs)
    n = len(raw_arc)
    if m == 0 or n == 0:
        return 0.0, -1, 0.0

    # 1. 由逐米离散生存风险 h_t 合成首次命中分布 p_surv
    h = np.clip(haz_probs.astype(np.float64), 0.0, 1.0 - 1e-7)
    surv = np.empty(m, dtype=np.float64)
    surv[0] = 1.0
    if m > 1:
        surv[1:] = np.cumprod(1.0 - h[:-1])
    p_surv = h * surv
    surv_total = float(np.clip(np.sum(p_surv), 0.0, 1.0))

    p_surv_norm = p_surv / max(surv_total, 1e-12)
    p_loc = np.clip(loc_probs.astype(np.float64), 0.0, 1.0)
    p_loc_norm = p_loc / max(float(np.sum(p_loc)), 1e-12)

    p_grid = (1.0 - w_loc) * p_surv_norm + w_loc * p_loc_norm
    # 2. 线性插值映射回原始路点坐标
    p_raw = np.interp(raw_arc.astype(np.float64), grid_arc.astype(np.float64), p_grid)
    p_raw_sum = float(np.sum(p_raw))
    if p_raw_sum <= 1e-12:
        cand = int(np.argmax(p_raw))
    else:
        p_raw = p_raw / p_raw_sum
        if n <= 600:
            idx = np.arange(n, dtype=np.float64)
            idx_k = 1.0 / (1.0 + np.abs(idx[:, None] - idx[None, :]))
            dist_k = 1.0 / (1.0 + np.abs(raw_arc[:, None] - raw_arc[None, :]) / 5.0)
            util = p_raw @ (0.65 * idx_k + 0.35 * dist_k)
            cand = int(np.argmax(util))
        else:
            # 超长道路先聚焦主峰附近再求反比期望最优，保证毫秒级延迟
            center = int(np.argmax(p_raw))
            lo = max(0, center - 120)
            hi = min(n, center + 121)
            all_idx = np.arange(n, dtype=np.float64)
            cand_idx = np.arange(lo, hi, dtype=np.float64)
            idx_k = 1.0 / (1.0 + np.abs(all_idx[:, None] - cand_idx[None, :]))
            dist_k = 1.0 / (1.0 + np.abs(raw_arc[:, None] - raw_arc[lo:hi][None, :]) / 5.0)
            util = p_raw @ (0.65 * idx_k + 0.35 * dist_k)
            cand = lo + int(np.argmax(util))

    fused_prob = float(w_road * road_prob + (1.0 - w_road) * surv_total)
    return fused_prob, cand, surv_total


def _calibrate_threshold_online(
    probs: np.ndarray,
    cands: np.ndarray,
    truths: np.ndarray,
    raw_arcs: Sequence[np.ndarray],
    default_thr: float,
) -> tuple[float, dict[str, float]]:
    """在 Initialize 流式样本上做带先验正则的报警阈值校准（适配新道路生成器或不同 OOB 先验率）。"""
    pos = truths >= 0
    neg = ~pos
    if int(np.sum(pos)) < 4 or int(np.sum(neg)) < 4:
        return default_thr, {}

    n = len(truths)
    cand_inv_idx = np.zeros(n, dtype=np.float64)
    cand_inv_dist = np.zeros(n, dtype=np.float64)
    for i in np.flatnonzero(pos):
        t = int(truths[i])
        c = int(cands[i])
        arc = raw_arcs[i]
        if 0 <= c < len(arc) and 0 <= t < len(arc):
            ei = abs(t - c)
            em = abs(float(arc[t] - arc[c]))
            cand_inv_idx[i] = 1.0 / (1.0 + ei)
            cand_inv_dist[i] = 1.0 / (1.0 + em / 10.0)

    # 样本越少，越向离线 OOF 校准默认阈值收缩，彻底杜绝小样本过拟合
    prior_strength = 0.08 * min(1.0, 40.0 / max(float(n), 1.0))

    best_thr = default_thr
    best_obj = -1e9
    best_stats: dict[str, float] = {}
    for thr in np.linspace(0.20, 0.80, 61):
        alerts = probs >= thr
        tp = float(np.sum(alerts & pos))
        fp = float(np.sum(alerts & neg))
        fn = float(np.sum((~alerts) & pos))
        tn = float(np.sum((~alerts) & neg))
        recall = tp / max(tp + fn, 1.0)
        precision = tp / max(tp + fp, 1.0)
        fpr = fp / max(fp + tn, 1.0)
        f1 = 2.0 * precision * recall / max(precision + recall, 1e-9)

        ov_inv_idx = (tn + float(np.sum(cand_inv_idx[alerts & pos]))) / n
        ov_inv_dist = (tn + float(np.sum(cand_inv_dist[alerts & pos]))) / n
        oob_inv_idx = float(np.sum(cand_inv_idx[alerts & pos])) / max(float(np.sum(pos)), 1.0)

        penalty = prior_strength * abs(float(thr) - default_thr)
        obj = 0.35 * ov_inv_idx + 0.35 * ov_inv_dist + 0.30 * f1 + 0.15 * oob_inv_idx - penalty
        if obj > best_obj:
            best_obj = obj
            best_thr = float(thr)
            best_stats = {
                "f1": round(f1, 4),
                "fpr": round(fpr, 4),
                "recall": round(recall, 4),
                "ov_inv_idx": round(ov_inv_idx, 4),
                "oob_inv_idx": round(oob_inv_idx, 4),
            }
    return best_thr, best_stats


class IM4SDCModel:
    """IM4SDC v3 离线 ONNX + 秒级在线自适应预测引擎。"""

    def __init__(
        self,
        onnx_path: Path | str | None = None,
        meta_path: Path | str | None = None,
        oob_threshold: float = 0.50,
    ) -> None:
        model_path = Path(onnx_path) if onnx_path is not None else DEFAULT_ONNX
        metadata_path = Path(meta_path) if meta_path is not None else DEFAULT_META

        meta = json.loads(metadata_path.read_text(encoding="utf-8"))
        oob_thresholds = tuple(float(v) for v in meta["oob_thresholds"])
        alarm_thresholds = tuple(float(v) for v in meta["calibrated_thresholds"])
        self.w_road = float(meta["w_road"])
        self.w_loc = float(meta["w_loc"])
        if oob_thresholds != SUPPORTED_OOB_THRESHOLDS or len(alarm_thresholds) != len(oob_thresholds):
            raise ValueError("Metadata thresholds do not match the three model channels")
        if not all(0.0 <= v <= 1.0 for v in (*alarm_thresholds, self.w_road, self.w_loc)):
            raise ValueError("Model probability thresholds and fusion weights must be in [0, 1]")

        self.oob_threshold = oob_threshold
        self.active_channel = oob_thresholds.index(oob_threshold)
        self.default_threshold = alarm_thresholds[self.active_channel]
        self.active_threshold = self.default_threshold
        if not model_path.is_file():
            raise FileNotFoundError(f"ONNX model is missing: {model_path}")
        self.session = self._load_onnx(model_path)
        feature_count = self.session.get_inputs()[0].shape[-1]
        if feature_count != 76 or int(meta["in_features"]) != feature_count:
            raise ValueError("ONNX model and metadata must match the 76 road features")

    def _load_onnx(self, path: Path) -> ort.InferenceSession:
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        providers = ["CPUExecutionProvider"]
        if "CUDAExecutionProvider" in ort.get_available_providers():
            providers.insert(0, "CUDAExecutionProvider")
        session = ort.InferenceSession(str(path), sess_options=options, providers=providers)
        logger.info("Loaded ONNX model: %s (providers=%s)", path.name, session.get_providers())
        return session

    def _infer_bundle_onnx(self, bundle: RoadFeatureBundle) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x = bundle.grid_features.astype(np.float32)[None, :, :]
        mask = np.ones((1, x.shape[1]), dtype=np.float32)
        oh, ol, orp = self.session.run(None, {"x": x, "mask": mask})
        if not all(np.all(np.isfinite(values)) for values in (oh, ol, orp)):
            raise ValueError("The ONNX model produced non-finite outputs")
        return oh[0], ol[0], orp[0]

    def calibrate(
        self,
        records: Sequence[ExecutionRecord],
        max_cases: int = 240,
    ) -> tuple[float, dict[str, Any]]:
        """Fit an alarm threshold at the configured OOB cutoff without changing live state."""
        started = time.perf_counter()
        selected = records
        if len(records) > max_cases:
            indices = np.linspace(0, len(records) - 1, max_cases, dtype=np.int64)
            selected = [records[i] for i in indices]

        valid_records = []
        truth_indices = []
        for rec in selected:
            if not is_valid_road(rec.road_points):
                continue
            if len(rec.trajectory_points) == 0 or not np.all(np.isfinite(rec.trajectory_points)):
                continue
            valid_records.append(rec)
            truth_indices.append(compute_oob_index(rec.road_points, rec.trajectory_points, self.oob_threshold))

        truths = np.asarray(truth_indices, dtype=np.int64)
        n_valid = len(truths)
        n_pos = int(np.count_nonzero(truths >= 0))
        n_neg = n_valid - n_pos
        geometry_done = time.perf_counter()
        report = {
            "valid_cases": n_valid,
            "pos": n_pos,
            "neg": n_neg,
            "oob_threshold": self.oob_threshold,
            "active_channel": self.active_channel,
            "oob_s": round(geometry_done - started, 3),
        }
        if n_valid < 16 or min(n_pos, n_neg) < 4:
            return self.default_threshold, {**report, "status": "using_pretrained_default"}

        probs = np.empty(n_valid, dtype=np.float64)
        cands = np.empty(n_valid, dtype=np.int64)
        raw_arcs: list[np.ndarray] = []
        ch = self.active_channel
        for i, rec in enumerate(valid_records):
            bundle = extract_road_features(rec.road_points)
            raw_arcs.append(bundle.arc_length)
            oh, ol, orp = self._infer_bundle_onnx(bundle)
            probs[i], cands[i], _ = decode_grid_outputs(
                oh[:, ch], ol[:, ch], float(orp[ch]), bundle.grid_arc, bundle.arc_length, self.w_road, self.w_loc
            )

        threshold, stats = _calibrate_threshold_online(probs, cands, truths, raw_arcs, self.default_threshold)
        return threshold, {
            **report,
            "status": "calibrated",
            "cal_stats": stats,
            "infer_cal_s": round(time.perf_counter() - geometry_done, 3),
        }

    def predict(
        self,
        road_points: Sequence[tuple[float, float]] | np.ndarray,
        bundle: RoadFeatureBundle | None = None,
    ) -> PredictionResult:
        """对单条未执行道路预测是否 OOB 及其首次出界路点索引。"""
        road = np.asarray(road_points, dtype=np.float32)
        if not is_valid_road(road):
            raise ValueError("A road must have finite coordinates and a nonzero segment")
        n_pts = len(road)
        if bundle is None:
            bundle = extract_road_features(road)

        oh, ol, orp = self._infer_bundle_onnx(bundle)
        ch = self.active_channel
        fused_prob, cand_idx, surv_prob = decode_grid_outputs(
            oh[:, ch],
            ol[:, ch],
            float(orp[ch]),
            bundle.grid_arc,
            bundle.arc_length,
            self.w_road,
            self.w_loc,
        )
        cand_idx = int(np.clip(cand_idx, 0, n_pts - 1))
        pred_point = cand_idx if fused_prob >= self.active_threshold else -1
        return PredictionResult(
            road_point=pred_point,
            oob_probability=fused_prob,
            candidate_point=cand_idx,
            hazard_oob_prob=surv_prob,
            road_head_prob=float(orp[ch]),
        )
