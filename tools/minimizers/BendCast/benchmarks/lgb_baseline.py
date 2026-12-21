"""Offline SensoDat comparator. No fitted artifacts or test cases are exported.

See BASELINE.md for the frozen configuration, versions and campaign split.
This optional script is independent of the submitted gRPC service.
"""

from __future__ import annotations

import argparse
import json
import statistics
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path

import bson
import lightgbm as lgb
import numpy as np
import shapely

PARAMETERS = {
    "objective": "cross_entropy",
    "num_leaves": 15,
    "min_data_in_leaf": 280,
    "min_sum_hessian_in_leaf": 4,
    "learning_rate": 0.065,
    "num_threads": 1,
    "num_iterations": 80,
    "max_bin": 63,
    "verbose": -1,
    "feature_fraction": 0.8,
    "force_col_wise": True,
}


def examples(path: Path):
    """Match the evaluator's BSON projection and protobuf float precision."""
    with path.open("rb") as stream:
        for doc in bson.decode_file_iter(stream):
            shape = doc["OpenDRIVE"]["road"]["planView"]["geometry"]
            samples = doc["execution_data"]["simulation_data"]
            road = [(float(p["@x"]), float(p["@y"])) for p in shape]
            trajectory = [p["position"][:2] for p in samples]
            yield (
                np.asarray(road, dtype=np.float32).astype(np.float64),
                np.asarray(trajectory, dtype=np.float32).astype(np.float64),
            )


def observed_index(road: np.ndarray, trace: np.ndarray) -> int:
    """The first axis-aligned 2x2 box with strictly over half its area outside."""
    lane = shapely.LineString(road).buffer(-5.0, single_sided=True)
    shapely.prepare(lane)
    for start in range(0, len(trace), 256):
        xy = trace[start : start + 256]
        x, y = xy.T
        boxes = shapely.box(x - 1, y - 1, x + 1, y + 1)
        # A covered box has zero area outside. Exact overlay for all others.
        for idx in np.flatnonzero(~shapely.covers(lane, boxes)):
            box = boxes[idx]
            if box.difference(lane).area / box.area > 0.5:
                return int(np.linalg.norm(road - xy[idx], axis=1).argmin())
    return -1


def design(road: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """61 geometric features along the centerline at roughly two-unit intervals."""
    dx, dy = np.diff(road, axis=0).T
    step = np.hypot(dx, dy)
    arc = np.r_[0.0, np.cumsum(step)]
    angle = np.unwrap(np.arctan2(dy, dx))
    heading = np.interp(arc, arc[:-1] + step * 0.5, angle)
    end = arc[-1]
    if not np.isfinite(end) or end <= 0:
        raise ValueError("A road must have finite, positive length")
    grid = np.linspace(0, end, int(np.ceil(end / 2)) + 1)
    angles = np.interp(grid[:, None] + np.arange(-80, 41, 2.5), arc, heading)

    def direction(pos):
        return angles[:, int((pos + 80) / 2.5)]

    def turn(pos, distance):
        return (direction(pos) - direction(pos - distance)) / distance

    basis = {"x": grid, "z": end - grid}
    for j in (0, -10, -20, -30, -40, -50, -60, 10, 20):
        basis[f"m{j}"] = turn(j + 5, 10)
    for j in (15, 20, 25, 30, 40, 50, 60):
        basis[f"d{j}"] = turn(0, j)
        basis[f"neg{j}"] = -np.minimum(turn(0, j), 0)
    for j in (10, 15, 20, 25):
        previous = turn(-j, j)
        current = turn(0, j)
        following = turn(j, j)
        basis[f"up{j}"] = current - previous
        basis[f"dn{j}"] = following - current
        basis[f"changed{j}"] = following - previous
        basis[f"kick{j}"] = current - previous * 0.7 - following * 0.5
    for j in (10, 20, 30, 50):
        k = np.diff(angles[:, int((80 - j) / 2.5) : 33], axis=1) / 2.5
        basis[f"offset{j}"] = np.mean(k, axis=1)
        basis[f"min{j}"] = np.min(k, axis=1)
        basis[f"max{j}"] = np.max(k, axis=1)
        basis[f"abs{j}"] = np.mean(np.abs(k), axis=1)
        basis[f"absd{j}"] = np.sum(np.abs(np.diff(k, axis=1)), axis=1)
    return np.stack(list(basis.values()), axis=1).astype("float32"), arc, list(basis)


def labels(grid: np.ndarray, arc: np.ndarray, index: int) -> np.ndarray:
    """Gaussian first-event mass, conditioned on remaining exposure."""
    if index >= 0:
        delta = grid - arc[index]
        kernel = np.exp(-0.5 * (delta / 3.0) ** 2)
        kernel /= kernel.sum()
    else:
        kernel = np.zeros_like(grid)
    exposure = np.maximum(0.0, 1.0 - np.cumsum(kernel) + kernel)
    hazard = (kernel / np.maximum(exposure, 1e-7)).clip(0, 1)
    return np.column_stack((hazard, exposure))


def fingerprint(road: np.ndarray) -> bytes:
    return sha256(road.tobytes()).digest()


def fit(path: Path) -> tuple[lgb.Booster, set[bytes], int]:
    x_rows, targets, signatures = [], [], set()
    for road, trace in examples(path):
        signatures.add(fingerprint(road))
        x, arc, names = design(road)
        index = observed_index(road, trace)
        targets.append(labels(x[:, 0], arc, index))
        x_rows.append(x)
    if not x_rows:
        raise ValueError("Training input is empty")
    y, weights = np.concatenate(targets).T
    keep = weights >= 0.02
    training = lgb.Dataset(
        np.vstack(x_rows)[keep],
        y[keep].clip(0, 1),
        weight=weights[keep],
        feature_name=names,
    )
    return lgb.train(PARAMETERS.copy(), training), signatures, len(x_rows)


def predict(model: lgb.Booster, road: np.ndarray) -> int:
    x, arc, _ = design(road)
    hazard = np.clip(model.predict(x, num_threads=1), 0, 1)
    mass = hazard * np.r_[1.0, np.cumprod(1.0 - hazard)[:-1]]
    if mass.sum() < 0.40:
        return -1
    kernel = [0.15, 0.25, 0.30, 0.20, 0.10]
    smooth = np.convolve(mass, kernel, mode="full")[2 : len(mass) + 2]
    return int(np.argmin(np.abs(arc - x[smooth.argmax(), 0])))


@dataclass
class Counts:
    n: int = 0
    events: int = 0
    positive: int = 0
    tn: int = 0
    errors: list[int] = field(default_factory=list)

    def add(self, observed: int, prediction: int) -> None:
        self.n += 1
        self.events += observed >= 0
        self.positive += prediction >= 0
        self.tn += observed < 0 and prediction < 0
        if observed >= 0 and prediction >= 0:
            self.errors.append(abs(observed - prediction))

    def report(self) -> dict:
        if not self.n:
            raise ValueError("Test input is empty")
        tp = len(self.errors)
        exact = self.tn + self.errors.count(0)
        balanced = None
        if self.n > self.events > 0:
            balanced = (tp / self.events + self.tn / (self.n - self.events)) / 2
        return {
            "n": self.n,
            "events": self.events,
            "predicted_positive": self.positive,
            "true_negative": self.tn,
            "true_positive": tp,
            "balanced_accuracy": balanced,
            "f1": 2 * tp / max(1, self.events + self.positive),
            "exact": exact,
            "exact_accuracy": exact / self.n,
            "always_negative_exact": (self.n - self.events) / self.n,
            "within_5_on_failures": sum(error <= 5 for error in self.errors),
            "within_10_on_failures": sum(error <= 10 for error in self.errors),
            "median_error_detected_failures_only": statistics.median(self.errors)
            if tp
            else None,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("--test", type=Path, required=True, nargs="+")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if len({p.name for p in args.test}) != len(args.test):
        parser.error("Test filenames must be distinct")
    if args.output is not None and args.output.exists():
        parser.error("Choose a fresh output file")
    model, signatures, n_train = fit(args.train)
    pooled = Counts()
    reports = {}
    for path in args.test:
        current = Counts()
        for road, trace in examples(path):
            if fingerprint(road) in signatures:
                raise ValueError("Exact training road found in test campaign")
            point = predict(model, road)
            observed = observed_index(road, trace)
            current.add(observed, point)
            pooled.add(observed, point)
        reports[path.name] = current.report()
    report = {
        "training": args.train.name,
        "training_runs": n_train,
        "campaigns": reports,
        "pooled": pooled.report(),
        "lightgbm": lgb.__version__,
        "numpy": np.__version__,
        "shapely": shapely.__version__,
    }
    payload = json.dumps(report, indent=2)
    if args.output is not None:
        with args.output.open("x", encoding="utf-8") as fp:
            fp.write(payload + "\n")
    print(payload)


if __name__ == "__main__":
    main()
