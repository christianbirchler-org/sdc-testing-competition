"""Exercise BendCast over gRPC using the upstream evaluator and local SensoDat BSON.

Run in the project root with Python 3.12. Isolate protocol testing from any
out-of-campaign generalization claims. Use a second BSON to test a new campaign.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import random
import statistics
import sys
import time
from collections import Counter
from hashlib import sha256
from pathlib import Path

import bson
import grpc

ROOT = Path(__file__).resolve().parents[1]


def evaluator(path):
    path = path.resolve()
    if (path.parent / "interface_2027.proto").read_text() != (
        ROOT / "interface_2027.proto"
    ).read_text():
        raise ValueError("The service and evaluator require the same 2027 schema")
    sys.path.insert(0, str(path))
    spec = importlib.util.spec_from_file_location("official_sdc_cli", path / "main.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def load(official, path):
    # Equivalent to the two projections used by SENSODAT_QUERY_PIPELINE.
    # The evaluator performs the conversion to float32 over its own protobuf.
    result = []
    with path.open("rb") as stream:
        for doc in bson.decode_file_iter(stream):
            info = doc["OpenDRIVE"]["header"]["sdc_test_info"]
            road = doc["OpenDRIVE"]["road"]["planView"]["geometry"]
            trajectory = doc["execution_data"]["simulation_data"]
            result.append(
                official._get_SDCTestExecution(
                    {
                        "road_points": [
                            {"x": float(p["@x"]), "y": float(p["@y"])} for p in road
                        ],
                        "trajectory": [
                            {"x": p["position"][0], "y": p["position"][1]}
                            for p in trajectory
                        ],
                        "meta_data": {
                            "test_info": {
                                "test_id": info["@test_id"],
                                "test_outcome": info["@test_outcome"],
                            }
                        },
                    }
                )
            )
    return result


def road_signature(case):
    return sha256(
        b"".join(p.SerializeToString() for p in case.testCase.roadPoints)
    ).hexdigest()


def split(rows, test, seed):
    keys = sorted({road_signature(e) for e in rows})
    random.Random(seed).shuffle(keys)
    held = (
        set(keys[: max(1, len(keys) // 5)])
        if test is None
        else {road_signature(e) for e in test}
    )
    train = [e for e in rows if road_signature(e) not in held]
    if test is None:
        test = [e for e in rows if road_signature(e) in held]
    if not test or not train:
        raise ValueError("Evaluation requires disjoint, nonempty road sets")
    return train, test


def summary(records):
    counts = Counter()
    errors, elapsed = [], []
    for item in records:
        truth = item["observed"]
        guess = item["predicted"]
        counts["exact"] += truth == guess
        counts["detected"] += guess >= 0
        counts["events"] += truth >= 0
        counts["metadata_disagreement"] += item["failed"] != (truth >= 0)
        counts["within_5_on_failures"] += (
            truth >= 0 and guess >= 0 and abs(guess - truth) <= 5
        )
        counts["true_positive"] += truth >= 0 and guess >= 0
        counts["true_negative"] += truth < 0 and guess < 0
        if truth >= 0 and guess >= 0:
            errors.append(abs(guess - truth))
        elapsed.append(item["rpc_ms"])
    balanced = None
    n, p = len(records), counts["events"]
    if p and p < n:
        balanced = (counts["true_positive"] / p + counts["true_negative"] / (n - p)) / 2
    return dict(
        n=n,
        **counts,
        balanced_accuracy=balanced,
        exact_accuracy=counts["exact"] / n,
        always_negative_exact=(n - p) / n,
        median_error_detected_failures_only=statistics.median(errors)
        if errors
        else None,
        median_rpc_ms=statistics.median(elapsed),
        p95_rpc_ms=sorted(elapsed)[(95 * n - 1) // 100],
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "evaluator",
        type=Path,
        help="Official tools/minimizers/tool_evaluator directory",
    )
    ap.add_argument(
        "data",
        type=Path,
        help="Training BSON, or split with 20 percent of unique roads held out",
    )
    ap.add_argument("--test", type=Path, help="Separate test campaign BSON")
    ap.add_argument("--seed", type=int, default=721)
    ap.add_argument("--port", type=int, default=50051)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    if args.output.exists() or args.output.is_symlink():
        ap.error("Choose a new file for --output. Existing files are never replaced.")
    official = evaluator(args.evaluator)
    rows = load(official, args.data)
    test_rows = load(official, args.test) if args.test else None
    train, test = split(rows, test_rows, args.seed)
    report = []
    with grpc.insecure_channel(f"127.0.0.1:{args.port}") as channel:
        stub = official.server_client.CompetitionToolStub(channel)
        name = stub.Name(official.interface.Empty(), timeout=10).name
        if name != "BendCast":
            raise ValueError(f"Unexpected server {name!r}")
        start = time.perf_counter()
        if not stub.Initialize(iter(train), timeout=240).ok:
            raise ValueError("Training declined")
        init = time.perf_counter() - start
        for row in test:
            start = time.perf_counter()
            reply = stub.Minimize(row.testCase, timeout=10)
            elapsed = time.perf_counter() - start
            if row.testCase.testId != reply.testId or not -1 <= reply.roadPoint < len(
                row.testCase.roadPoints
            ):
                raise ValueError("Invalid minimizer reply")
            result = official.Evaluator.evaluate(reply, row, oob=0.5)
            report.append(
                {
                    "road_sha256": road_signature(row),
                    "observed": result.observed_oob_id,
                    "predicted": result.estimated_oob_id,
                    "n": len(row.testCase.roadPoints),
                    "failed": row.hasFailed,
                    "rpc_ms": elapsed * 1000,
                }
            )
    overview = {
        "name": name,
        "dataset": args.data.name,
        "test_dataset": args.test.name if args.test else None,
        "seed": None if args.test else args.seed,
        "train": len(train),
        "initialize_seconds": init,
        "local_diagnostics": summary(report),
    }
    print(json.dumps(overview, indent=2))
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(dict(**overview, cases=report), stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
