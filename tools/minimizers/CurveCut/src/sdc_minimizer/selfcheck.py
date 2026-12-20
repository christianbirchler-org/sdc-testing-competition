"""A gRPC client that checks a running tool end-to-end, with no dataset needed.

Two modes:

* **in-process** (no target): start a server on a free local port, then run all
  checks against it, including ``Initialize``.
* **remote** (``--target HOST:PORT``): check an already running server. We skip
  ``Initialize`` here so we do not overwrite a model it was trained with.

CI uses the remote mode inside a container started with ``--network none`` to
prove the tool works without internet access.
"""

from __future__ import annotations

from collections.abc import Callable

import grpc

from sdc_minimizer.config import Settings
from sdc_minimizer.converters import execution_to_proto, road_to_proto
from sdc_minimizer.domain import Road
from sdc_minimizer.generated import interface_2027_pb2 as pb
from sdc_minimizer.generated import interface_2027_pb2_grpc as pb_grpc
from sdc_minimizer.samples import example_executions, turning_road
from sdc_minimizer.server import build_server, create_servicer


def _check(description: str, condition: bool, detail: str, report: Callable[[str], None]) -> bool:
    report(f"  [{'ok' if condition else 'FAIL'}] {description}: {detail}")
    return condition


def _minimize_checks(
    stub: pb_grpc.CompetitionToolStub, label: str, report: Callable[[str], None]
) -> bool:
    road = turning_road(test_id="selfcheck-" + label.lower().replace(" ", "-"))
    reply = stub.Minimize(road_to_proto(road), timeout=10)
    ok = _check(
        f"Minimize ({label})",
        reply.testId == road.test_id and -1 <= reply.roadPoint < len(road),
        f"test {reply.testId!r} -> road point {reply.roadPoint} (valid range -1..{len(road) - 1})",
        report,
    )
    empty = stub.Minimize(road_to_proto(Road("selfcheck-empty", [])), timeout=10)
    ok &= _check(
        "Minimize (empty road)",
        empty.roadPoint == -1 and empty.testId == "selfcheck-empty",
        f"-> {empty.roadPoint} (expected -1)",
        report,
    )
    return ok


def run_checks(target: str, *, initialize: bool, report: Callable[[str], None] = print) -> bool:
    """Run the checks against the server at ``target``; return ``True`` if all pass."""
    with grpc.insecure_channel(target) as channel:
        try:
            grpc.channel_ready_future(channel).result(timeout=15)
        except grpc.FutureTimeoutError:
            report(f"  [FAIL] could not connect to {target} within 15 s")
            return False
        stub = pb_grpc.CompetitionToolStub(channel)

        name = stub.Name(pb.Empty(), timeout=10).name
        ok = _check("Name", bool(name), repr(name), report)
        ok &= _minimize_checks(stub, "before Initialize" if initialize else "remote", report)
        if initialize:
            executions = [execution_to_proto(e) for e in example_executions()]
            reply = stub.Initialize(iter(executions), timeout=60)
            ok &= _check("Initialize", reply.ok, f"ok={reply.ok}", report)
            ok &= _minimize_checks(stub, "after Initialize", report)
    return ok


def selfcheck(settings: Settings, target: str | None = None) -> bool:
    """Run the self-check against ``target``, or against a temporary in-process server."""
    if target is not None:
        print(f"Checking the running tool at {target} (Initialize skipped):")
        return run_checks(target, initialize=False)

    # Port 0: let the OS pick a free port, so this never clashes with a running server.
    local = settings.with_overrides(host="127.0.0.1", port=0)
    server, port = build_server(create_servicer(local), local)
    server.start()
    try:
        print(f"Checking an in-process tool on 127.0.0.1:{port} (strategy={local.strategy}):")
        return run_checks(f"127.0.0.1:{port}", initialize=True)
    finally:
        server.stop(grace=None)
