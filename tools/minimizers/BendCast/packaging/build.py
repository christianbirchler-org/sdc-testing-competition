"""Create and exercise BendCast's Docker-loadable Linux AMD64 archive.

Use from a Linux shell or WSL2 with the inputs documented in README.md.
Only the explicit wheel download mode makes requests. The build runs inside
a user namespace with a private network. The service sees a read-only image
filesystem, temporary scratch space and two device files.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import socket
import subprocess
import sys
import tempfile
import urllib.request
from hashlib import sha256
from pathlib import Path

from image import ARCHIVE, Environment, digest, normalize, write_archive

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
LOCK = HERE / "linux-amd64.lock"
FILES = (
    "requirements.txt",
    "LICENSE.md",
    "server.py",
    "interface_2027.proto",
    "interface_2027_pb2.py",
    "interface_2027_pb2_grpc.py",
    "learner/__init__.py",
    "learner/features.py",
    "learner/geometry.py",
    "learner/survival.py",
)
EXTRA = (LOCK, HERE / "DEPENDENCIES.md")
CHECKSUMS = {
    "Dockerfile": "c97eb130d453fad1b095519e0a2a38ca7c572378ca790febcfb0335824c9c156",
    ".dockerignore": "aa9ac1e5c68efdf87469005a2e6151e1ba1d241913a8752c583ed6ef3a620dee",
}


def wheel_lock():
    pins = {}
    for line in LOCK.read_text(encoding="utf8").splitlines():
        if not line or line.startswith("#"):
            continue
        name, checksum = line.split(" --hash=sha256:")
        pins[name] = checksum
    if set(pins) != set((ROOT / "requirements.txt").read_text().splitlines()):
        raise ValueError("Refresh linux-amd64.lock after changing requirements.txt")
    return pins


def fetch(cache):
    folder = cache / "wheels"
    folder.mkdir(parents=True, exist_ok=True)
    for spec, expected in wheel_lock().items():
        name, version = spec.split("==")
        with urllib.request.urlopen(
            f"https://pypi.org/pypi/{name}/{version}/json", timeout=30
        ) as r:
            metadata = json.load(r)
        (wheel,) = [
            item for item in metadata["urls"] if item["digests"]["sha256"] == expected
        ]
        file = folder / wheel["filename"]
        if (
            file.parent != folder
            or file.suffix != ".whl"
            or wheel["yanked"]
            or not wheel["url"].startswith("https://files.pythonhosted.org/")
        ):
            raise ValueError(f"Invalid wheel for {spec}")
        if not file.exists():
            with urllib.request.urlopen(wheel["url"], timeout=120) as r:
                data = r.read()
            if sha256(data).hexdigest() != expected:
                raise ValueError(f"Download mismatch: {spec}")
            file.write_bytes(data)
        if file.is_symlink() or digest(file) != expected:
            raise ValueError(f"Cached wheel mismatch: {file.name}")
        print("Checked", file.name)


def sources():
    for key, checksum in CHECKSUMS.items():
        if sha256(normalize(ROOT / key)).hexdigest() != checksum:
            raise ValueError(f"Review changes to {key} before exporting")
    app = {p.name: normalize(p) for p in EXTRA}
    app.update({name: normalize(ROOT / name) for name in FILES})
    for name, data in app.items():
        if name.endswith(".py"):
            compile(data, name, "exec")
    return app


def command(*args, **kwargs):
    subprocess.run(args, check=True, timeout=180, **kwargs)


def sandbox(stage):
    if os.getpid() != 1 or os.getuid() != 0 or sys.flags.optimize:
        raise RuntimeError(
            "Invoke through unshare -Urmpnf --mount-proc without optimization"
        )
    mapped = Path("/proc/self/uid_map").read_text().split()
    if len(mapped) != 3 or mapped[0] != "0" or mapped[1] == "0" or mapped[2] != "1":
        raise RuntimeError("Unexpected UID mapping")
    command("ip", "link", "set", "lo", "up")
    if [name for _, name in socket.if_nameindex()] != ["lo"]:
        raise RuntimeError("Expected a private network with loopback only")
    root = stage / "root"
    root.mkdir()
    command("mount", "-t", "tmpfs", "-o", "nosuid,nodev,size=512m", "tmpfs", root)
    return root


def populate(root, layers):
    for layer in layers:
        command("tar", "--no-same-owner", "-xzf", layer, "-C", root)
    for dev in ("null", "urandom"):
        target = root / "dev" / dev
        target.touch()
        command("mount", "--bind", f"/dev/{dev}", target)
    for folder in ("tmp", "dev/shm"):
        target = root / folder
        target.mkdir(exist_ok=True)
        command(
            "mount",
            "-t",
            "tmpfs",
            "-o",
            "size=160m,nosuid,nodev,noexec,mode=1777",
            "tmpfs",
            target,
        )


def child_prefix(root):
    return [
        "setpriv",
        "--no-new-privs",
        "unshare",
        "--map-user=10002",
        "--map-group=10002",
        "--root",
        root,
        "--wd",
        "/app",
    ]


def install(root, app, wheels, env):
    for name, data in app.items():
        dest = root / "app" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)

    # Only the pinned wheels are copied. The host's cache stays outside.
    (root / "tmp/wheels").mkdir()
    for file in wheels:
        (root / "tmp/wheels" / file.name).write_bytes(file.read_bytes())
    prefix = [*child_prefix(root), "python", "-m", "pip", "--disable-pip-version-check"]
    command(
        *prefix,
        "install",
        "--only-binary=:all:",
        "--require-hashes",
        "--no-cache-dir",
        "--no-compile",
        "--target",
        "/opt/vendor",
        "-r",
        "linux-amd64.lock",
        "--no-index",
        "--find-links",
        "/tmp/wheels",
        env={**env, "PYTHONHASHSEED": "0"},
    )
    command(*prefix, "check", env=env)


def smoke(root, metadata):
    command("mount", "-o", "remount,ro,nosuid,nodev", "tmpfs", root)
    prefix = child_prefix(root)
    env = dict(item.split("=", 1) for item in metadata["Env"])
    with subprocess.Popen([*prefix, *metadata["Cmd"]], env=env) as server:
        try:
            source = (HERE / "smoke.py").read_bytes()
            command(*prefix, "python", "-B", "-", input=source, env=env)
            status = Path(f"/proc/{server.pid}/status").read_text()
            if (
                "CapEff:\t0000000000000000" not in status
                or "NoNewPrivs:\t1" not in status
            ):
                raise RuntimeError("Unexpected service capabilities")
        finally:
            if server.poll() is None:
                server.terminate()
                server.wait(timeout=10)
        if server.returncode != 0:
            raise RuntimeError(f"Service exited with code {server.returncode}")


def build(cache, stage, target, verify):
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise RuntimeError("Use Linux AMD64 natively or through WSL2")
    files = sources()
    expected = sorted(wheel_lock().values())
    wheels = sorted((cache / "wheels").glob("*.whl"))
    if any(w.is_symlink() for w in wheels) or sorted(map(digest, wheels)) != expected:
        raise ValueError("Expected the exact wheel set from linux-amd64.lock")
    root = sandbox(stage)
    image = Environment(cache / "python")
    populate(root, image.base_layers)
    install(root, files, wheels, image.env)
    candidate = stage / ARCHIVE
    write_archive(image, root, candidate)
    checksum = digest(candidate)
    if target.is_file() and verify and digest(target) != checksum:
        raise ValueError("Saved archive differs from the reproducible build")
    # A fresh mount hides the installation root. Launch the actual exported bytes.
    check_root = stage / "verify"
    check_root.mkdir()
    command(
        "umount",
        root / "tmp",
        root / "dev/shm",
        root / "dev/null",
        root / "dev/urandom",
    )
    command("umount", root)
    command("mount", "-t", "tmpfs", "-o", "nosuid,nodev,size=512m", "tmpfs", check_root)
    layers, metadata = image.verify(candidate, stage)
    populate(check_root, layers)
    app = check_root / "app"
    found = {
        p.relative_to(app).as_posix(): p.read_bytes()
        for p in app.rglob("*")
        if p.is_file()
    }
    if found != files:
        raise ValueError("Unexpected application payload")
    smoke(check_root, metadata)
    if sources() != files:
        raise RuntimeError("Source changed during the build")
    checkfile = target.with_suffix(".gz.sha256")
    check = f"{checksum}  {ARCHIVE}\n"
    if verify:
        if not target.is_file() or checkfile.read_text() != check:
            raise ValueError("Saved archive or checksum is missing or stale")
        print("Archive reproduced byte for byte")
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        sidecar = stage / checkfile.name
        sidecar.write_text(check)
        candidate.replace(target)
        sidecar.replace(checkfile)
    print(check.strip(), target.stat().st_size, "bytes")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", required=True, type=Path)
    p.add_argument("--output", type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--fetch-wheels", action="store_true")
    g.add_argument("--verify", action="store_true")
    args = p.parse_args()
    cache = args.cache.resolve()
    if args.fetch_wheels:
        fetch(cache)
        return
    if not args.output:
        p.error("--output is required for a build or verification")
    if os.geteuid() == 0:
        p.error("Start the build as a normal user")
    with tempfile.TemporaryDirectory(prefix="bend-", dir=cache) as tmp:
        command(
            "unshare",
            "-Urmpnf",
            "--mount-proc",
            sys.executable,
            "-B",
            __file__,
            "--inside",
            str(cache),
            tmp,
            str(args.output.resolve() / ARCHIVE),
            str(int(args.verify)),
        )


if __name__ == "__main__":
    if sys.argv[1:2] == ["--inside"]:
        build(
            Path(sys.argv[2]),
            Path(sys.argv[3]),
            Path(sys.argv[4]),
            bool(int(sys.argv[5])),
        )
    else:
        main()
