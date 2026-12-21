"""Small deterministic OCI image writer for the pinned BendCast Dockerfile."""

from __future__ import annotations

import gzip
import json
import shutil
import tarfile
from contextlib import contextmanager
from hashlib import sha256
from io import BytesIO
from pathlib import Path

BASE = "139b4d7d7a59d354cc889099e972f4b3e1652b71ee03209024e74c76660d8ac7"
VERSION = "1.0.0"
TAG = f"docker.io/library/bendcast:{VERSION}"
ARCHIVE = f"bendcast-{VERSION}-linux-amd64.tar.gz"
ENV = (
    "PYTHONPATH=/opt/vendor PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HOME=/tmp "
    "OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1"
)
CMD = ["python", "-B", "server.py", "--host", "0.0.0.0", "--port", "50051"]


def normalize(path):
    if path.is_symlink() or path.parent.is_symlink() or not path.is_file():
        raise ValueError(f"Expected a regular file: {path}")
    return path.read_bytes().replace(b"\r\n", b"\n")


def digest(path, compressed=False):
    result = sha256()
    with (gzip.open if compressed else open)(path, "rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            result.update(block)
    return result.hexdigest()


def encode(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf8")


def ref(kind, data):
    checksum = digest(data) if isinstance(data, Path) else sha256(data).hexdigest()
    size = data.stat().st_size if isinstance(data, Path) else len(data)
    return {
        "mediaType": "application/vnd.oci.image." + kind,
        "size": size,
        "digest": "sha256:" + checksum,
    }


def blob_name(desc):
    return "blobs/" + desc["digest"].replace(":", "/")


@contextmanager
def archive(path, level):
    with (
        path.open("wb") as raw,
        gzip.GzipFile("", "wb", level, raw, mtime=0) as stream,
        tarfile.open(fileobj=stream, mode="w|", format=tarfile.GNU_FORMAT) as tar,
    ):
        yield tar


def add(tar, name, data):
    entry = tarfile.TarInfo(name)
    if isinstance(data, Path):
        if data.is_symlink():
            raise ValueError(f"Unexpected application symlink: {name}")
        if data.is_dir():
            entry.mode = 0o755
            entry.type = tarfile.DIRTYPE
            tar.addfile(entry)
            return
        if not data.is_file() or data.suffix == ".pyc":
            raise ValueError(f"Unexpected payload: {name}")
        entry.size = data.stat().st_size
        entry.mode = 0o755 if data.stat().st_mode & 0o111 else 0o644
        with data.open("rb") as content:
            tar.addfile(entry, content)
        return
    entry.size = len(data)
    tar.addfile(entry, BytesIO(data))


class Environment:
    def __init__(self, layout):
        path = layout / "blobs/sha256" / BASE
        if digest(path) != BASE:
            raise ValueError("Check the pinned Linux/AMD64 Python manifest")
        self.base = json.loads(path.read_bytes())

        def blob(desc):
            file = layout / blob_name(desc)
            if (
                file.stat().st_size != desc["size"]
                or "sha256:" + digest(file) != desc["digest"]
            ):
                raise ValueError(f"Corrupt cached layer: {file.name}")
            return file

        self.base_layers = [blob(d) for d in self.base["layers"]]
        self.config = json.loads(blob(self.base["config"]).read_bytes())
        if self.config["os"] != "linux" or self.config["architecture"] != "amd64":
            raise ValueError("Expected Linux/AMD64 base")
        runtime = self.config["config"]
        self.env = dict(item.split("=", 1) for item in runtime["Env"] + ENV.split())
        if self.env["PYTHON_VERSION"] != "3.12.16" or runtime.get("Entrypoint"):
            raise ValueError("Unexpected base runtime")
        runtime.update(
            Env=[f"{k}={v}" for k, v in self.env.items()],
            Cmd=CMD,
            WorkingDir="/app",
            User="10002:10002",
            ExposedPorts={"50051/tcp": {}},
        )
        self.payload = {}

    def verify(self, candidate, stage):
        # Read the Docker and OCI views back from the exact release archive.
        items = {}
        with tarfile.open(candidate, "r|gz") as tar:
            for entry in tar:
                if (
                    not entry.isfile()
                    or entry.name not in self.payload
                    or entry.name in items
                ):
                    raise ValueError(f"Unexpected entry {entry.name}")
                source = self.payload[entry.name]
                with tar.extractfile(entry) as stream:
                    if isinstance(source, Path):
                        path = stage / f"check-{len(items)}.tgz"
                        with path.open("wb") as output:
                            shutil.copyfileobj(stream, output)
                        if "blobs/sha256/" + digest(path) != entry.name:
                            raise ValueError("Layer checksum mismatch")
                        items[entry.name] = path
                    else:
                        data = stream.read()
                        if data != source:
                            raise ValueError("Manifest checksum mismatch")
                        items[entry.name] = data
        if items.keys() != self.payload.keys():
            raise ValueError("Incomplete archive")
        (docker,) = json.loads(items["manifest.json"])
        (index,) = json.loads(items["index.json"])["manifests"]
        oci = json.loads(items[blob_name(index)])
        names = [blob_name(x) for x in oci["layers"]]
        if not (
            docker["RepoTags"] == [TAG]
            and docker["Layers"] == names
            and docker["Config"] == blob_name(oci["config"])
        ):
            raise ValueError("Docker and OCI views differ")
        config = json.loads(items[docker["Config"]])
        layers = [items[name] for name in names]
        if ["sha256:" + digest(p, True) for p in layers] != config["rootfs"][
            "diff_ids"
        ]:
            raise ValueError("Uncompressed layer checksum mismatch")
        print(
            "Verified Docker and OCI manifests. Image ID",
            oci["config"]["digest"],
            flush=True,
        )
        return layers, config["config"]


def write_archive(image, root, output):
    vendor = output.parent / "runtime.tgz"
    with archive(vendor, 6) as tar:
        for folder in (root / "opt/vendor", root / "app"):
            for path in [folder, *sorted(folder.rglob("*"))]:
                add(tar, path.relative_to(root).as_posix(), path)

    image.config["rootfs"]["diff_ids"].append("sha256:" + digest(vendor, True))
    image.config["history"].append(
        {"created_by": "BendCast / locked Linux AMD64 runtime"}
    )
    config = encode(image.config)
    config_ref = ref("config.v1+json", config)
    layers = [*image.base["layers"], ref("layer.v1.tar+gzip", vendor)]
    manifest = encode(
        {
            "schemaVersion": 2,
            "mediaType": "application/vnd.oci.image.manifest.v1+json",
            "config": config_ref,
            "layers": layers,
        }
    )
    manifest_ref = ref("manifest.v1+json", manifest)
    manifest_ref["annotations"] = {
        "io.containerd.image.name": TAG,
        "org.opencontainers.image.ref.name": VERSION,
    }
    docker = {
        "Config": blob_name(config_ref),
        "RepoTags": [TAG],
        "Layers": [blob_name(x) for x in layers],
    }
    image.payload = {
        "oci-layout": encode({"imageLayoutVersion": "1.0.0"}),
        "index.json": encode({"schemaVersion": 2, "manifests": [manifest_ref]}),
        "manifest.json": encode([docker]),
        blob_name(manifest_ref): manifest,
        blob_name(config_ref): config,
        **dict(zip(docker["Layers"], [*image.base_layers, vendor], strict=True)),
    }
    with archive(output, 1) as tar:
        for name, data in image.payload.items():
            add(tar, name, data)
