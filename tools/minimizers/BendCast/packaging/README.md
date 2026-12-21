# BendCast Linux AMD64 release

## Run the prebuilt image

Put the two release files in the same directory. [Docker image load](https://docs.docker.com/reference/cli/docker/image/load/) accepts the compressed archive directly.

~~~sh
sha256sum -c bendcast-1.0.0-linux-amd64.tar.gz.sha256
docker image load --input bendcast-1.0.0-linux-amd64.tar.gz
docker run --rm --read-only --tmpfs /tmp:rw,noexec,nosuid,size=64m \
  -p 127.0.0.1:50051:50051 bendcast:1.0.0
~~~

The process runs as UID and GID 10002. It listens on port 50051 inside the container. The command publishes the evaluator interface on the local host only. No model downloads, GPU access, dataset files or external network access are needed at runtime. Provide your initialization examples over gRPC.

Use the official [competition evaluator](https://github.com/christianbirchler-org/sdc-testing-competition/tree/main/tools/minimizers/tool_evaluator) to check connectivity. From its directory, with its own requirements installed, run this command in another shell.

~~~sh
python main.py --tool-uri 127.0.0.1:50051 name
~~~

The expected name is `BendCast`.

## Standard Docker build

From the tool directory, run the following command. A cold build needs access to Docker Hub and PyPI. The [Dockerfile](../Dockerfile) uses a pinned CPython image and [hash-locked binary wheels](linux-amd64.lock). See [dependency provenance](DEPENDENCIES.md).

~~~sh
docker build --platform linux/amd64 -t bendcast:1.0.0 .
~~~

## Reproducing the archive without a Docker daemon

The release exporter mirrors this particular Dockerfile. It normalizes line endings and tar metadata, fixes layer order and writes both Docker and OCI manifests. A normal Docker build uses its own history and layer boundaries, so its image ID can differ.

Use Linux x86-64 or WSL2 as an ordinary user. The reference export uses Ubuntu 24.04, Python 3.12, GNU tar, util-linux, iproute2 and unprivileged user namespaces. Keep both working directories on one filesystem. Download the base once with [regctl](https://github.com/regclient/regclient/releases/tag/v0.12.0) and cache the five wheels.

~~~sh
cache="$PWD/build/cache"
output="$PWD/dist"
mkdir -p "$cache" "$output"
(
  cd "$cache"
  regctl image copy \
    docker.io/library/python@sha256:139b4d7d7a59d354cc889099e972f4b3e1652b71ee03209024e74c76660d8ac7 \
    ocidir://python:base
)
python3 -B packaging/build.py --cache "$cache" --fetch-wheels
~~~

Both commands below run offline. The second rebuilds the archive and requires it to match the existing file and checksum byte for byte. For that comparison use the same exporter, Python version, zlib version and source revision.

~~~sh
python3 -B packaging/build.py --cache "$cache" --output "$output"
python3 -B packaging/build.py --cache "$cache" --output "$output" --verify
~~~

The exporter checks the base, wheel digests, both manifests, every compressed and uncompressed layer and the application file list. It extracts the export into a fresh temporary filesystem, remounts the root read-only and starts the image command with only loopback networking in a private namespace. The [smoke test](smoke.py) checks native library imports and exercises the three RPCs, including 48 synthetic training examples, repeated predictions, a changed ID and rejected reinitialization. This checks protocol behavior and packaging. It does not measure competition accuracy.
