# syntax=docker/dockerfile:1
#
# CurveCut, our competition tool.
#
#   Build:  docker build -t curvecut tool                  (or: make docker-build)
#   Run:    docker run --rm --net=host curvecut            (or: make docker-run)
#   Check:  docker run --rm --network none curvecut selfcheck
#   Pull:   docker pull ghcr.io/icar0s/curvecut:<version>  (published by a version tag)
#
# Offline by design. Every dependency is installed at build time and the server
# makes no network calls at run time, because the evaluation VM has no internet.
#
# GPU note: to add CUDA models later, switch the base image to an NVIDIA CUDA
# runtime image (for example nvidia/cuda:<version>-cudnn-runtime-ubuntu24.04,
# pinned by digest), install Python 3.12 in it, bake model weights into the image
# with COPY, and run the container with `--gpus all`. The slim image below has
# no CUDA libraries.

# Pinned by tag *and* digest so every build starts from the same bytes.
FROM python:3.12.16-slim-trixie@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016

LABEL org.opencontainers.image.title="CurveCut" \
      org.opencontainers.image.licenses="GPL-3.0-or-later"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app/src

WORKDIR /app

# Dependencies first, so this layer stays cached until requirements.lock changes.
# --require-hashes: pip refuses any file whose hash differs from the lock.
COPY requirements.lock ./
RUN pip install --require-hashes --no-deps -r requirements.lock

# The GPL asks that the licence travel with the code.
COPY LICENSE.md ./
COPY src ./src
# Precompile as root (the runtime user cannot write here), then add that user.
RUN python -m compileall -q src \
    && useradd --create-home --uid 10001 --shell /usr/sbin/nologin sdc
USER sdc

# Defaults; override with `docker run -e SDC_STRATEGY=never_fails ...`.
# One BLAS thread: the networks' matrix products are small (197 x 64 x 64), and
# threads cost more than they save there (about 10 % faster answers).
ENV SDC_PORT=50051 \
    SDC_STRATEGY=conv_stack \
    SDC_LOG_LEVEL=INFO \
    OPENBLAS_NUM_THREADS=1
EXPOSE 50051

ENTRYPOINT ["python", "-m", "sdc_minimizer"]
CMD ["serve"]
