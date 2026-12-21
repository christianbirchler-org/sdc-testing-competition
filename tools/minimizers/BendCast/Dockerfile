# Build with docker build --platform linux/amd64 -t bendcast:1.0.0 .
FROM python:3.12.16-slim-bookworm@sha256:139b4d7d7a59d354cc889099e972f4b3e1652b71ee03209024e74c76660d8ac7
ENV PYTHONPATH=/opt/vendor PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HOME=/tmp \
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
WORKDIR /app
COPY requirements.txt packaging/linux-amd64.lock ./
RUN python -m pip --disable-pip-version-check install --only-binary=:all: --require-hashes \
    --no-cache-dir --no-compile --target /opt/vendor -r linux-amd64.lock \
    && python -m pip --disable-pip-version-check check
COPY LICENSE.md packaging/DEPENDENCIES.md server.py interface_2027.proto interface_2027_pb2.py interface_2027_pb2_grpc.py ./
COPY learner/__init__.py learner/features.py learner/geometry.py learner/survival.py ./learner/
EXPOSE 50051/tcp
USER 10002:10002
CMD ["python", "-B", "server.py", "--host", "0.0.0.0", "--port", "50051"]
