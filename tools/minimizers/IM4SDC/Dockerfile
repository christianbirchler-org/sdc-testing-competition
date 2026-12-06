FROM python:3.13-slim

WORKDIR /app

# 安装编译/科学计算最小系统依赖并清理缓存
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    OMP_WAIT_POLICY=PASSIVE \
    GOMP_SPINCOUNT=0

COPY . .

# 构建期使用容器内精确版本的 grpcio-tools 重新生成 gRPC 存根，确保运行时完全离线且版本一致
RUN python -m grpc_tools.protoc \
    -I. \
    --python_out=. \
    --pyi_out=. \
    --grpc_python_out=. \
    interface_2027.proto

EXPOSE 50051

ENTRYPOINT ["python", "main.py"]
