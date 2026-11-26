# bookpage-unwrap-mlops: sube datasets a MLflow y entrena + evalúa + registra (mlops/pipeline.py).
# Lánzala con mlops/docker_run.sh, que pone los montajes (teacher, runs/) y la red.
FROM python:3.10-slim
RUN apt-get update && apt-get install -y --no-install-recommends git libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt requirements-eval.txt ./
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir torch==2.5.1+cu121 torchvision==0.20.1+cu121 \
    --extra-index-url https://download.pytorch.org/whl/cu121 \
    && pip install --no-cache-dir -r requirements.txt -r requirements-eval.txt \
    && pip install --no-cache-dir --no-deps craft-text-detector==0.4.3
COPY . .
ARG GIT_COMMIT=""
ENV GIT_COMMIT=$GIT_COMMIT PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=4 YOLO_CONFIG_DIR=/tmp/Ultralytics
ENTRYPOINT ["python", "mlops/pipeline.py"]
