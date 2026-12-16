# syntax=docker/dockerfile:1.7
# ShelfSense API. Build args:
#   INSTALL_ML=true|false   include torch/transformers/ultralytics (false = stub models only, ~250 MB image)
#   TORCH_INDEX=<url>       e.g. https://download.pytorch.org/whl/cu124 for a CUDA image
ARG PYTHON_VERSION=3.11

FROM python:${PYTHON_VERSION}-slim AS builder
ARG INSTALL_ML=true
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN python -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH
WORKDIR /build
COPY requirements.txt requirements-ml.txt ./
RUN pip install -r requirements.txt
RUN if [ "$INSTALL_ML" = "true" ]; then \
      pip install torch torchvision --index-url "$TORCH_INDEX" && \
      pip install -r requirements-ml.txt opencv-python-headless && \
      pip uninstall -y opencv-python || true; \
    fi

FROM python:${PYTHON_VERSION}-slim AS runtime
ARG INSTALL_ML=true
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 curl tini \
 && rm -rf /var/lib/apt/lists/* \
 && useradd --create-home --uid 10001 app
COPY --from=builder /opt/venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/home/app/.cache/huggingface \
    YOLO_CONFIG_DIR=/home/app/.config/ultralytics \
    SHELFSENSE_MEDIA_DIR=/data/media \
    SHELFSENSE_MODEL_BACKEND=hf
WORKDIR /app
COPY --chown=app:app . .
RUN mkdir -p /data/media /models /home/app/.cache/huggingface && chown -R app:app /data /models /home/app/.cache
USER app
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=120s --retries=5 \
  CMD curl -fsS http://localhost:8000/healthz || exit 1
ENTRYPOINT ["/usr/bin/tini", "--", "/app/docker-entrypoint.sh"]
