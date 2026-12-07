# OralCare inference service: CPU-only image for Google Cloud Run (asia-south1).
# Python 3.13.16 as in the OC-3 trial; torch 2.14.1 (CPU build of the trial's version).
FROM python:3.13.16-slim-bookworm@sha256:73aa5faee130c60da030e105ec971ccf57473fbd22ce73bd6fc9ba99a40b838d

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    YOLO_OFFLINE=1 \
    YOLO_VERBOSE=False \
    YOLO_CONFIG_DIR=/opt/ultralytics-config \
    OC_WEIGHTS_PATH=/opt/weights/yolov8x_AlphaDent_4_classes_960px.pt

WORKDIR /srv

# 1. Python packages (CPU torch from the PyTorch index, everything else locked).
COPY requirements.txt .
RUN pip install --no-deps --index-url https://download.pytorch.org/whl/cpu \
        torch==2.14.1+cpu torchvision==0.29.2+cpu \
 && pip install --no-deps -r requirements.txt

# 2. Weights: downloaded and MD5-checked here, never committed to the repository.
ARG WEIGHTS_URL=https://github.com/ZFTurbo/AlphaDent/releases/download/v1.0/yolov8x_AlphaDent_4_classes_960px.pt
ARG WEIGHTS_MD5=aa62bd20dba8aa8818d0a666e77d7b25
COPY docker/fetch_weights.py /tmp/fetch_weights.py
RUN python /tmp/fetch_weights.py "$WEIGHTS_URL" "$WEIGHTS_MD5" "$OC_WEIGHTS_PATH" \
 && rm /tmp/fetch_weights.py

# 3. Service code and licence files.
COPY app/ app/
COPY LICENSE NOTICE README.md ./

# 4. Build-time self-check: the build fails unless the weights MD5 matches the
#    service's own constant, the class map is right, and one inference runs.
#    Also writes the Ultralytics settings with analytics off.
RUN mkdir -p "$YOLO_CONFIG_DIR" \
 && python -c "from app import config; assert config.WEIGHTS_MD5 == '$WEIGHTS_MD5', 'MD5 constant differs'" \
 && python -c "from app.model import AlphaDentModel; from app import config; m = AlphaDentModel(config.weights_path()); print(m.runtime, m.class_names)" \
 && find /srv -name __pycache__ -prune -exec rm -rf {} +

RUN useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin app \
 && chown -R app /opt/ultralytics-config
USER app

EXPOSE 8080
# One worker: one model in memory, one inference at a time (Cloud Run concurrency 1).
# No access log: request lines are not needed and Cloud Run keeps its own request log.
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8080} --workers 1 --no-access-log --no-server-header --log-level warning --timeout-graceful-shutdown 10"]
