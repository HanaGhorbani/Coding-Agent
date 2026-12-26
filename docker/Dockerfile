FROM python:3.12-slim

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgl1 \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN python -m pip install --no-cache-dir --upgrade pip

# Install CPU-only PyTorch
RUN pip install --no-cache-dir \
    torch torchvision \
    --index-url https://download.pytorch.org/whl/cpu

# Install YOLO and testing dependencies
RUN pip install --no-cache-dir \
    ultralytics \
    opencv-python-headless \
    pytest

# Download YOLOv8 nano weights at build time
RUN mkdir -p /opt/weights && \
    python -c "import urllib.request; urllib.request.urlretrieve('https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt', '/opt/weights/yolov8n.pt')"

ENV HOME=/tmp
ENV YOLO_CONFIG_DIR=/tmp
ENV TORCH_HOME=/tmp
ENV MPLCONFIGDIR=/tmp
ENV PYTHONDONTWRITEBYTECODE=1

WORKDIR /work
