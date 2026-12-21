# ── Backend Dockerfile ────────────────────────────────────────────────────
# CPU build (default). For GPU, swap the FROM line with:
#   FROM nvidia/cuda:12.1.0-cudnn8-runtime-ubuntu22.04
# and ensure NVIDIA Container Toolkit is installed on the host.

FROM python:3.12-slim

# System deps for OpenCV + PyMuPDF
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 libsm6 libxext6 libxrender-dev libgl1-mesa-glx \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy and install Python dependencies first (layer cache)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    && pip install --no-cache-dir httpx slowapi python-dotenv pymupdf

# Copy source
COPY backend/ ./backend/
COPY models/ ./models/

# Checkpoints are mounted as a volume at runtime (too large to bake in)
# docker-compose.yml mounts ../checkpoints_advanced:/app/checkpoints_advanced

ENV PYTHONUNBUFFERED=1

EXPOSE 8000

CMD ["python", "backend/main.py"]
