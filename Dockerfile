# Base image pinned by manifest-list digest (multi-arch; update policy in README).
FROM python:3.11-slim@sha256:61e01f72680f86a5279ad510818ab7b2ee9f049822589d4e34e33e044360356c

WORKDIR /app

# System dependencies: PyMuPDF build tools, LibreOffice (DOCX normalization),
# Tesseract with Russian/English data (page-selective OCR), Poppler (PDF rendering)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    libreoffice-writer \
    tesseract-ocr \
    tesseract-ocr-rus \
    tesseract-ocr-eng \
    poppler-utils \
    && rm -rf /var/lib/apt/lists/*

# Install the reviewed complete runtime lock (as root, into system
# site-packages). The lock carries the standard PyPI torch build with its
# CUDA runtime wheels (nvidia-*); the stack runs DEVICE=cpu by default and
# those wheels simply go unused (see README §GPU). Generous timeout/retries:
# multi-hundred-MB wheels must survive a slow mirror, not fail the build.
COPY requirements-lock.txt .
RUN pip install --no-cache-dir --timeout 120 --retries 10 -r requirements-lock.txt

# Copy application code
COPY . .

# Non-root runtime: one shared image for API and worker. Cache/upload dirs
# are created and owned by the runtime user so fresh named volumes inherit
# writable ownership.
RUN useradd --uid 10001 --create-home --shell /usr/sbin/nologin app \
    && mkdir -p /app/uploads /home/app/.cache/huggingface /home/app/.cache/fastembed \
    && chown -R app:app /app /home/app/.cache

ENV HF_HOME=/home/app/.cache/huggingface

USER app

# Default command: run FastAPI
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--log-level", "info"]
