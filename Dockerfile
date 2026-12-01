FROM nvidia/cuda:11.8.0-cudnn8-runtime-ubuntu22.04@sha256:85fb7ac694079fff1061a0140fd5b5a641997880e12112d92589c3bbb1e8b7ca

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# Python 3.10 is the Ubuntu 22.04 default.
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    python3.10 \
    python3-pip \
    ffmpeg \
    libsndfile1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN python3.10 -m pip install --index-url https://download.pytorch.org/whl/cu118 \
        'torch==2.2.0+cu118' 'torchaudio==2.2.0+cu118' \
    && python3.10 -m pip install -r requirements.txt \
    && python3.10 -m pip check
COPY app/ app/

EXPOSE 8081
HEALTHCHECK --interval=15s --timeout=3s --start-period=195s \
    CMD curl --fail --silent http://127.0.0.1:8081/health || exit 1

CMD ["python3.10", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8081", "--workers", "1", "--no-access-log"]
