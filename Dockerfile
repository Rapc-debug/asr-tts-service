FROM nvidia/cuda:11.8.0-cudnn8-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV CUDA=11.8

# 安装 Python 3.10 和基础工具
RUN apt-get update && apt-get install -y \
    python3.10 \
    python3-pip \
    ffmpeg \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

# 预装 PyTorch CUDA 11.8
RUN pip3 install torch==2.0.0 torchvision==0.15.0 --index-url https://download.pytorch.org/whl/cu118

# 复制依赖文件并安装
COPY requirements.txt /app/
WORKDIR /app
RUN pip3 install -r requirements.txt --no-cache-dir

# 复制应用代码
COPY app/ /app/app/
RUN mkdir -p /app/models /app/audio

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
