# uvicorn app.main:app --host 0.0.0.0 --port 8081 
# 启动指令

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
    curl \
    && rm -rf /var/lib/apt/lists/*

# 设置 Python 别名
RUN ln -sf /usr/bin/python3.10 /usr/bin/python && \
    ln -sf /usr/bin/pip3 /usr/bin/pip

# 创建应用目录
WORKDIR /app
RUN mkdir -p /app/models /app/audio

# 复制应用代码（不安装依赖）
COPY requirements.txt /app/
COPY app/ /app/app/

EXPOSE 8081

# 保持容器运行
CMD ["tail", "-f", "/dev/null"]