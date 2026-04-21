"""
ASR Service - FastAPI Application
Single GPU, Single Process - Simplified Version
"""

import os
import torch

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.asr_routes import router as asr_router
from app.api.tts_routes import router as tts_router
from app.asr.service import get_asr_service
from app.tts.service import get_tts_service, COSYVOICE_AVAILABLE

app = FastAPI(
    title="ASR-TTS Service",
    description="FunASR ASR + CosyVoice2 TTS Service",
    version="1.0.0",
)

# CORS 配置
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 注册路由
app.include_router(asr_router)
app.include_router(tts_router)


@app.on_event("startup")
async def startup_event():
    """启动时检查 GPU 并预加载模型"""
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"[启动] 检测到 GPU: {gpu_name}, 显存: {gpu_memory:.1f} GB", flush=True)
    else:
        print("[启动] 未检测到 GPU，使用 CPU", flush=True)

    print("[启动] 正在加载 ASR 模型到 GPU...", flush=True)
    get_asr_service()
    print("[启动] ASR 模型加载完成!", flush=True)

    if COSYVOICE_AVAILABLE:
        print("[启动] 正在加载 TTS 模型到 GPU...", flush=True)
        get_tts_service()
        print("[启动] TTS 模型加载完成!", flush=True)
    else:
        print("[启动] TTS 模型不可用 (CosyVoice 未安装)", flush=True)

@app.get("/")
def root():
    """根路径"""
    return {"service": "ASR Service", "version": "1.0.0"}


@app.get("/health")
def health():
    """健康检查"""
    return {
        "status": "ok",
        "cuda_available": torch.cuda.is_available(),
    }
