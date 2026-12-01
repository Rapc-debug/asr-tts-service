"""
ASR Service - FastAPI Application
Single GPU, Single Process - Simplified Version
"""

from contextlib import asynccontextmanager

import torch

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.asr_routes import ASRUploadLimit, router as asr_router
from app.api.tts_routes import router as tts_router
from app.asr.service import get_asr_service


@asynccontextmanager
async def lifespan(app: FastAPI):
    # ASR is required. TTS is loaded on its first request.
    get_asr_service()
    yield

app = FastAPI(
    title="ASR-TTS Service",
    description="FunASR ASR + CosyVoice2 TTS Service",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(ASRUploadLimit)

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
