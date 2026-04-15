"""
ASR Service - FastAPI Application
Single GPU, Single Process - Simplified Version
"""

import os
import torch

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router as asr_router

app = FastAPI(
    title="ASR Service",
    description="FunASR-based ASR Service",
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


@app.on_event("startup")
async def startup_event():
    """启动时检查 GPU"""
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"[Startup] GPU detected: {gpu_name}, Memory: {gpu_memory:.1f} GB", flush=True)
    else:
        print("[Startup] No GPU detected, using CPU", flush=True)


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
