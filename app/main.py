"""
ASR Service - FastAPI Application
HTTP API for a supervised single-GPU model process
"""

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.asr_routes import router as asr_router
from app.api.tts_duplex import router as duplex_router
from app.api.tts_routes import router as tts_router
from app.asr.jobs import asr_jobs
from app.request_limits import RequestBodyLimit
from app.telemetry import RequestTelemetry
from app.tts.service import COSYVOICE_AVAILABLE, TTS_PRELOAD
from app.worker import ModelFailure, WorkerTimeout, WorkerUnavailable, worker

ASR_ONLY = os.getenv("ASR_ONLY", "0").strip().lower() in {"1", "true", "on", "yes"}


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        preload = not ASR_ONLY and TTS_PRELOAD and COSYVOICE_AVAILABLE
        await run_in_threadpool(worker.start, preload_on_recovery=preload)
        if preload:
            try:
                await run_in_threadpool(worker.call, "warmup")
            except (ModelFailure, WorkerTimeout, WorkerUnavailable):
                # Optional warmup failures do not abort API startup.
                pass
        await run_in_threadpool(asr_jobs.start)
        yield
    finally:
        try:
            await run_in_threadpool(worker.close)
        finally:
            await run_in_threadpool(asr_jobs.close)

app = FastAPI(
    title="ASR-TTS Service",
    description="FunASR ASR + CosyVoice2 TTS Service",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(RequestBodyLimit)

# CORS 配置
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Request-ID", "X-Audio-Format", "X-Audio-Channels", "X-Audio-Sample-Rate", "Location", "Retry-After"],
)
app.add_middleware(RequestTelemetry)

# 注册路由
app.include_router(asr_router)
if not ASR_ONLY:
    app.include_router(tts_router)
    app.include_router(duplex_router)


@app.get("/")
def root():
    """根路径"""
    return {"service": "ASR Service", "version": "1.0.0"}


@app.get("/health")
def health():
    """健康检查"""
    model = worker.health()
    ready = model.state == "ready"
    return JSONResponse(
        {"status": "ok" if ready else "unavailable",
         "cuda_available": model.cuda_available, "worker_status": model.state,
         "recovery_attempt": model.recovery_attempt},
        status_code=200 if ready else 503,
    )


@app.get("/live")
def liveness():
    """Keep the process live during bounded recovery, then request a restart."""
    model = worker.health()
    live = model.state in ("starting", "ready", "recovering")
    return JSONResponse(
        {"status": "alive" if live else "restart_required", "worker_status": model.state},
        status_code=200 if live else 503,
    )
