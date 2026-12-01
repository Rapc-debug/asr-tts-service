"""ASR endpoints and audio input limits."""

import logging
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated, Literal

import numpy as np
from fastapi import APIRouter, File, HTTPException, Query, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from app.inference import inference_slot
from app.request_limits import MAX_AUDIO_BYTES
from app.telemetry import measure_stage
from app.worker import ModelFailure, WorkerTimeout, WorkerUnavailable, worker

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1/asr", tags=["ASR"])

AUDIO_DIR = Path(os.getenv("ASR_AUDIO_DIR", Path(__file__).resolve().parents[2] / "audio")).resolve()
MAX_AUDIO_SECONDS = int(os.getenv("ASR_MAX_AUDIO_SECONDS", 300))
SAMPLE_RATE = 16000
AUDIO_FORMATS = {
    ".wav": "wav",
    ".mp3": "mp3",
    ".pcm": "s16le",
    ".m4a": "mov",
    ".flac": "flac",
    ".ogg": "ogg",
    ".aac": "aac",
    ".webm": "matroska",
}


class DiarizationSummary(BaseModel):
    requested_speakers: int
    observed_speakers: int
    status: Literal["matched", "count_mismatch"]


class ASRResponse(BaseModel):
    success: bool
    message: str
    text: str
    sentences: list
    diarization: DiarizationSummary | None = None


SpeakerCount = Annotated[int | None, Query(ge=1, le=15)]


@router.get("/health")
def health_check():
    ready = worker.health().state == "ready"
    return JSONResponse(
        {"status": "healthy" if ready else "unhealthy", "model_loaded": ready},
        status_code=200 if ready else 503,
    )


def _audio_format(suffix: str) -> str:
    audio_format = AUDIO_FORMATS.get(suffix)
    if audio_format is None:
        raise HTTPException(status_code=400, detail=f"不支持的文件类型: {suffix}")
    return audio_format


def _check_asr(speaker_count: int | None):
    model = worker.health()
    if model.state != "ready":
        raise HTTPException(status_code=503, detail="推理进程未就绪", headers={"Retry-After": "1"})
    if speaker_count is not None and not model.diarization:
        raise HTTPException(status_code=400, detail="speaker_count 需要启用说话人分离")


def _recognize(path: Path, audio_format: str, speaker_count: int | None) -> ASRResponse:
    input_options = ["-ar", str(SAMPLE_RATE), "-ac", "1"] if audio_format == "s16le" else []
    try:
        with measure_stage("asr_decode"):
            decoded = subprocess.run(
                [
                    "ffmpeg", "-nostdin", "-v", "error", "-protocol_whitelist", "file,pipe",
                    "-f", audio_format, *input_options, "-i", str(path), "-map", "0:a:0",
                    "-t", str(MAX_AUDIO_SECONDS + 0.05), "-ar", str(SAMPLE_RATE),
                    "-ac", "1", "-f", "s16le", "pipe:1",
                ],
                capture_output=True, check=True, timeout=30,
            ).stdout
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        raise HTTPException(status_code=400, detail="无法解码音频或解码超时") from exc
    except FileNotFoundError as exc:
        logger.exception("FFmpeg executable missing")
        raise HTTPException(status_code=503, detail="音频解码依赖未就绪") from exc

    if not decoded:
        raise HTTPException(status_code=400, detail="音频为空")
    if len(decoded) > MAX_AUDIO_SECONDS * SAMPLE_RATE * 2:
        raise HTTPException(status_code=413, detail=f"音频不得超过 {MAX_AUDIO_SECONDS} 秒")

    samples = np.frombuffer(decoded, dtype="<i2").astype(np.float32) / 32768.0
    try:
        with measure_stage("asr_inference"):
            result = worker.call("asr", audio_path=samples, speaker_count=speaker_count)
    except WorkerTimeout as exc:
        raise HTTPException(status_code=504, detail="语音识别超时，推理进程正在恢复") from exc
    except WorkerUnavailable as exc:
        raise HTTPException(status_code=503, detail="推理进程未就绪", headers={"Retry-After": "1"}) from exc
    except ModelFailure as exc:
        raise HTTPException(status_code=500, detail="语音识别失败") from exc
    return ASRResponse(success=True, message="语音识别完成", **result)


@router.post("/recognize", response_model=ASRResponse, response_model_exclude_none=True)
def recognize_audio(file: UploadFile = File(...), speaker_count: SpeakerCount = None):
    suffix = Path(file.filename or "").suffix.lower()
    audio_format = _audio_format(suffix)
    if file.size is not None and file.size > MAX_AUDIO_BYTES:
        raise HTTPException(status_code=413, detail=f"上传文件不得超过 {MAX_AUDIO_BYTES} 字节")

    with inference_slot(), TemporaryDirectory(prefix="asr_") as directory:
        _check_asr(speaker_count)
        path = Path(directory) / f"audio{suffix}"
        remaining = MAX_AUDIO_BYTES
        with path.open("wb") as target:
            while chunk := file.file.read(min(64 * 1024, remaining + 1)):
                remaining -= len(chunk)
                if remaining < 0:
                    raise HTTPException(status_code=413, detail=f"上传文件不得超过 {MAX_AUDIO_BYTES} 字节")
                target.write(chunk)
        return _recognize(path, audio_format, speaker_count)


@router.post("/recognize/path", response_model=ASRResponse, response_model_exclude_none=True)
def recognize_by_path(audio_path: str, speaker_count: SpeakerCount = None):
    """Recognize an audio file under the configured audio directory."""
    try:
        path = (AUDIO_DIR / audio_path).resolve()
    except (OSError, RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail="音频路径无效") from exc
    if not path.is_relative_to(AUDIO_DIR):
        raise HTTPException(status_code=403, detail="只允许访问配置的音频目录")
    if not path.is_file():
        raise HTTPException(status_code=404, detail="音频文件不存在")
    audio_format = _audio_format(path.suffix.lower())
    if path.stat().st_size > MAX_AUDIO_BYTES:
        raise HTTPException(status_code=413, detail=f"音频文件不得超过 {MAX_AUDIO_BYTES} 字节")

    with inference_slot():
        _check_asr(speaker_count)
        return _recognize(path, audio_format, speaker_count)
