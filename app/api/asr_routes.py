"""ASR endpoints and audio input limits."""

import logging
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from starlette.types import ASGIApp, Receive, Scope, Send

from app.asr.service import get_asr_service
from app.inference import inference_slot

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1/asr", tags=["ASR"])

AUDIO_DIR = Path(os.getenv("ASR_AUDIO_DIR", Path(__file__).resolve().parents[2] / "audio")).resolve()
MAX_AUDIO_BYTES = int(os.getenv("ASR_MAX_AUDIO_BYTES", 25 * 1024 * 1024))
MAX_AUDIO_SECONDS = int(os.getenv("ASR_MAX_AUDIO_SECONDS", 300))
MAX_UPLOAD_BODY_BYTES = MAX_AUDIO_BYTES + 64 * 1024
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


class ASRUploadLimit:
    """Bound request bytes before the multipart parser can spool an upload."""

    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send):
        if (
            scope["type"] != "http"
            or scope["method"] != "POST"
            or scope["path"].rstrip("/") != "/api/v1/asr/recognize"
        ):
            await self.app(scope, receive, send)
            return

        detail = f"上传文件不得超过 {MAX_AUDIO_BYTES} 字节"
        for key, value in scope["headers"]:
            if key == b"content-length" and value.isdigit() and int(value) > MAX_UPLOAD_BODY_BYTES:
                await JSONResponse({"detail": detail}, status_code=413)(scope, receive, send)
                return

        received = 0

        async def limited_receive():
            nonlocal received
            message = await receive()
            received += len(message.get("body", b""))
            if received > MAX_UPLOAD_BODY_BYTES:
                raise HTTPException(status_code=413, detail=detail)
            return message

        await self.app(scope, limited_receive, send)


class ASRResponse(BaseModel):
    success: bool
    message: str
    text: str
    sentences: list


@router.get("/health")
def health_check():
    return {"status": "healthy", "model_loaded": get_asr_service().model is not None}


def _audio_format(suffix: str) -> str:
    audio_format = AUDIO_FORMATS.get(suffix)
    if audio_format is None:
        raise HTTPException(status_code=400, detail=f"不支持的文件类型: {suffix}")
    return audio_format


def _recognize(path: Path, audio_format: str) -> ASRResponse:
    input_options = ["-ar", str(SAMPLE_RATE), "-ac", "1"] if audio_format == "s16le" else []
    try:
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
        result = get_asr_service().recognize(samples)
    except Exception as exc:
        logger.exception("ASR inference failed")
        raise HTTPException(status_code=500, detail="语音识别失败") from exc
    return ASRResponse(success=True, message="语音识别完成", **result)


@router.post("/recognize", response_model=ASRResponse)
def recognize_audio(file: UploadFile = File(...)):
    suffix = Path(file.filename or "").suffix.lower()
    audio_format = _audio_format(suffix)
    if file.size is not None and file.size > MAX_AUDIO_BYTES:
        raise HTTPException(status_code=413, detail=f"上传文件不得超过 {MAX_AUDIO_BYTES} 字节")

    with inference_slot(), TemporaryDirectory(prefix="asr_") as directory:
        path = Path(directory) / f"audio{suffix}"
        remaining = MAX_AUDIO_BYTES
        with path.open("wb") as target:
            while chunk := file.file.read(min(64 * 1024, remaining + 1)):
                remaining -= len(chunk)
                if remaining < 0:
                    raise HTTPException(status_code=413, detail=f"上传文件不得超过 {MAX_AUDIO_BYTES} 字节")
                target.write(chunk)
        return _recognize(path, audio_format)


@router.post("/recognize/path", response_model=ASRResponse)
def recognize_by_path(audio_path: str):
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
        return _recognize(path, audio_format)
