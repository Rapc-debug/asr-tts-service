"""TTS endpoints."""

import logging
import math

from fastapi import APIRouter, HTTPException, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from app.inference import inference_slot
from app.telemetry import measure_stage
from app.tts.service import (
    COSYVOICE_AVAILABLE, DEFAULT_SPEAKER, speaker_references,
)
from app.worker import ModelFailure, TTSOnCooldown, WorkerTimeout, WorkerUnavailable, worker

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1/tts", tags=["TTS"])
MAX_TEXT_LENGTH = 1000


class TTSRequest(BaseModel):
    text: str
    speaker: str | None = None
    speed: float = 1.0


class TTSResponse(BaseModel):
    success: bool
    message: str
    text: str
    speaker: str
    speed: float


def _references():
    try:
        return speaker_references()
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        logger.exception("TTS speaker configuration is invalid")
        raise HTTPException(status_code=503, detail="TTS 音色配置未就绪") from exc


def _cooldown_response(retry_after: int):
    return HTTPException(
        status_code=503,
        detail="TTS 连续超时，正在冷却",
        headers={"Retry-After": str(retry_after)},
    )


def _synthesize(request: TTSRequest, *, include_audio: bool) -> dict:
    if not COSYVOICE_AVAILABLE:
        raise HTTPException(status_code=503, detail="CosyVoice2 依赖未安装")

    text = request.text.strip()
    if not text or len(text) > MAX_TEXT_LENGTH:
        raise HTTPException(status_code=400, detail=f"文本长度须为 1 到 {MAX_TEXT_LENGTH} 字符")
    if not math.isfinite(request.speed) or not 0.5 <= request.speed <= 2.0:
        raise HTTPException(status_code=400, detail="语速必须在 0.5 到 2.0 之间")

    retry_after = worker.tts_retry_after()
    if retry_after:
        raise _cooldown_response(retry_after)

    references = _references()
    if not references:
        raise HTTPException(status_code=503, detail="尚未配置可用音色")
    default = DEFAULT_SPEAKER if DEFAULT_SPEAKER in references else next(iter(references))
    speaker = default if request.speaker is None else request.speaker
    if speaker not in references:
        raise HTTPException(status_code=400, detail="音色不可用，请查看 /api/v1/tts/speakers")

    with inference_slot():
        try:
            with measure_stage("tts_inference"):
                return worker.call(
                    "tts", text=text, speaker=speaker, speed=request.speed, include_audio=include_audio,
                )
        except WorkerTimeout as exc:
            raise HTTPException(status_code=504, detail="语音合成超时，推理进程正在恢复") from exc
        except TTSOnCooldown as exc:
            raise _cooldown_response(exc.retry_after) from exc
        except WorkerUnavailable as exc:
            raise HTTPException(status_code=503, detail="TTS 模型或推理进程未就绪", headers={"Retry-After": "1"}) from exc
        except ModelFailure as exc:
            raise HTTPException(status_code=500, detail="语音合成失败") from exc


@router.post("/synthesize", response_model=TTSResponse)
def synthesize_speech(request: TTSRequest):
    result = _synthesize(request, include_audio=False)
    return TTSResponse(
        success=True, message="语音合成完成",
        text=result["text"], speaker=result["speaker"], speed=result["speed"],
    )


@router.post("/synthesize/audio")
def synthesize_audio(request: TTSRequest):
    result = _synthesize(request, include_audio=True)
    return Response(
        result["audio"], media_type="audio/wav",
        headers={"Content-Disposition": "attachment; filename=tts_output.wav"},
    )


@router.get("/speakers")
def list_speakers():
    if not COSYVOICE_AVAILABLE:
        return {"speakers": []}
    return {"speakers": [
        {"id": speaker, "name": reference.name, "language": reference.language}
        for speaker, reference in _references().items()
    ]}


@router.get("/ready")
def readiness():
    model = worker.health()
    status = model.tts if model.state == "ready" else model.state
    headers = None
    if not COSYVOICE_AVAILABLE:
        status = "disabled"
    elif model.state == "ready":
        retry_after = worker.tts_retry_after()
        if retry_after:
            status = "cooldown"
            headers = {"Retry-After": str(retry_after)}
    return JSONResponse({"status": status}, status_code=200 if status == "ready" else 503, headers=headers)
