"""TTS endpoints."""

import logging
import math

from fastapi import APIRouter, HTTPException, Response
from pydantic import BaseModel

from app.inference import inference_slot
from app.tts.service import COSYVOICE_AVAILABLE, DEFAULT_SPEAKER, get_tts_service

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


def _get_service():
    try:
        return get_tts_service()
    except Exception as exc:
        logger.exception("TTS initialization failed")
        raise HTTPException(status_code=503, detail="TTS 模型或音色配置未就绪") from exc


def _synthesize(request: TTSRequest) -> dict:
    if not COSYVOICE_AVAILABLE:
        raise HTTPException(status_code=503, detail="CosyVoice2 依赖未安装")

    text = request.text.strip()
    if not text or len(text) > MAX_TEXT_LENGTH:
        raise HTTPException(status_code=400, detail=f"文本长度须为 1 到 {MAX_TEXT_LENGTH} 字符")
    if not math.isfinite(request.speed) or not 0.5 <= request.speed <= 2.0:
        raise HTTPException(status_code=400, detail="语速必须在 0.5 到 2.0 之间")

    with inference_slot():
        service = _get_service()
        if not service.speakers:
            raise HTTPException(status_code=503, detail="尚未配置可用音色")
        default = DEFAULT_SPEAKER if DEFAULT_SPEAKER in service.speakers else next(iter(service.speakers))
        speaker = default if request.speaker is None else request.speaker
        if speaker not in service.speakers:
            raise HTTPException(status_code=400, detail="音色不可用，请查看 /api/v1/tts/speakers")
        try:
            return service.synthesize(text, speaker, request.speed)
        except Exception as exc:
            logger.exception("TTS inference failed")
            raise HTTPException(status_code=500, detail="语音合成失败") from exc


@router.post("/synthesize", response_model=TTSResponse)
def synthesize_speech(request: TTSRequest):
    result = _synthesize(request)
    return TTSResponse(
        success=True, message="语音合成完成",
        text=result["text"], speaker=result["speaker"], speed=result["speed"],
    )


@router.post("/synthesize/audio")
def synthesize_audio(request: TTSRequest):
    result = _synthesize(request)
    return Response(
        result["audio"], media_type="audio/wav",
        headers={"Content-Disposition": "attachment; filename=tts_output.wav"},
    )


@router.get("/speakers")
def list_speakers():
    if not COSYVOICE_AVAILABLE:
        return {"speakers": []}
    with inference_slot():
        return {"speakers": list(_get_service().speakers.values())}
