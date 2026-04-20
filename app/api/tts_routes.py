"""
TTS API Routes
"""

import io
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from app.tts.service import get_tts_service, COSYVOICE_AVAILABLE

router = APIRouter(prefix="/api/v1/tts", tags=["TTS"])


class TTSRequest(BaseModel):
    text: str
    speaker: str = "中文女"
    speed: float = 1.0


class TTSResponse(BaseModel):
    success: bool
    message: str
    text: str
    speaker: str
    speed: float


@router.post("/synthesize")
async def synthesize_speech(request: TTSRequest):
    """
    文本转语音合成

    Args:
        text: 要合成的文本
        speaker: 说话人 (中文女/中文男/日语女/韩语女)
        speed: 语速 (0.5-2.0)
    """
    if not COSYVOICE_AVAILABLE:
        raise HTTPException(
            status_code=503,
            detail="CosyVoice not installed. Please install it first."
        )

    if not request.text:
        raise HTTPException(status_code=400, detail="Text cannot be empty")

    if request.speed < 0.5 or request.speed > 2.0:
        raise HTTPException(
            status_code=400,
            detail="Speed must be between 0.5 and 2.0"
        )

    try:
        service = get_tts_service()
        result = service.synthesize(
            text=request.text,
            speaker=request.speaker,
            speed=request.speed
        )

        return TTSResponse(
            success=True,
            message="Synthesis completed",
            text=result["text"],
            speaker=result["speaker"],
            speed=result["speed"]
        )

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Synthesis failed: {str(e)}"
        )


@router.post("/synthesize/audio")
async def synthesize_audio(request: TTSRequest):
    """
    文本转语音，返回音频文件

    Args:
        text: 要合成的文本
        speaker: 说话人
        speed: 语速
    """
    if not COSYVOICE_AVAILABLE:
        raise HTTPException(
            status_code=503,
            detail="CosyVoice not installed"
        )

    if not request.text:
        raise HTTPException(status_code=400, detail="Text cannot be empty")

    try:
        service = get_tts_service()
        result = service.synthesize(
            text=request.text,
            speaker=request.speaker,
            speed=request.speed
        )

        audio_buffer = io.BytesIO(result["audio"])
        audio_buffer.seek(0)

        return StreamingResponse(
            audio_buffer,
            media_type="audio/wav",
            headers={
                "Content-Disposition": f"attachment; filename=tts_output.wav"
            }
        )

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Synthesis failed: {str(e)}"
        )


@router.get("/speakers")
async def list_speakers():
    """获取可用说话人列表"""
    speakers = [
        {"id": "中文女", "name": "中文女声", "language": "中文"},
        {"id": "中文男", "name": "中文男声", "language": "中文"},
        {"id": "日语女", "name": "日语女声", "language": "日语"},
        {"id": "韩语女", "name": "韩语女声", "language": "韩语"},
    ]
    return {"speakers": speakers}
