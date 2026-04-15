"""
FastAPI Routes for ASR Service
"""

import os
import tempfile
import shutil
from typing import Optional

from fastapi import APIRouter, UploadFile, File, HTTPException
from pydantic import BaseModel

from app.asr.service import get_asr_service

router = APIRouter(prefix="/api/v1/asr", tags=["ASR"])


class ASRRequest(BaseModel):
    """ASR 识别请求（通过 URL）"""
    audio_url: str


class SentenceInfo(BaseModel):
    """句子信息"""
    start: int
    end: int
    text: str
    spk: Optional[int] = None


class ASRResponse(BaseModel):
    """ASR 识别响应"""
    success: bool
    message: str
    text: str
    sentences: list


@router.get("/health")
def health_check():
    """健康检查"""
    try:
        service = get_asr_service()
        return {
            "status": "healthy",
            "model_loaded": service.model is not None,
        }
    except Exception as e:
        return {
            "status": "unhealthy",
            "error": str(e),
        }


@router.post("/recognize", response_model=ASRResponse)
async def recognize_audio(file: UploadFile = File(...)):
    """
    通过上传音频文件进行识别

    支持格式: wav, mp3, pcm, m4a, flac 等
    """
    # 检查文件类型
    allowed_extensions = {".wav", ".mp3", ".pcm", ".m4a", ".flac", ".ogg", ".aac"}
    filename = file.filename or "audio"
    ext = os.path.splitext(filename)[1].lower()

    if ext not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {ext}. Supported: {', '.join(allowed_extensions)}"
        )

    # 保存上传的文件到临时目录
    temp_dir = tempfile.mkdtemp(prefix="asr_")
    temp_path = os.path.join(temp_dir, f"audio{ext}")

    try:
        # 写入临时文件
        with open(temp_path, "wb") as f:
            shutil.copyfileobj(file.file, f)

        # 调用 ASR 服务
        service = get_asr_service()
        result = service.recognize(temp_path)

        return ASRResponse(
            success=True,
            message="Recognition completed",
            text=result["text"],
            sentences=result["sentences"],
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Recognition failed: {str(e)}")

    finally:
        # 清理临时文件
        shutil.rmtree(temp_dir, ignore_errors=True)


@router.post("/recognize/path", response_model=ASRResponse)
async def recognize_by_path(audio_path: str):
    """
    通过服务器上的音频文件路径进行识别

    Args:
        audio_path: 服务器上的音频文件绝对路径
    """
    if not os.path.exists(audio_path):
        raise HTTPException(status_code=404, detail=f"File not found: {audio_path}")

    try:
        service = get_asr_service()
        result = service.recognize(audio_path)

        return ASRResponse(
            success=True,
            message="Recognition completed",
            text=result["text"],
            sentences=result["sentences"],
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Recognition failed: {str(e)}")
