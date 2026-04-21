"""
CosyVoice2 TTS Service
"""

import os
import json
import time
from typing import Optional, Dict, Any

import torch

try:
    from cosyvoice.cli.cosyvoice_cli import CosyVoice2
    COSYVOICE_AVAILABLE = True
except ImportError:
    COSYVOICE_AVAILABLE = False
    print("[TTS] 警告: CosyVoice 未安装")

TTS_MODEL_PATH = os.getenv(
    "TTS_MODEL_PATH",
    "/app/models/CosyVoice2-0.5B"
)

TTSFRD_PATH = os.getenv(
    "TTSFRD_PATH",
    "/app/models/CosyVoice-ttsfrd"
)

DEFAULT_SPEAKER = "中文女"


class TTSService:
    """CosyVoice2 TTS 服务"""

    def __init__(self, device: str = "cuda:0"):
        self.device = device
        self.model = None
        self._load_model()

    def _load_model(self):
        """加载 CosyVoice2 模型"""
        if not COSYVOICE_AVAILABLE:
            print("[TTS] CosyVoice 不可用，请先安装")
            return

        print(f"[TTS] 正在加载 CosyVoice2 模型到 {self.device}...", flush=True)

        if os.path.exists(TTSFRD_PATH):
            self.model = CosyVoice2(TTS_MODEL_PATH, device=self.device, ttsfrd_config=TTSFRD_PATH)
            print(f"[TTS] 已加载 ttsfrd: {TTSFRD_PATH}", flush=True)
        else:
            self.model = CosyVoice2(TTS_MODEL_PATH, device=self.device)
            print("[TTS] 未找到 ttsfrd，使用默认文本规范化", flush=True)

        print("[TTS] CosyVoice2 模型加载完成.", flush=True)

    def synthesize(self, text: str, speaker: str = DEFAULT_SPEAKER,
                   speed: float = 1.0) -> Dict[str, Any]:
        """
        合成语音

        Args:
            text: 要合成的文本
            speaker: 说话人名称
            speed: 语速

        Returns:
            dict: 包含音频数据的信息
        """
        if self.model is None:
            raise RuntimeError("TTS model not loaded")

        output_path = f"/tmp/tts_output_{int(time.time())}.wav"

        self.model.inference_one_speaker(
            text,
            output_path,
            speaker=speaker,
            speed=speed
        )

        with open(output_path, 'rb') as f:
            audio_data = f.read()

        os.remove(output_path)

        return {
            "audio": audio_data,
            "text": text,
            "speaker": speaker,
            "speed": speed
        }


_tts_service: Optional[TTSService] = None


def get_tts_service() -> TTSService:
    """获取或创建 TTS 服务单例"""
    global _tts_service
    if _tts_service is None:
        _tts_service = TTSService()
    return _tts_service
