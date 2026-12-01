"""CosyVoice2 text-to-speech service."""

import io
import json
import logging
import os
from pathlib import Path

import torch
import torchaudio

try:
    import cosyvoice
    from cosyvoice.cli.cosyvoice import CosyVoice2
except ImportError:
    CosyVoice2 = None

logger = logging.getLogger(__name__)
COSYVOICE_AVAILABLE = CosyVoice2 is not None
TTS_MODEL_PATH = Path(os.getenv(
    "TTS_MODEL_PATH",
    Path(__file__).resolve().parents[2] / "models" / "CosyVoice2-0.5B",
))
DEFAULT_SPEAKER = "中文女"


class TTSService:
    def __init__(self):
        if CosyVoice2 is None:
            raise RuntimeError("CosyVoice2 is unavailable")
        if not (TTS_MODEL_PATH / "cosyvoice2.yaml").is_file():
            raise FileNotFoundError(f"CosyVoice2 模型配置不存在: {TTS_MODEL_PATH}")
        self.model = CosyVoice2(str(TTS_MODEL_PATH), fp16=torch.cuda.is_available())
        self.speakers = self._register_speakers()

    def _register_speakers(self) -> dict:
        configured = os.getenv("TTS_SPEAKERS_FILE")
        if configured:
            config_path = Path(configured).resolve()
            entries = json.loads(config_path.read_text(encoding="utf-8"))
            root = config_path.parent
        else:
            root = Path(cosyvoice.__file__).resolve().parents[1] / "asset"
            entries = {
                DEFAULT_SPEAKER: {
                    "name": "CosyVoice 示例音色",
                    "language": "中文",
                    "wav": "zero_shot_prompt.wav",
                    "text": "希望你以后能够做的比我还好呦。",
                }
            } if (root / "zero_shot_prompt.wav").is_file() else {}

        speakers = {}
        for speaker, entry in entries.items():
            wav = (root / entry["wav"]).resolve()
            prompt = entry["text"].strip()
            if not wav.is_file() or not prompt:
                raise ValueError(f"音色 {speaker} 缺少参考音频或对应文本")
            if not self.model.add_zero_shot_spk(prompt, str(wav), speaker):
                raise RuntimeError(f"音色注册失败: {speaker}")
            speakers[speaker] = {
                "id": speaker,
                "name": entry.get("name", speaker),
                "language": entry.get("language", ""),
            }
        logger.info("CosyVoice2 loaded with %d speakers", len(speakers))
        return speakers

    def synthesize(self, text: str, speaker: str = DEFAULT_SPEAKER, speed: float = 1.0) -> dict:
        chunks = [
            chunk["tts_speech"] for chunk in self.model.inference_zero_shot(
                text, "", "", zero_shot_spk_id=speaker, stream=False, speed=speed,
            )
        ]
        if not chunks:
            raise RuntimeError("CosyVoice2 did not return audio")
        audio = io.BytesIO()
        torchaudio.save(
            audio, torch.cat(chunks, dim=-1), self.model.sample_rate,
            format="wav", encoding="PCM_S", bits_per_sample=16,
        )
        return {"audio": audio.getvalue(), "text": text, "speaker": speaker, "speed": speed}


_tts_service: TTSService | None = None


def get_tts_service() -> TTSService:
    global _tts_service
    if _tts_service is None:
        _tts_service = TTSService()
    return _tts_service
