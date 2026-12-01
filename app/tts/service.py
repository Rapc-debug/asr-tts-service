"""CosyVoice2 text-to-speech service."""

import io
import json
import logging
import os
from dataclasses import dataclass
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path
from time import monotonic

from app.telemetry import cosyvoice_text_filter, measure_stage

logger = logging.getLogger("uvicorn.error.service")
_cosyvoice_spec = find_spec("cosyvoice")
COSYVOICE_AVAILABLE = _cosyvoice_spec is not None
TTS_MODEL_PATH = Path(os.getenv(
    "TTS_MODEL_PATH",
    Path(__file__).resolve().parents[2] / "models" / "CosyVoice2-0.5B",
))
DEFAULT_SPEAKER = "中文女"
TTS_PRELOAD = os.getenv("TTS_PRELOAD", "0").strip().lower() in {"1", "true", "yes", "on"}
INITIALIZATION_RETRY_SECONDS = 15


class TTSUnavailable(RuntimeError):
    pass


@dataclass(frozen=True)
class SpeakerReference:
    name: str
    language: str
    wav: Path
    text: str


@lru_cache(maxsize=1)
def speaker_references() -> dict[str, SpeakerReference]:
    configured = os.getenv("TTS_SPEAKERS_FILE")
    if not configured:
        if _cosyvoice_spec is None or not _cosyvoice_spec.origin:
            return {}
        wav = Path(_cosyvoice_spec.origin).resolve().parents[1] / "asset" / "zero_shot_prompt.wav"
        if not wav.is_file():
            return {}
        return {
            DEFAULT_SPEAKER: SpeakerReference(
                "CosyVoice 示例音色", "中文", wav, "希望你以后能够做的比我还好呦。",
            ),
        }

    config_path = Path(configured).resolve()
    entries = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(entries, dict):
        raise ValueError("音色配置须为以音色 ID 为键的 JSON 对象")
    references = {}
    for speaker, entry in entries.items():
        wav = (config_path.parent / entry["wav"]).resolve()
        prompt = entry["text"].strip()
        if not speaker.strip() or not wav.is_file() or not prompt:
            raise ValueError(f"音色 {speaker!r} 缺少 ID、参考音频或对应文本")
        references[speaker] = SpeakerReference(
            entry.get("name", speaker), entry.get("language", ""), wav, prompt,
        )
    return references


class TTSService:
    def __init__(self):
        import torch

        logging.getLogger().addFilter(cosyvoice_text_filter)
        from cosyvoice.cli.cosyvoice import CosyVoice2

        if not (TTS_MODEL_PATH / "cosyvoice2.yaml").is_file():
            raise FileNotFoundError(f"CosyVoice2 模型配置不存在: {TTS_MODEL_PATH}")
        references = speaker_references()
        if not references:
            raise ValueError("尚未配置可用音色")
        self.model = CosyVoice2(str(TTS_MODEL_PATH), fp16=torch.cuda.is_available())
        for speaker, reference in references.items():
            if not self.model.add_zero_shot_spk(reference.text, str(reference.wav), speaker):
                raise RuntimeError(f"音色注册失败: {speaker}")
        logger.info("CosyVoice2 loaded with %d speakers", len(references))

    def warm_up(self):
        speaker = next(iter(speaker_references()))
        self.synthesize("你好，语音服务正在预热。", speaker, include_audio=False)

    def synthesize(
        self, text: str, speaker: str = DEFAULT_SPEAKER, speed: float = 1.0,
        *, include_audio: bool = True,
    ) -> dict:
        chunks = []
        has_audio = False
        for output in self.model.inference_zero_shot(
            text, "", "", zero_shot_spk_id=speaker, stream=False, speed=speed,
        ):
            chunk = output["tts_speech"]
            if chunk.numel() > 0:
                has_audio = True
                if include_audio:
                    chunks.append(chunk)
        if not has_audio:
            raise RuntimeError("CosyVoice2 did not return audio")
        result = {"text": text, "speaker": speaker, "speed": speed}
        if include_audio:
            import torch
            import torchaudio

            audio = io.BytesIO()
            torchaudio.save(
                audio, torch.cat(chunks, dim=-1), self.model.sample_rate,
                format="wav", encoding="PCM_S", bits_per_sample=16,
            )
            result["audio"] = audio.getvalue()
        return result


_tts_service: TTSService | None = None
_status = "cold"
_retry_at = 0.0


def tts_status() -> str:
    return _status if COSYVOICE_AVAILABLE else "disabled"


def get_tts_service(*, warm_up: bool = False) -> TTSService:
    global _tts_service, _status, _retry_at
    if _tts_service is not None:
        return _tts_service
    if not COSYVOICE_AVAILABLE or monotonic() < _retry_at:
        raise TTSUnavailable("CosyVoice2 is unavailable")

    _status = "loading"
    try:
        with measure_stage("tts_load"):
            service = TTSService()
        if warm_up:
            with measure_stage("tts_warmup"):
                service.warm_up()
    except Exception as exc:
        _retry_at = monotonic() + INITIALIZATION_RETRY_SECONDS
        _status = "failed"
        logger.error("TTS initialization failed: %s", type(exc).__name__)
        raise TTSUnavailable("CosyVoice2 could not be initialized") from exc

    _tts_service = service
    _status = "ready"
    return service
