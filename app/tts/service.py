"""CosyVoice2 text-to-speech service."""

import io
import json
import logging
import os
import re
from collections.abc import Generator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path
from time import monotonic, perf_counter

from app.telemetry import cosyvoice_text_filter, measure_stage
from app.tts.diagnostics import SynthesisCanceled, SynthesisDeadlineExceeded, check_canceled, observe_synthesis, phase
from app.tts.text import spoken_fragments, spoken_text

logger = logging.getLogger("uvicorn.error.service")
_cosyvoice_spec = find_spec("cosyvoice")
COSYVOICE_AVAILABLE = _cosyvoice_spec is not None
TTS_MODEL_PATH = Path(os.getenv(
    "TTS_MODEL_PATH",
    Path(__file__).resolve().parents[2] / "models" / "CosyVoice2-0.5B",
))
DEFAULT_SPEAKER = "中文女"
TTS_PRELOAD = os.getenv("TTS_PRELOAD", "0").strip().lower() in {"1", "true", "yes", "on"}
TTS_WAV_SEGMENTED = os.getenv("TTS_WAV_SEGMENTED", "0").strip().lower() in {"1", "true", "yes", "on"}
TTS_STREAM_FLOW_STEPS = int(os.getenv("TTS_STREAM_FLOW_STEPS", "10"))
if not 6 <= TTS_STREAM_FLOW_STEPS <= 10:
    raise ValueError("TTS_STREAM_FLOW_STEPS must be between 6 and 10")
TTS_DUPLEX_LOW_LATENCY = os.getenv("TTS_DUPLEX_LOW_LATENCY", "0").strip().lower() in {"1", "true", "yes", "on"}
TTS_COMPACT_PROJECTIONS = os.getenv("TTS_COMPACT_PROJECTIONS", "0").strip().lower() in {"1", "true", "yes", "on"}
WAV_SEGMENT_MIN_CHARS = 48
INITIALIZATION_RETRY_SECONDS = 15


class TTSUnavailable(RuntimeError):
    def __init__(self, message, *, retry_at=0.0, attempted=False):
        super().__init__(message)
        self.retry_at = retry_at
        self.attempted = attempted


@contextmanager
def _synthesis_scope(model, progress, *, canceled=None, **options):
    try:
        check_canceled(canceled)
        with observe_synthesis(model, progress, canceled=canceled, **options):
            yield
    except (SynthesisCanceled, SynthesisDeadlineExceeded):
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize(model.device)
        raise


def _wav_phrases(text):
    while len(text) >= WAV_SEGMENT_MIN_CHARS:
        boundaries = [
            mark.end() for mark in re.finditer(r'(?:[。！？；!?;]|(?<!\d)，|，(?!\d))["”’」』]*', text)
            if 18 <= mark.end() <= len(text) - 18
        ]
        if not boundaries:
            break
        split = min(boundaries, key=lambda index: abs(index - 36))
        yield text[:split]
        text = text[split:]
    yield text


@dataclass(frozen=True)
class SpeakerReference:
    name: str
    language: str
    wav: Path
    text: str


def speaker_references() -> dict[str, SpeakerReference]:
    references = _cached_speaker_references()
    if not references:
        _cached_speaker_references.cache_clear()
    return references


def invalidate_speaker_references():
    _cached_speaker_references.cache_clear()


@lru_cache(maxsize=1)
def _cached_speaker_references() -> dict[str, SpeakerReference]:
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


def _store_cuda_projections(model):
    # The pinned CosyVoice2 llm_job runs these linear layers under FP16 autocast.
    # Embeddings, normalization, the shared output head and other models keep their original dtype.
    if not model.fp16 or model.device.type != "cuda" or hasattr(model.llm, "vllm"):
        return
    import torch
    from cosyvoice.llm.llm import Qwen2Encoder
    from transformers import Qwen2ForCausalLM
    from app.tts.loader import CheckpointEncoder

    encoder = getattr(model.llm, "llm", None)
    if type(encoder) in (Qwen2Encoder, CheckpointEncoder) and type(encoder.model) is Qwen2ForCausalLM:
        for module in encoder.model.model.layers.modules():
            if type(module) is torch.nn.Linear and module.weight.dtype == torch.float32:
                module.half()
        torch.cuda.empty_cache()


class TTSService:
    def __init__(self):
        logging.getLogger().addFilter(cosyvoice_text_filter)
        if not (TTS_MODEL_PATH / "cosyvoice2.yaml").is_file():
            raise FileNotFoundError(f"CosyVoice2 模型配置不存在: {TTS_MODEL_PATH}")
        references = speaker_references()
        if not references:
            raise ValueError("尚未配置可用音色")
        from app.tts.loader import load_model
        self.model = load_model(TTS_MODEL_PATH)
        if TTS_COMPACT_PROJECTIONS:
            _store_cuda_projections(self.model.model)
        for speaker, reference in references.items():
            if not self.model.add_zero_shot_spk(reference.text, str(reference.wav), speaker):
                raise RuntimeError(f"音色注册失败: {speaker}")
        logger.info("CosyVoice2 loaded with %d speakers", len(references))

    def warm_up(self, *, progress=None):
        speaker = next(iter(speaker_references()))
        self.synthesize("你好，语音服务正在预热。", speaker, include_audio=False, progress=progress)

    def prepare_wav(self, text: str, *, progress=None) -> list[str]:
        with phase(progress, "tts_prepare"):
            normalized = self.model.frontend.text_normalize(spoken_text(text), split=True)
            segments = [phrase for segment in normalized for phrase in _wav_phrases(segment)]
        if not segments:
            raise RuntimeError("CosyVoice2 did not return text segments")
        return segments

    def stream_pcm(self, text: str | Generator, speaker: str, *, progress=None, canceled=None, deadline=None,
                   input_closed=None, cross_lingual=False):
        import torch

        model = self.model.model
        initial_hop = model.token_hop_len
        fast_duplex = TTS_DUPLEX_LOW_LATENCY and not isinstance(text, str)
        model_text = spoken_text(text) if isinstance(text, str) else spoken_fragments(text)
        if cross_lingual:
            outputs = self.model.inference_cross_lingual(model_text, "", zero_shot_spk_id=speaker, stream=True)
        else:
            outputs = self.model.inference_zero_shot(model_text, "", "", zero_shot_spk_id=speaker, stream=True)
        has_audio = False
        try:
            with (
                _synthesis_scope(model, progress, canceled=canceled, deadline=deadline, input_closed=input_closed,
                                 stream_flow_steps=min(TTS_STREAM_FLOW_STEPS, 8) if fast_duplex else TTS_STREAM_FLOW_STEPS,
                                 duplex_decoder=fast_duplex, duplex_masks=not isinstance(text, str)),
                closing(outputs),
            ):
                for output in outputs:
                    check_canceled(canceled)
                    samples = output["tts_speech"]
                    if samples.numel():
                        has_audio = True
                        with phase(progress, "tts_pcm_encode"):
                            pcm = samples.float().mul(32768).round().clamp(-32768, 32767).to(torch.int16)
                            data = pcm.cpu().numpy().astype("<i2", copy=False).tobytes()
                        yield self.model.sample_rate, data
        finally:
            # The pinned CosyVoice2 implementation grows the token hop in-place while streaming.
            model.token_hop_len = initial_hop
        if not has_audio:
            raise RuntimeError("CosyVoice2 did not return audio")

    def synthesize(
        self, text: str, speaker: str = DEFAULT_SPEAKER, speed: float = 1.0,
        *, include_audio: bool = True, timings: dict[str, float] | None = None, progress=None,
        deadline: float | None = None, prepared: bool = False, canceled=None,
    ) -> dict:
        started = perf_counter()
        chunks = []
        has_audio = False
        input_text = text if prepared else spoken_text(text)
        with (
            _synthesis_scope(self.model.model, progress, deadline=deadline, canceled=canceled),
            closing(self.model.inference_zero_shot(
                input_text, "", "", zero_shot_spk_id=speaker, stream=False, speed=speed, text_frontend=not prepared,
            )) as outputs,
        ):
            for output in outputs:
                check_canceled(canceled)
                chunk = output["tts_speech"]
                if chunk.numel() > 0:
                    has_audio = True
                    if include_audio:
                        chunks.append(chunk)
            check_canceled(canceled)
        if not has_audio:
            raise RuntimeError("CosyVoice2 did not return audio")
        if timings is not None:
            timings["tts_model_generate"] = (perf_counter() - started) * 1000
        result = {"text": text, "speaker": speaker, "speed": speed}
        if include_audio:
            started = perf_counter()
            with phase(progress, "tts_encode_wav"):
                import torch
                import torchaudio

                audio = io.BytesIO()
                waveform = chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=-1)
                chunks.clear()
                torchaudio.save(
                    audio, waveform, self.model.sample_rate,
                    format="wav", encoding="PCM_S", bits_per_sample=16,
                )
                result["audio"] = audio.getvalue()
            if timings is not None:
                timings["tts_wav_encode"] = (perf_counter() - started) * 1000
        return result


_tts_service: TTSService | None = None
_status = "cold"
_retry_at = 0.0


def tts_status() -> str:
    return _status if COSYVOICE_AVAILABLE else "disabled"


def get_tts_service(*, warm_up: bool = False, progress=None) -> TTSService:
    global _tts_service, _status, _retry_at
    if _tts_service is not None:
        return _tts_service
    if not COSYVOICE_AVAILABLE:
        raise TTSUnavailable("CosyVoice2 is unavailable")
    if monotonic() < _retry_at:
        raise TTSUnavailable("TTS initialization is cooling down", retry_at=_retry_at)

    _status = "loading"
    try:
        with measure_stage("tts_load"), phase(progress, "tts_load"):
            service = TTSService()
        if warm_up:
            with measure_stage("tts_warmup"), phase(progress, "tts_warmup"):
                service.warm_up(progress=progress)
    except Exception as exc:
        invalidate_speaker_references()
        _retry_at = monotonic() + INITIALIZATION_RETRY_SECONDS
        _status = "failed"
        logger.error("TTS initialization failed: %s", type(exc).__name__)
        raise TTSUnavailable("CosyVoice2 could not be initialized", retry_at=_retry_at, attempted=True) from exc

    _tts_service = service
    _status = "ready"
    return service
