"""TTS endpoints."""

import io
import logging
import math
import os
import wave
from contextlib import ExitStack, closing, contextmanager
from queue import Queue
from threading import Event
from time import monotonic, perf_counter

from anyio import (
    BrokenResourceError, ClosedResourceError, EndOfStream, WouldBlock,
    create_memory_object_stream, create_task_group, fail_after, from_thread,
)
from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from app.api.disconnect import check_client, run_until_disconnect
from app.inference import inference_slot
from app.telemetry import measure_stage, record_duration, record_stage
from app.tts.service import (
    COSYVOICE_AVAILABLE, DEFAULT_SPEAKER, TTS_WAV_SEGMENTED, WAV_SEGMENT_MIN_CHARS, speaker_references,
)
from app.worker import (
    ModelFailure, TTSInitializationUnavailable, TTSOnCooldown, WorkerRequestCanceled, WorkerRequestTimeout,
    WorkerTimeout, WorkerUnavailable, worker,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1/tts", tags=["TTS"])
MAX_TEXT_LENGTH = 1000
STREAM_WRITE_SECONDS = float(os.getenv("TTS_STREAM_WRITE_SECONDS", "10"))
STREAM_BUFFER_CHUNKS = 8
if not math.isfinite(STREAM_WRITE_SECONDS) or STREAM_WRITE_SECONDS <= 0:
    raise ValueError("TTS_STREAM_WRITE_SECONDS must be finite and positive")


class StreamDeliveryError(RuntimeError):
    pass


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


def _initialization_unavailable(retry_at):
    return HTTPException(status_code=503, detail="TTS 模型初始化未就绪",
                         headers={"Retry-After": str(max(1, math.ceil(retry_at - monotonic())))})


def _validate_request(request: TTSRequest) -> tuple[str, str]:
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
    model = worker.health()
    if model.tts == "failed" and model.initialization_retry_at > monotonic():
        raise _initialization_unavailable(model.initialization_retry_at)

    references = _references()
    if not references:
        raise HTTPException(status_code=503, detail="尚未配置可用音色")
    default = DEFAULT_SPEAKER if DEFAULT_SPEAKER in references else next(iter(references))
    speaker = default if request.speaker is None else request.speaker
    if speaker not in references:
        raise HTTPException(status_code=400, detail="音色不可用，请查看 /api/v1/tts/speakers")
    return text, speaker


@contextmanager
def _tts_errors():
    try:
        yield
    except WorkerRequestCanceled as exc:
        raise HTTPException(status_code=499, detail="客户端已断开") from exc
    except WorkerRequestTimeout as exc:
        raise HTTPException(status_code=504, detail="语音合成超时，请缩短文本后重试") from exc
    except WorkerTimeout as exc:
        raise HTTPException(status_code=504, detail="语音合成超时，推理进程正在恢复") from exc
    except TTSOnCooldown as exc:
        raise _cooldown_response(exc.retry_after) from exc
    except TTSInitializationUnavailable as exc:
        raise _initialization_unavailable(exc.retry_at) from exc
    except WorkerUnavailable as exc:
        raise HTTPException(status_code=503, detail="TTS 模型或推理进程未就绪", headers={"Retry-After": "1"}) from exc
    except ModelFailure as exc:
        raise HTTPException(status_code=500, detail="语音合成失败") from exc


def _call_synthesis(**arguments) -> dict:
    with measure_stage("tts_inference"):
        started = perf_counter()
        result = worker.call("tts", **arguments)
        elapsed = (perf_counter() - started) * 1000
        for stage, duration in result.pop("_timings", {}).items():
            record_duration(stage, duration)
        worker_ms = result.pop("_worker_ms", None)
        if worker_ms is not None:
            record_duration("tts_ipc_overhead", max(0, elapsed - worker_ms))
        return result


def _segmented_wav(arguments, stop):
    output = io.BytesIO()
    joined = None
    with ExitStack() as files, inference_slot(kind="tts", resumable=True, stop=stop) as checkpoint:
        check_client(stop)
        deadline = monotonic() + worker.execution_seconds
        segments = worker.call("tts_prepare", text=arguments["text"], deadline=deadline, stop=stop)
        if not segments:
            raise ModelFailure("TTS returned no WAV segments")
        for index, segment in enumerate(segments):
            check_client(stop)
            if index and not checkpoint(deadline):
                check_client(stop)
                raise WorkerRequestTimeout("WAV expired while waiting to resume")
            check_client(stop)
            part = _call_synthesis(**{**arguments, "text": segment}, prepared=True, deadline=deadline,
                                   stop=stop, reset_tts_timeouts=index == len(segments) - 1)["audio"]
            try:
                with io.BytesIO(part) as stream, wave.open(stream, "rb") as source:
                    if len(segments) > 1:
                        if joined is None:
                            joined = files.enter_context(wave.open(output, "wb"))
                            joined.setparams(source.getparams())
                        elif source.getparams()[:3] != joined.getparams()[:3]:
                            raise ModelFailure("TTS audio format changed between segments")
                    _copy_wav_frames(source, joined, stop, deadline)
            except (wave.Error, EOFError) as exc:
                raise ModelFailure("TTS returned an invalid WAV segment") from exc
            if len(segments) == 1:
                return {"audio": part}
            del part
    check_client(stop)
    return {"audio": output.getvalue()}


def _copy_wav_frames(source, joined, stop, deadline):
    frame_size = source.getnchannels() * source.getsampwidth()
    remaining = source.getnframes()
    if remaining == 0:
        raise ModelFailure("TTS returned an empty WAV segment")
    while remaining:
        check_client(stop)
        if monotonic() >= deadline:
            raise WorkerRequestTimeout("WAV expired while assembling audio")
        count = min(remaining, max(1, 65536 // frame_size))
        frames = source.readframes(count)
        if len(frames) != count * frame_size:
            raise ModelFailure("TTS returned an incomplete WAV segment")
        if joined is not None:
            joined.writeframesraw(frames)
        remaining -= count
    if source.readframes(1):
        raise ModelFailure("TTS returned a partial PCM frame")
    check_client(stop)


def _synthesize(request: TTSRequest, *, include_audio: bool, stop: Event | None = None) -> dict:
    text, speaker = _validate_request(request)
    arguments = {"text": text, "speaker": speaker, "speed": request.speed, "include_audio": include_audio}
    with _tts_errors():
        if (TTS_WAV_SEGMENTED and include_audio and len(text) >= WAV_SEGMENT_MIN_CHARS
                and not ("<|" in text and "|>" in text)):
            return _segmented_wav(arguments, stop)
        with inference_slot(kind="tts", stop=stop):
            check_client(stop)
            return _call_synthesis(**arguments, stop=stop)


def _stream_pcm(text: str, speaker: str, *, disconnected: Event | None = None, text_updates: Queue | None = None,
                trace_chunks: bool = False, cross_lingual: bool = False):
    started = perf_counter()
    with inference_slot(kind="tts", streaming=True, stop=disconnected), _tts_errors(), measure_stage("tts_stream"):
        if disconnected is not None and disconnected.is_set():
            return
        options = {"trace_chunks": True} if trace_chunks else {}
        if cross_lingual:
            options["cross_lingual"] = True
        with closing(worker.stream(text=text, speaker=speaker, stop=disconnected, text_updates=text_updates, **options)) as chunks:
            first = next(chunks, None)
            if first is None:
                if disconnected is not None and disconnected.is_set():
                    return
                raise ModelFailure("CosyVoice2 did not return audio")
            record_stage("tts_first_audio", started)
            yield first
            yield from chunks


class PCMBuffer:
    """Drain the model independently of the network, with bounded queued audio."""

    def __init__(self):
        self.output, self.pending = create_memory_object_stream(STREAM_BUFFER_CHUNKS)
        self.error = None

    def produce(self, chunks):
        try:
            with closing(chunks):
                for chunk in chunks:
                    from_thread.run_sync(self.output.send_nowait, chunk)
        except WouldBlock:
            self.error = StreamDeliveryError("client_backpressure")
        except (BrokenResourceError, ClosedResourceError):
            pass
        except Exception as exc:
            self.error = exc
        finally:
            from_thread.run_sync(self.output.close)


class PCMResponse(StreamingResponse):
    media_type = "application/octet-stream"

    def __init__(self, chunks, *, disconnected: Event | None = None):
        self.chunks = chunks
        self.disconnected = disconnected
        super().__init__((), headers={
            "Cache-Control": "no-store", "X-Accel-Buffering": "no",
            "X-Audio-Format": "s16le", "X-Audio-Channels": "1",
        })

    async def __call__(self, scope, receive, send):
        buffer = PCMBuffer()
        pending = buffer.pending
        delivery_outcome = None

        async def write(message):
            try:
                with fail_after(STREAM_WRITE_SECONDS):
                    await send(message)
            except TimeoutError as exc:
                raise StreamDeliveryError("client_timeout") from exc

        async def watch_disconnect():
            nonlocal delivery_outcome
            await self.listen_for_disconnect(receive)
            if self.disconnected is not None:
                self.disconnected.set()
            if delivery_outcome is None:
                delivery_outcome = "client_disconnect"
            group.cancel_scope.cancel()

        error = None
        headers_sent = False
        started = perf_counter()
        async with create_task_group() as group:
            group.start_soon(run_in_threadpool, buffer.produce, self.chunks)
            group.start_soon(watch_disconnect)
            try:
                async with pending:
                    try:
                        sample_rate, first_chunk = await pending.receive()
                    except EndOfStream:
                        raise buffer.error or HTTPException(500, "语音合成未返回音频") from None
                    self.headers["X-Audio-Sample-Rate"] = str(sample_rate)
                    started = perf_counter()
                    await write({"type": "http.response.start", "status": self.status_code, "headers": self.raw_headers})
                    headers_sent = True
                    await write({"type": "http.response.body", "body": first_chunk, "more_body": True})
                    async for _, pcm in pending:
                        await write({"type": "http.response.body", "body": pcm, "more_body": True})
                    if isinstance(buffer.error, HTTPException):
                        raise StreamDeliveryError(f"model_http_{buffer.error.status_code}") from buffer.error
                    if buffer.error is not None:
                        raise buffer.error
                    await write({"type": "http.response.body", "body": b"", "more_body": False})
                    if delivery_outcome is None:
                        delivery_outcome = "ok"
            except Exception as exc:
                # Raise outside the task group so pre-header HTTP errors keep their status codes.
                error = exc
                if isinstance(exc, StreamDeliveryError):
                    delivery_outcome = str(exc)
                elif headers_sent:
                    delivery_outcome = type(exc).__name__
            finally:
                if delivery_outcome is not None:
                    record_stage("tts_stream_delivery", started, delivery_outcome)
                if self.disconnected is not None:
                    self.disconnected.set()
                group.cancel_scope.cancel()
        if error is not None:
            raise error


@router.post("/synthesize", response_model=TTSResponse)
async def synthesize_speech(request: TTSRequest, connection: Request):
    result = await run_until_disconnect(connection, _synthesize, request, include_audio=False)
    return TTSResponse(
        success=True, message="语音合成完成",
        text=result["text"], speaker=result["speaker"], speed=result["speed"],
    )


@router.post("/synthesize/audio")
async def synthesize_audio(request: TTSRequest, connection: Request):
    result = await run_until_disconnect(connection, _synthesize, request, include_audio=True)
    return Response(
        result["audio"], media_type="audio/wav",
        headers={"Content-Disposition": "attachment; filename=tts_output.wav"},
    )


@router.post("/synthesize/stream", status_code=200, response_class=PCMResponse)
def synthesize_stream(request: TTSRequest):
    text, speaker = _validate_request(request)
    if request.speed != 1.0:
        raise HTTPException(status_code=400, detail="流式合成仅支持 1.0 倍语速")
    disconnected = Event()
    return PCMResponse(_stream_pcm(text, speaker, disconnected=disconnected), disconnected=disconnected)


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
        elif status == "failed":
            remaining = math.ceil(model.initialization_retry_at - monotonic())
            if remaining > 0:
                headers = {"Retry-After": str(remaining)}
    return JSONResponse({"status": status}, status_code=200 if status == "ready" else 503, headers=headers)
