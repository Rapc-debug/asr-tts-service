"""ASR endpoints and audio input limits."""

import logging
import math
import os
import subprocess
from contextlib import contextmanager, nullcontext
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import BoundedSemaphore, Event
from time import monotonic, perf_counter
from typing import Annotated, Callable, Literal

import numpy as np
from fastapi import APIRouter, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from app.api.disconnect import check_client, run_until_disconnect
from app.asr.jobs import Job, asr_jobs
from app.asr.pcm import read_pcm
from app.inference import inference_slot
from app.request_limits import MAX_AUDIO_BYTES
from app.telemetry import measure_stage, record_stage
from app.worker import ModelFailure, WorkerNotReady, WorkerTimeout, WorkerUnavailable, worker

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1/asr", tags=["ASR"])

AUDIO_DIR = Path(os.getenv("ASR_AUDIO_DIR", Path(__file__).resolve().parents[2] / "audio")).resolve()
MAX_AUDIO_SECONDS = int(os.getenv("ASR_MAX_AUDIO_SECONDS", 300))
SAMPLE_RATE = 16000
SHORT_ASR_SAMPLES = 10 * SAMPLE_RATE
MEDIUM_ASR_SAMPLES = 30 * SAMPLE_RATE
PREPROCESS_SLOTS = int(os.getenv("ASR_PREPROCESS_SLOTS", "2"))
PREPROCESS_WAIT_SECONDS = float(os.getenv("ASR_PREPROCESS_WAIT_SECONDS", "0.5"))
DECODE_POLL_SECONDS = 0.1
if PREPROCESS_SLOTS < 1 or not math.isfinite(PREPROCESS_WAIT_SECONDS) or PREPROCESS_WAIT_SECONDS < 0:
    raise ValueError("ASR needs positive preprocessing capacity and a finite, non-negative wait")
_preprocessing = BoundedSemaphore(PREPROCESS_SLOTS)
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


class DiarizationSummary(BaseModel):
    requested_speakers: int
    observed_speakers: int
    status: Literal["matched", "count_mismatch"]


class ASRResponse(BaseModel):
    success: bool
    message: str
    text: str
    sentences: list
    diarization: DiarizationSummary | None = None


class JobAccepted(BaseModel):
    job_id: str
    status: Literal["queued"]


class JobError(BaseModel):
    status_code: int
    detail: str


class JobStatus(BaseModel):
    job_id: str
    status: Literal["queued", "running", "succeeded", "failed", "canceled"]
    result: ASRResponse | None = None
    error: JobError | None = None


SpeakerCount = Annotated[int | None, Query(ge=1, le=15)]


@router.get("/health")
def health_check():
    ready = worker.health().state == "ready"
    return JSONResponse(
        {"status": "healthy" if ready else "unhealthy", "model_loaded": ready},
        status_code=200 if ready else 503,
    )


def _audio_format(suffix: str) -> str:
    audio_format = AUDIO_FORMATS.get(suffix)
    if audio_format is None:
        raise HTTPException(status_code=400, detail=f"不支持的文件类型: {suffix}")
    return audio_format


def _check_asr(speaker_count: int | None):
    model = worker.health()
    if model.state != "ready":
        raise HTTPException(status_code=503, detail="推理进程未就绪", headers={"Retry-After": "1"})
    if speaker_count is not None and not model.diarization:
        raise HTTPException(status_code=400, detail="speaker_count 需要启用说话人分离")


@contextmanager
def _preprocess_slot(*, timeout: float = PREPROCESS_WAIT_SECONDS, check_waiting: Callable[[], None] | None = None):
    started = perf_counter()
    if check_waiting is None:
        acquired = _preprocessing.acquire(timeout=timeout)
    else:
        wait_until = monotonic() + timeout
        while True:
            check_waiting()
            acquired = _preprocessing.acquire(timeout=max(0, min(DECODE_POLL_SECONDS, wait_until - monotonic())))
            if acquired or monotonic() >= wait_until:
                break
        if not acquired:
            check_waiting()
    if not acquired:
        record_stage("asr_preprocess", started, "timeout" if timeout else "full")
        raise HTTPException(503, "音频预处理繁忙，请稍后重试", headers={"Retry-After": "1"})
    try:
        record_stage("asr_preprocess", started)
        yield
    finally:
        _preprocessing.release()


def _ffmpeg_pcm(path: Path, audio_format: str, check_waiting: Callable[[], None], deadline: float) -> bytes:
    input_options = ["-ar", str(SAMPLE_RATE), "-ac", "1"] if audio_format == "s16le" else []
    command = [
        "ffmpeg", "-nostdin", "-v", "error", "-protocol_whitelist", "file,pipe",
        "-f", audio_format, *input_options, "-i", str(path), "-map", "0:a:0",
        "-t", str(MAX_AUDIO_SECONDS + 0.05), "-ar", str(SAMPLE_RATE),
        "-ac", "1", "-f", "s16le", "pipe:1",
    ]
    try:
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as process:
            try:
                while True:
                    check_waiting()
                    try:
                        decoded, _ = process.communicate(timeout=max(0, min(deadline - monotonic(), DECODE_POLL_SECONDS)))
                        break
                    except subprocess.TimeoutExpired:
                        continue
                check_waiting()
                if process.returncode:
                    raise subprocess.CalledProcessError(process.returncode, command)
                return decoded
            finally:
                if process.poll() is None:
                    process.kill()
                    process.communicate()
    except subprocess.CalledProcessError as exc:
        raise HTTPException(status_code=400, detail="无法解码音频或解码超时") from exc
    except FileNotFoundError as exc:
        logger.exception("FFmpeg executable missing")
        raise HTTPException(status_code=503, detail="音频解码依赖未就绪") from exc


def _decode(source: Path | UploadFile, audio_format: str, *, check_waiting: Callable[[], None], timeout: float = 30) -> np.ndarray:
    deadline = monotonic() + timeout

    def check():
        check_waiting()
        if monotonic() >= deadline:
            raise HTTPException(400, "无法解码音频或解码超时")

    with measure_stage("asr_decode"):
        check()
        decoded = None
        if audio_format in ("wav", "s16le"):
            try:
                with (source.open("rb") if isinstance(source, Path) else nullcontext(source.file)) as stream:
                    decoded = read_pcm(stream, audio_format, SAMPLE_RATE, MAX_AUDIO_SECONDS, MAX_AUDIO_BYTES, check)
            except OSError as exc:
                raise HTTPException(400, "无法读取音频") from exc
        if decoded is None:
            check()
            if isinstance(source, Path):
                decoded = _ffmpeg_pcm(source, audio_format, check, deadline)
            else:
                with TemporaryDirectory(prefix="asr_") as directory:
                    path = Path(directory) / "audio"
                    source.file.seek(0)
                    _save_upload(source, path, check_waiting=check)
                    check()
                    decoded = _ffmpeg_pcm(path, audio_format, check, deadline)

    if not decoded:
        raise HTTPException(status_code=400, detail="音频为空")
    if len(decoded) > MAX_AUDIO_SECONDS * SAMPLE_RATE * 2:
        raise HTTPException(status_code=413, detail=f"音频不得超过 {MAX_AUDIO_SECONDS} 秒")

    samples = np.frombuffer(decoded, dtype="<i2").astype(np.float32)
    samples /= 32768.0
    return samples


def _recognize(samples: np.ndarray, speaker_count: int | None, *, job: Job | None = None,
               stop: Event | None = None) -> ASRResponse:
    interactive_asr = job is None and samples.size <= MEDIUM_ASR_SAMPLES and not worker.health().diarization
    short_asr = interactive_asr and samples.size <= SHORT_ASR_SAMPLES
    medium_asr = interactive_asr and samples.size > SHORT_ASR_SAMPLES
    try:
        while True:
            if job is not None:
                job.check_waiting()
                worker.wait_until_ready(job.deadline, stop=job.stopped)
            try:
                with inference_slot(kind="asr", background=job is not None, short_asr=short_asr, medium_asr=medium_asr,
                                    deadline=job.deadline if job else None, stop=job.stopped if job else stop):
                    if job is None:
                        _check_asr(speaker_count)
                        check_client(stop)
                    else:
                        job.begin_inference()
                    with measure_stage("asr_inference"):
                        result = worker.call("asr", audio_path=samples, speaker_count=speaker_count)
                break
            except WorkerNotReady:
                # Only retry calls the worker rejected before dispatching them.
                if job is None:
                    raise
                job.release_inference()
    except WorkerTimeout as exc:
        raise HTTPException(status_code=504, detail="语音识别超时，推理进程正在恢复") from exc
    except WorkerUnavailable as exc:
        raise HTTPException(status_code=503, detail="推理进程未就绪", headers={"Retry-After": "1"}) from exc
    except ModelFailure as exc:
        raise HTTPException(status_code=500, detail="语音识别失败") from exc
    return ASRResponse(success=True, message="语音识别完成", **result)


def _validate_upload(file: UploadFile) -> tuple[str, str]:
    suffix = Path(file.filename or "").suffix.lower()
    audio_format = _audio_format(suffix)
    if file.size is not None and file.size > MAX_AUDIO_BYTES:
        raise HTTPException(status_code=413, detail=f"上传文件不得超过 {MAX_AUDIO_BYTES} 字节")
    return suffix, audio_format


def _save_upload(file: UploadFile, path: Path, *, check_waiting: Callable[[], None]):
    remaining = MAX_AUDIO_BYTES
    with path.open("wb") as target:
        while True:
            check_waiting()
            chunk = file.file.read(min(64 * 1024, remaining + 1))
            if not chunk:
                break
            remaining -= len(chunk)
            if remaining < 0:
                raise HTTPException(status_code=413, detail=f"上传文件不得超过 {MAX_AUDIO_BYTES} 字节")
            target.write(chunk)


@router.post("/recognize", response_model=ASRResponse, response_model_exclude_none=True)
async def recognize_audio(request: Request, file: UploadFile = File(...), speaker_count: SpeakerCount = None):
    return await run_until_disconnect(request, _recognize_upload, file, speaker_count)


def _recognize_upload(file: UploadFile, speaker_count: int | None, *, stop: Event) -> ASRResponse:
    _, audio_format = _validate_upload(file)
    _check_asr(speaker_count)
    check_waiting = partial(check_client, stop)
    with _preprocess_slot(check_waiting=check_waiting):
        samples = _decode(file, audio_format, check_waiting=check_waiting)
    return _recognize(samples, speaker_count, stop=stop)


def _run_job(path: Path, audio_format: str, speaker_count: int | None, job: Job) -> dict:
    with _preprocess_slot(timeout=min(30, job.deadline - monotonic()), check_waiting=job.check_waiting):
        samples = _decode(path, audio_format, check_waiting=job.check_waiting,
                          timeout=max(0.001, min(30, job.deadline - monotonic())))
    job.release_audio()
    return _recognize(samples, speaker_count, job=job).model_dump(exclude_none=True)


@router.post("/jobs", status_code=202, response_model=JobAccepted)
async def submit_job(request: Request, file: UploadFile = File(...), speaker_count: SpeakerCount = None):
    return await run_until_disconnect(request, _submit_job, request, file, speaker_count)


def _submit_job(request: Request, file: UploadFile, speaker_count: int | None, *, stop: Event):
    suffix, audio_format = _validate_upload(file)
    _check_asr(speaker_count)
    check_waiting = partial(check_client, stop)
    with asr_jobs.reserve() as enqueue, _preprocess_slot(check_waiting=check_waiting):
        directory = TemporaryDirectory(prefix="asr_job_")
        try:
            path = Path(directory.name) / f"audio{suffix}"
            _save_upload(file, path, check_waiting=check_waiting)
            check_waiting()
            identifier = enqueue(directory, partial(_run_job, path, audio_format, speaker_count))
        except BaseException:
            directory.cleanup()
            raise
    return JSONResponse(
        {"job_id": identifier, "status": "queued"}, status_code=202,
        headers={"Location": str(request.url_for("job_status", job_id=identifier)), "Retry-After": "1"},
    )


@router.get("/jobs/{job_id}", response_model=JobStatus)
def job_status(job_id: str):
    snapshot = asr_jobs.get(job_id)
    headers = {"Cache-Control": "no-store"}
    if snapshot["status"] in ("queued", "running"):
        headers["Retry-After"] = "1"
    return JSONResponse(snapshot, headers=headers)


@router.delete("/jobs/{job_id}", response_model=JobStatus)
def cancel_job(job_id: str):
    return JSONResponse(asr_jobs.cancel(job_id), headers={"Cache-Control": "no-store"})


@router.post("/recognize/path", response_model=ASRResponse, response_model_exclude_none=True)
async def recognize_by_path(request: Request, audio_path: str, speaker_count: SpeakerCount = None):
    return await run_until_disconnect(request, _recognize_path, audio_path, speaker_count)


def _recognize_path(audio_path: str, speaker_count: int | None, *, stop: Event) -> ASRResponse:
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

    _check_asr(speaker_count)
    check_waiting = partial(check_client, stop)
    with _preprocess_slot(check_waiting=check_waiting):
        samples = _decode(path, audio_format, check_waiting=check_waiting)
    return _recognize(samples, speaker_count, stop=stop)
