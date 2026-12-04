"""Bounded, process-local queue for uploaded ASR jobs."""

import logging
import math
import os
from collections import OrderedDict, deque
from contextlib import contextmanager
from contextvars import Context, copy_context
from dataclasses import dataclass, field
from heapq import heappop, heappush
from itertools import count
from tempfile import TemporaryDirectory
from threading import Condition, Event, Lock, Thread
from time import monotonic
from typing import Callable
from uuid import uuid4

from fastapi import HTTPException

from app.asr.spool import Recording, UploadSpool, default_spool
from app.inference import ASR_JOB_WAIT_SECONDS

logger = logging.getLogger("uvicorn.error.service")
CLEANUP_SHUTDOWN_SECONDS = 1.0
Audio = TemporaryDirectory | Recording


def _expired():
    return HTTPException(408, "转写任务未能在时限内开始推理")


@dataclass(eq=False)
class Job:
    identifier: str
    directory: Audio | None
    run: Callable[["Job"], dict]
    context: Context
    deadline: float
    _schedule_cleanup: Callable
    status: str = "queued"
    result: dict | None = None
    error: dict | None = None
    stopped: Event = field(default_factory=Event)
    _lock: Lock = field(default_factory=Lock)
    _dispatched: bool = False

    def release_audio(self):
        """Called by the owner after decoding, or when the job cannot run."""
        if self.directory is not None:
            self._schedule_cleanup(self.identifier, self.directory)
            self.directory = None

    def check_waiting(self):
        if self.stopped.is_set() or monotonic() >= self.deadline:
            raise _expired()

    def begin_inference(self):
        with self._lock:
            self.check_waiting()
            self._dispatched = True

    def release_inference(self):
        with self._lock:
            self._dispatched = False

    def stop_waiting(self) -> bool:
        with self._lock:
            if self._dispatched:
                return False
            self.stopped.set()
            return True


@dataclass(eq=False)
class JobReservation:
    """One upload, owned by the request until enqueue transfers it to the worker."""

    owner: "ASRJobs"
    identifier: str
    recording: Recording | None = None

    def stage(self, check_waiting=None):
        self.recording = self.owner.spool.create(check_waiting)
        return self.recording

    def enqueue(self, audio, run):
        identifier = self.owner._enqueue(self.identifier, audio, run)
        self.recording = None
        return identifier

    __call__ = enqueue


class ASRJobs:
    def __init__(self, max_pending: int, max_results: int, result_ttl: float, *, wait_seconds=ASR_JOB_WAIT_SECONDS,
                 spool_root=None):
        if min(max_pending, max_results) < 1 or not math.isfinite(result_ttl) or result_ttl <= 0:
            raise ValueError("ASR job limits must be finite and positive")
        if not math.isfinite(wait_seconds) or wait_seconds < 0:
            raise ValueError("ASR job wait time must be finite and non-negative")
        self.max_pending = max_pending
        self.max_results = max_results
        self.result_ttl = result_ttl
        self.wait_seconds = wait_seconds
        self._ready = Condition()
        self._lifecycle = Lock()
        self._started = False
        self._threads = ()
        self._jobs: dict[str, Job] = {}
        self._queued: deque[Job] = deque()
        self._active: Job | None = None
        self._finished = OrderedDict()
        self._pending = 0
        self._reservations: set[str] = set()
        self.spool = UploadSpool(spool_root if spool_root is not None else default_spool())
        self._cleanup_queue = []
        self._cleanup_sequence = count()
        self._cleanup_deadline = None
        self._cleaner = None
        self._owned = set()

    @staticmethod
    def _audio_key(directory):
        return directory.path if isinstance(directory, Recording) else id(directory)

    def start(self):
        with self._lifecycle, self._ready:
            if self._started:
                return
            recovered = self.spool.recover(self._owned)
            for recording in recovered:
                self._owned.add(recording.path)
                self._schedule_cleanup(recording.path.stem, recording)
            if recovered:
                logger.info("Recovered %d ASR upload(s) for cleanup", len(recovered))
            self._started = True
            self._cleanup_deadline = None
            if self._cleaner is None:
                self._cleaner = Thread(target=self._clean_audio, name="asr-audio-cleanup", daemon=True)
                self._cleaner.start()
            self._ready.notify_all()
            self._threads = (
                Thread(target=self._work, name="asr-job", daemon=True),
                Thread(target=self._expire, name="asr-job-expiry", daemon=True),
            )
            for thread in self._threads:
                thread.start()

    def _prune(self, now):
        while self._finished:
            finished_at, _ = next(iter(self._finished.values()))
            if len(self._finished) <= self.max_results and now < finished_at + self.result_ttl:
                break
            self._finished.popitem(last=False)

    @contextmanager
    def reserve(self):
        """Hold one job slot while the caller stages the upload outside the queue lock."""
        with self._ready:
            reserved = len(self._reservations)
            self._check_audio_capacity()
            if self._pending + reserved >= self.max_pending:
                raise HTTPException(503, "转写任务队列不可用或已满", headers={"Retry-After": "1"})
            slot = JobReservation(self, uuid4().hex)
            self._reservations.add(slot.identifier)
        try:
            yield slot
        finally:
            with self._ready:
                self._reservations.discard(slot.identifier)
                self._owned.discard(slot.identifier)
                if slot.recording is not None:
                    self._owned.add(slot.recording.path)
                self._ready.notify_all()
            if slot.recording is not None:
                self._remove_audio(slot.identifier, slot.recording)

    def _check_audio_capacity(self):
        if not self._started or len(self._owned) + len(self._reservations) >= 2 * self.max_pending:
            raise HTTPException(503, "录音暂存不可用或已满", headers={"Retry-After": "1"})

    def _enqueue(self, identifier: str, directory: Audio, run: Callable[[Job], dict]) -> str:
        with self._ready:
            if identifier not in self._reservations:
                raise HTTPException(503, "转写任务名额已失效", headers={"Retry-After": "1"})
            job = Job(identifier, directory, run, copy_context(), monotonic() + self.wait_seconds, self._schedule_cleanup)
            self._reservations.remove(identifier)
            self._jobs[identifier] = job
            self._queued.append(job)
            self._pending += 1
            self._owned.add(self._audio_key(directory))
            self._ready.notify_all()
            return identifier

    def submit(self, directory: Audio, run: Callable[[Job], dict]) -> str:
        with self.reserve() as slot:
            return slot.enqueue(directory, run)

    def _finish(self, job, status, *, result=None, error=None):
        job.status, job.result, job.error = status, result, error
        self._pending -= 1
        now = monotonic()
        del self._jobs[job.identifier]
        self._finished[job.identifier] = (now, self._snapshot(job))
        self._prune(now)
        self._ready.notify_all()

    def _stop(self, job, status, *, error=None):
        if not job.stop_waiting():
            return False
        if job.status == "queued":
            self._queued.remove(job)
        self._finish(job, status, error=error)
        return True

    def _expire_job(self, job):
        exc = _expired()
        return self._stop(job, "failed", error={"status_code": exc.status_code, "detail": exc.detail})

    def _expire(self):
        with self._ready:
            while self._started:
                next_deadline = self._expire_due(monotonic())
                self._ready.wait(None if next_deadline is None else max(0, next_deadline - monotonic()))

    def _expire_due(self, now):
        candidates = list(self._queued)
        if self._active is not None and self._active.status == "running":
            candidates.append(self._active)
        self._prune(now)
        next_deadline = None
        for job in candidates:
            if job.deadline <= now:
                was_queued = job.status == "queued"
                if self._expire_job(job) and was_queued:
                    job.release_audio()
            elif next_deadline is None or job.deadline < next_deadline:
                next_deadline = job.deadline
        if self._finished:
            result_expiry = next(iter(self._finished.values()))[0] + self.result_ttl
            next_deadline = result_expiry if next_deadline is None else min(next_deadline, result_expiry)
        return next_deadline

    def _work(self):
        while True:
            with self._ready:
                self._ready.wait_for(lambda: self._queued or not self._started)
                if not self._started:
                    return
                job = self._queued.popleft()
                self._active = job
                job.status = "running"
            job.context.run(self._run, job)
            del job

    def _run(self, job):
        result = error = None
        try:
            job.check_waiting()
            result = job.run(job)
        except HTTPException as exc:
            error = {"status_code": exc.status_code, "detail": exc.detail}
        except Exception:
            logger.exception("ASR job failed: %s", job.identifier)
            error = {"status_code": 500, "detail": "语音识别失败"}
        finally:
            with self._ready:
                self._active = None
                expired = job.status == "running" and job.deadline <= monotonic() and self._expire_job(job)
                if not expired and job.status == "running":
                    self._finish(job, "succeeded" if error is None else "failed", result=result, error=error)
                job.release_audio()

    @contextmanager
    def decoder_input(self, check_waiting=None):
        slot = object()
        with self._ready:
            self._check_audio_capacity()
            self._owned.add(slot)
        recording = None
        try:
            recording = self.spool.create(check_waiting)
            yield recording.path
        finally:
            with self._ready:
                self._owned.remove(slot)
                if recording is not None:
                    self._owned.add(recording.path)
                self._ready.notify_all()
            if recording is not None:
                self._remove_audio(recording.path.stem, recording)

    def _schedule_cleanup(self, identifier, directory, attempt=0):
        delay = min(30.0, 0.05 * 2 ** min(attempt - 1, 10)) if attempt else 0.0
        with self._ready:
            heappush(self._cleanup_queue, (monotonic() + delay, next(self._cleanup_sequence),
                                           identifier, directory, attempt))
            self._ready.notify_all()

    def _clean_audio(self):
        while True:
            with self._ready:
                now = monotonic()
                deadline = self._cleanup_deadline
                if deadline is not None and (now >= deadline or not self._owned):
                    self._cleaner = None
                    return
                if self._cleanup_queue and self._cleanup_queue[0][0] <= now:
                    _, _, identifier, directory, attempt = heappop(self._cleanup_queue)
                else:
                    wake = self._cleanup_queue[0][0] if self._cleanup_queue else None
                    if deadline is not None:
                        wake = deadline if wake is None else min(deadline, wake)
                    self._ready.wait(None if wake is None else max(0, wake - now))
                    continue
            self._remove_audio(identifier, directory, attempt)

    def _remove_audio(self, identifier, directory, attempt=0):
        try:
            directory.cleanup()
        except OSError as exc:
            if attempt == 0 or attempt == 10:
                logger.warning("ASR audio cleanup delayed job=%s attempt=%d error=%s",
                               identifier, attempt + 1, type(exc).__name__)
            self._schedule_cleanup(identifier, directory, attempt + 1)
        else:
            with self._ready:
                self._owned.remove(self._audio_key(directory))
                self._ready.notify_all()

    def _get(self, identifier):
        self._prune(monotonic())
        job = self._jobs.get(identifier)
        if job is not None:
            return job
        if identifier in self._finished:
            return self._finished[identifier][1].copy()
        raise HTTPException(404, "转写任务不存在或已过期")

    @staticmethod
    def _snapshot(job):
        return {"job_id": job.identifier, "status": job.status, "result": job.result, "error": job.error}

    def get(self, identifier):
        with self._ready:
            job = self._get(identifier)
            return self._snapshot(job) if isinstance(job, Job) else job

    def cancel(self, identifier):
        with self._ready:
            job = self._get(identifier)
            if isinstance(job, dict):
                if job["status"] == "canceled":
                    return job
                raise HTTPException(409, "任务已开始推理或已结束，无法取消")
            was_queued = job.status == "queued"
            if not self._stop(job, "canceled"):
                raise HTTPException(409, "任务已开始推理或已结束，无法取消")
            snapshot = self._snapshot(job)
        if was_queued:
            self._remove_audio(identifier, job.directory)
        return snapshot

    def close(self):
        with self._lifecycle:
            self._close()

    def _close(self):
        with self._ready:
            self._started = False
            # In-flight uploads still consume storage but cannot enqueue into
            # the next worker generation. Their request releases the disk slot.
            self._owned.update(self._reservations)
            self._reservations.clear()
            if self._active is not None:
                self._active.stop_waiting()
            self._ready.notify_all()
        for thread in self._threads:
            thread.join()
        with self._ready:
            for job in self._queued:
                job.release_audio()
            self._queued.clear()
            self._jobs.clear()
            self._finished.clear()
            self._pending = 0
            cleaner = self._cleaner
            self._cleanup_deadline = monotonic() + CLEANUP_SHUTDOWN_SECONDS
            self._ready.notify_all()
        if cleaner is not None:
            cleaner.join(CLEANUP_SHUTDOWN_SECONDS)
        with self._ready:
            if self._owned:
                logger.warning("ASR shutdown with %d outstanding recording(s)", len(self._owned))


asr_jobs = ASRJobs(
    max_pending=int(os.getenv("ASR_MAX_PENDING_JOBS", "8")),
    max_results=int(os.getenv("ASR_MAX_JOB_RESULTS", "64")),
    result_ttl=float(os.getenv("ASR_JOB_RESULT_TTL_SECONDS", "900")),
)
