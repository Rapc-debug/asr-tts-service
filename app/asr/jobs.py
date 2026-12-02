"""Bounded, process-local queue for uploaded ASR jobs."""

import logging
import math
import os
from collections import OrderedDict, deque
from contextlib import contextmanager
from contextvars import Context, copy_context
from dataclasses import dataclass, field
from functools import partial
from queue import SimpleQueue
from tempfile import TemporaryDirectory
from threading import Condition, Event, Lock, Thread
from time import monotonic, sleep
from typing import Callable
from uuid import uuid4

from fastapi import HTTPException

from app.inference import ASR_JOB_WAIT_SECONDS

logger = logging.getLogger("uvicorn.error.service")


def _expired():
    return HTTPException(408, "转写任务未能在时限内开始推理")


@dataclass(eq=False)
class Job:
    identifier: str
    directory: TemporaryDirectory | None
    run: Callable[["Job"], dict]
    context: Context
    deadline: float
    _cleanup_queue: SimpleQueue
    status: str = "queued"
    result: dict | None = None
    error: dict | None = None
    stopped: Event = field(default_factory=Event)
    _lock: Lock = field(default_factory=Lock)
    _dispatched: bool = False

    def release_audio(self):
        """Called by the owner after decoding, or when the job cannot run."""
        if self.directory is not None:
            self._cleanup_queue.put((self.identifier, self.directory))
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


class ASRJobs:
    def __init__(self, max_pending: int, max_results: int, result_ttl: float, *, wait_seconds=ASR_JOB_WAIT_SECONDS):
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
        self._cleanup_queue = SimpleQueue()
        self._cleaner = None
        self._owned_directories = 0

    def start(self):
        with self._lifecycle, self._ready:
            if self._started:
                return
            self._started = True
            self._cleaner = Thread(target=self._clean_audio, name="asr-audio-cleanup", daemon=True)
            self._cleaner.start()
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
            if (not self._started or self._pending + reserved >= self.max_pending
                    or self._owned_directories + reserved >= 2 * self.max_pending):
                raise HTTPException(503, "转写任务队列不可用或已满", headers={"Retry-After": "1"})
            identifier = uuid4().hex
            self._reservations.add(identifier)
        try:
            yield partial(self._enqueue, identifier)
        finally:
            with self._ready:
                self._reservations.discard(identifier)

    def _enqueue(self, identifier: str, directory: TemporaryDirectory, run: Callable[[Job], dict]) -> str:
        with self._ready:
            if identifier not in self._reservations:
                raise HTTPException(503, "转写任务名额已失效", headers={"Retry-After": "1"})
            job = Job(identifier, directory, run, copy_context(), monotonic() + self.wait_seconds, self._cleanup_queue)
            self._reservations.remove(identifier)
            self._jobs[identifier] = job
            self._queued.append(job)
            self._pending += 1
            self._owned_directories += 1
            self._ready.notify_all()
            return identifier

    def submit(self, directory: TemporaryDirectory, run: Callable[[Job], dict]) -> str:
        with self.reserve() as enqueue:
            return enqueue(directory, run)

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

    def _clean_audio(self):
        while (item := self._cleanup_queue.get()) is not None:
            self._remove_audio(*item)

    def _remove_audio(self, identifier, directory):
        try:
            try:
                directory.cleanup()
            except OSError:
                # A just-closed decoder file can still be locked briefly on Windows.
                sleep(0.05)
                directory.cleanup()
        except OSError:
            logger.exception("Could not remove temporary audio for ASR job %s", identifier)
        finally:
            with self._ready:
                self._owned_directories -= 1
                if not self._started:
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
            if self._cleaner is not None:
                self._cleanup_queue.put(None)
        if self._cleaner is not None:
            self._cleaner.join()
            self._cleaner = None
        with self._ready:
            self._ready.wait_for(lambda: self._owned_directories == 0)


asr_jobs = ASRJobs(
    max_pending=int(os.getenv("ASR_MAX_PENDING_JOBS", "8")),
    max_results=int(os.getenv("ASR_MAX_JOB_RESULTS", "64")),
    result_ttl=float(os.getenv("ASR_JOB_RESULT_TTL_SECONDS", "900")),
)
