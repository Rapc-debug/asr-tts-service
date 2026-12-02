"""Bounded, process-local queue for uploaded ASR jobs."""

import logging
import math
import os
from collections import deque
from contextlib import contextmanager
from contextvars import Context, copy_context
from dataclasses import dataclass, field
from functools import partial
from tempfile import TemporaryDirectory
from threading import Condition, Event, Lock, Thread
from time import monotonic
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
    directory: TemporaryDirectory
    run: Callable[["Job"], dict]
    context: Context
    deadline: float
    status: str = "queued"
    result: dict | None = None
    error: dict | None = None
    stopped: Event = field(default_factory=Event)
    _lock: Lock = field(default_factory=Lock)
    _dispatched: bool = False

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
        self._started = False
        self._threads = ()
        self._jobs: dict[str, Job] = {}
        self._queued: deque[Job] = deque()
        self._active: Job | None = None
        self._finished = deque()
        self._pending = 0
        self._reservations: set[str] = set()

    def start(self):
        with self._ready:
            self._started = True
            self._threads = (
                Thread(target=self._work, name="asr-job", daemon=True),
                Thread(target=self._expire, name="asr-job-expiry", daemon=True),
            )
            for thread in self._threads:
                thread.start()

    def _prune(self, now):
        while self._finished:
            finished_at, identifier = self._finished[0]
            if len(self._finished) <= self.max_results and now < finished_at + self.result_ttl:
                break
            self._finished.popleft()
            del self._jobs[identifier]

    @contextmanager
    def reserve(self):
        """Hold one job slot while the caller stages the upload outside the queue lock."""
        with self._ready:
            if not self._started or self._pending + len(self._reservations) >= self.max_pending:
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
            job = Job(identifier, directory, run, copy_context(), monotonic() + self.wait_seconds)
            self._reservations.remove(identifier)
            self._jobs[identifier] = job
            self._queued.append(job)
            self._pending += 1
            self._ready.notify_all()
            return identifier

    def submit(self, directory: TemporaryDirectory, run: Callable[[Job], dict]) -> str:
        with self.reserve() as enqueue:
            return enqueue(directory, run)

    def _finish(self, job, status, *, result=None, error=None):
        job.status, job.result, job.error = status, result, error
        self._pending -= 1
        now = monotonic()
        self._finished.append((now, job.identifier))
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
        while True:
            cleanup = []
            with self._ready:
                if not self._started:
                    return
                candidates = list(self._queued)
                if self._active is not None and self._active.status == "running":
                    candidates.append(self._active)
                now = monotonic()
                self._prune(now)
                next_deadline = None
                for job in candidates:
                    if job.deadline <= now:
                        was_queued = job.status == "queued"
                        if self._expire_job(job) and was_queued:
                            cleanup.append(job)
                    elif next_deadline is None or job.deadline < next_deadline:
                        next_deadline = job.deadline
                if self._finished:
                    result_expiry = self._finished[0][0] + self.result_ttl
                    next_deadline = result_expiry if next_deadline is None else min(next_deadline, result_expiry)
                if not cleanup:
                    self._ready.wait(None if next_deadline is None else max(0, next_deadline - monotonic()))
            for job in cleanup:
                self._cleanup(job)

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
            self._cleanup(job)
            with self._ready:
                self._active = None
                expired = job.status == "running" and job.deadline <= monotonic() and self._expire_job(job)
                if not expired and job.status == "running":
                    self._finish(job, "succeeded" if error is None else "failed", result=result, error=error)

    @staticmethod
    def _cleanup(job):
        try:
            job.directory.cleanup()
        except OSError:
            logger.exception("Could not remove temporary audio for ASR job %s", job.identifier)

    def _get(self, identifier):
        self._prune(monotonic())
        job = self._jobs.get(identifier)
        if job is None:
            raise HTTPException(404, "转写任务不存在或已过期")
        return job

    @staticmethod
    def _snapshot(job):
        return {"job_id": job.identifier, "status": job.status, "result": job.result, "error": job.error}

    def get(self, identifier):
        with self._ready:
            return self._snapshot(self._get(identifier))

    def cancel(self, identifier):
        with self._ready:
            job = self._get(identifier)
            if job.status == "canceled":
                return self._snapshot(job)
            was_queued = job.status == "queued"
            if job.status not in ("queued", "running") or not self._stop(job, "canceled"):
                raise HTTPException(409, "任务已开始推理或已结束，无法取消")
            snapshot = self._snapshot(job)
        if was_queued:
            self._cleanup(job)
        return snapshot

    def close(self):
        with self._ready:
            self._started = False
            self._reservations.clear()
            if self._active is not None:
                self._active.stop_waiting()
            self._ready.notify_all()
        for thread in self._threads:
            thread.join()
        with self._ready:
            queued = list(self._queued)
            self._queued.clear()
            self._jobs.clear()
            self._finished.clear()
            self._pending = 0
        for job in queued:
            self._cleanup(job)


asr_jobs = ASRJobs(
    max_pending=int(os.getenv("ASR_MAX_PENDING_JOBS", "8")),
    max_results=int(os.getenv("ASR_MAX_JOB_RESULTS", "64")),
    result_ttl=float(os.getenv("ASR_JOB_RESULT_TTL_SECONDS", "900")),
)
