import math
import os
from collections import deque
from contextlib import contextmanager
from threading import Condition
from time import monotonic, perf_counter

from fastapi import HTTPException

from app.telemetry import record_stage


class InferenceQueue:
    """Admit a bounded number of waiters while keeping one active inference."""

    def __init__(self, max_waiters: int, wait_seconds: float):
        if max_waiters < 0 or not math.isfinite(wait_seconds) or wait_seconds < 0:
            raise ValueError("Inference queue limits must be finite and non-negative")
        self.max_waiters = max_waiters
        self.wait_seconds = wait_seconds
        self._ready = Condition()
        self._waiting = deque()
        self._active = False

    @contextmanager
    def slot(self):
        started = perf_counter()
        with self._ready:
            if self._active or self._waiting:
                if self.wait_seconds == 0 or len(self._waiting) >= self.max_waiters:
                    record_stage("queue", started, "full")
                    raise self._busy()
                position = object()
                self._waiting.append(position)
                deadline = monotonic() + self.wait_seconds
                try:
                    while True:
                        remaining = deadline - monotonic()
                        if remaining <= 0:
                            record_stage("queue", started, "timeout")
                            raise self._busy()
                        if not self._active and self._waiting[0] is position:
                            break
                        self._ready.wait(remaining)
                finally:
                    self._waiting.remove(position)
                    self._ready.notify_all()
            self._active = True
        try:
            record_stage("queue", started)
            yield
        finally:
            with self._ready:
                self._active = False
                self._ready.notify_all()

    @staticmethod
    def _busy():
        return HTTPException(
            status_code=503,
            detail="推理服务繁忙，请稍后重试",
            headers={"Retry-After": "1"},
        )


_inference_queue = InferenceQueue(
    max_waiters=int(os.getenv("INFERENCE_MAX_WAITERS", "3")),
    wait_seconds=float(os.getenv("INFERENCE_WAIT_SECONDS", "6")),
)
inference_slot = _inference_queue.slot
