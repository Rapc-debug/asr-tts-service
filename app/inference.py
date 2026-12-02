import math
import os
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass
from threading import Condition, Event
from time import monotonic, perf_counter

from fastapi import HTTPException

from app.telemetry import record_stage


@dataclass(eq=False)
class Waiter:
    kind: str | None
    background: bool
    deadline: float
    short_asr: bool
    streaming: bool


class InferenceQueue:
    """Admit a bounded number of waiters while keeping one active inference."""

    def __init__(self, max_waiters: int, wait_seconds: float, *, job_wait_seconds: float = 300,
                 foreground_burst: int = 3, short_asr_burst: int = 2, interactive_grace: float = 0,
                 full_tts_wait_seconds: float | None = None):
        wait_limits = (wait_seconds, job_wait_seconds, interactive_grace, full_tts_wait_seconds)
        if min(max_waiters, foreground_burst, short_asr_burst) < 0 or any(
            not math.isfinite(value) or value < 0 for value in wait_limits if value is not None
        ):
            raise ValueError("Inference queue limits must be finite and non-negative")
        self.max_waiters = max_waiters
        self.wait_seconds = wait_seconds
        self.job_wait_seconds = job_wait_seconds
        self.foreground_burst = foreground_burst
        self.short_asr_burst = short_asr_burst
        self.interactive_grace = interactive_grace
        self.full_tts_wait_seconds = full_tts_wait_seconds
        self._ready = Condition()
        self._waiting = deque()
        self._active = False
        self._last_kind = None
        self._foreground_passes = 0
        self._short_asr_passes = 0
        self._stream_passed = False
        self._interactive_until = 0.0

    def _prioritize_stream(self, first, foreground, now):
        if (not self.interactive_grace or self._stream_passed or first.kind != "tts"
                or first.streaming or first.deadline - now <= 0.5):
            return first
        return next((waiter for waiter in foreground if waiter.streaming), first)

    def _next_waiter(self, now):
        batch = next((waiter for waiter in self._waiting if waiter.background), None)
        foreground = [waiter for waiter in self._waiting if not waiter.background]
        if batch is not None and (not foreground or self._foreground_passes >= self.foreground_burst):
            return batch
        if now < self._interactive_until:
            return next((waiter for waiter in foreground if self.short_asr_burst and waiter.short_asr), None)
        if self.short_asr_burst:
            first_asr = next((waiter for waiter in foreground if waiter.kind == "asr"), None)
            first_tts = next((waiter for waiter in foreground if waiter.kind == "tts"), None)
            if first_asr is not None and first_asr.short_asr and first_tts is not None:
                # Leave time for the waiting TTS to enter before its queue deadline.
                if self._short_asr_passes >= self.short_asr_burst or first_tts.deadline - now <= 0.5:
                    return self._prioritize_stream(first_tts, foreground, now)
                return first_asr
        first = foreground[0]
        if first.kind is not None and first.kind == self._last_kind:
            first = next((waiter for waiter in foreground if waiter.kind not in (None, first.kind)), first)
        return self._prioritize_stream(first, foreground, now)

    @contextmanager
    def slot(self, *, kind: str | None = None, background: bool = False, short_asr: bool = False,
             streaming: bool = False, deadline: float | None = None, stop: Event | None = None):
        started = perf_counter()
        with self._ready:
            if stop is not None and stop.is_set():
                raise self._busy()
            foreground_tts = not background and kind == "tts"
            wait_seconds = self.job_wait_seconds if background else self.wait_seconds
            if foreground_tts and not streaming and wait_seconds > 0 and self.full_tts_wait_seconds is not None:
                wait_seconds = self.full_tts_wait_seconds
            grace = min(self.interactive_grace, wait_seconds / 2)
            hold = foreground_tts and grace > 0 and self.max_waiters > 1
            if self._active or self._waiting or hold:
                # Reserve one additional waiting position for the job runner.
                limit = 1 if background else self.max_waiters
                waiting = sum(waiter.background == background for waiter in self._waiting)
                if wait_seconds == 0 or waiting >= limit:
                    record_stage("queue", started, "full")
                    raise self._busy()
                now = monotonic()
                wait_until = now + wait_seconds
                if deadline is not None:
                    wait_until = min(deadline, wait_until)
                if hold and not self._active and not self._waiting:
                    # Give a concurrent short ASR request time to finish decoding.
                    self._interactive_until = min(now + grace, now + max(0, wait_until - now) / 2)
                position = Waiter(kind, background, wait_until, short_asr, streaming)
                if background:
                    self._foreground_passes = 0
                self._waiting.append(position)
                try:
                    while True:
                        if stop is not None and stop.is_set():
                            record_stage("queue", started, "canceled")
                            raise self._busy()
                        now = monotonic()
                        remaining = wait_until - now
                        if remaining <= 0:
                            record_stage("queue", started, "timeout")
                            raise self._busy()
                        if not self._active and self._next_waiter(now) is position:
                            break
                        if not self._active and now < self._interactive_until:
                            remaining = min(remaining, self._interactive_until - now)
                        self._ready.wait(min(remaining, 0.1) if stop is not None else remaining)
                finally:
                    self._waiting.remove(position)
                    self._ready.notify_all()
            self._active = True
            self._interactive_until = 0.0
            if background:
                self._foreground_passes = 0
            else:
                self._last_kind = kind
                waiting_tts = any(waiter.kind == "tts" for waiter in self._waiting)
                if self.interactive_grace:
                    waiting_full_tts = any(waiter.kind == "tts" and not waiter.streaming for waiter in self._waiting)
                    if (kind == "tts" and not streaming) or not waiting_full_tts:
                        self._stream_passed = False
                    elif streaming:
                        self._stream_passed = True
                if kind == "tts" or not waiting_tts:
                    self._short_asr_passes = 0
                elif short_asr:
                    self._short_asr_passes += 1
                self._foreground_passes = self._foreground_passes + 1 if any(
                    waiter.background for waiter in self._waiting
                ) else 0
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


ASR_JOB_WAIT_SECONDS = float(os.getenv("ASR_JOB_WAIT_SECONDS", "300"))
_full_tts_wait_setting = os.getenv("INFERENCE_FULL_TTS_WAIT_SECONDS")
_inference_queue = InferenceQueue(
    max_waiters=int(os.getenv("INFERENCE_MAX_WAITERS", "3")),
    wait_seconds=float(os.getenv("INFERENCE_WAIT_SECONDS", "8")),
    job_wait_seconds=ASR_JOB_WAIT_SECONDS,
    foreground_burst=int(os.getenv("INFERENCE_FOREGROUND_BURST", "3")),
    short_asr_burst=int(os.getenv("INFERENCE_SHORT_ASR_BURST", "2")),
    interactive_grace=float(os.getenv("INFERENCE_INTERACTIVE_GRACE_SECONDS", "0")),
    full_tts_wait_seconds=float(_full_tts_wait_setting) if _full_tts_wait_setting is not None else None,
)
inference_slot = _inference_queue.slot
