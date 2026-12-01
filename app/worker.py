"""Own the single model process and recover it after an execution timeout."""

import logging
import math
import multiprocessing
import os
from dataclasses import dataclass, replace
from queue import Empty, Queue
from threading import Event, Lock, Thread
from time import monotonic

from app.telemetry import request_id

logger = logging.getLogger("uvicorn.error.service")


class WorkerUnavailable(RuntimeError):
    pass


class TTSOnCooldown(WorkerUnavailable):
    def __init__(self, retry_after: int):
        super().__init__("TTS is cooling down after repeated execution timeouts")
        self.retry_after = retry_after


class WorkerTimeout(TimeoutError):
    pass


class ModelFailure(RuntimeError):
    pass


@dataclass(frozen=True)
class WorkerHealth:
    state: str = "stopped"
    cuda_available: bool = False
    diarization: bool = False
    tts: str = "cold"
    recovery_attempt: int = 0


def serve_models(connection):
    # Imports stay in the child so the HTTP process does not load GPU models.
    import torch

    from app.asr.service import get_asr_service
    from app.tts.service import TTSUnavailable, get_tts_service, tts_status

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    with connection:
        while True:
            try:
                operation, arguments, identifier = connection.recv()
            except EOFError:
                return
            token = request_id.set(identifier)
            try:
                if operation == "boot":
                    asr = get_asr_service()
                    result = {"cuda_available": torch.cuda.is_available(), "diarization": asr.diarization}
                elif operation == "asr":
                    result = get_asr_service().recognize(**arguments)
                elif operation == "tts":
                    result = get_tts_service().synthesize(**arguments)
                elif operation == "warmup":
                    get_tts_service(warm_up=True)
                    result = None
                else:
                    raise ValueError("Unknown worker operation")
                reply = ("ok", result, tts_status())
            except TTSUnavailable:
                reply = ("unavailable", "TTSUnavailable", tts_status())
            except Exception as exc:
                logger.error(
                    "request_id=%s operation=%s outcome=%s", identifier, operation, type(exc).__name__,
                )
                reply = ("error", type(exc).__name__, tts_status())
            finally:
                request_id.reset(token)
            connection.send(reply)


class InferenceWorker:
    def __init__(
        self, *, startup_seconds: float, execution_seconds: float, recovery_attempts: int = 3,
        recovery_backoff_seconds: float = 2, tts_timeout_threshold: int = 2,
        tts_timeout_window_seconds: float = 300, tts_cooldown_seconds: float = 120, target=serve_models,
    ):
        durations = (
            startup_seconds, execution_seconds, recovery_backoff_seconds,
            tts_timeout_window_seconds, tts_cooldown_seconds,
        )
        if any(not math.isfinite(seconds) or seconds <= 0 for seconds in durations):
            raise ValueError("Worker time limits must be finite and positive")
        if recovery_attempts < 1 or tts_timeout_threshold < 1:
            raise ValueError("Worker retry and timeout thresholds must be positive")
        self.startup_seconds = startup_seconds
        self.execution_seconds = execution_seconds
        self.recovery_attempts = recovery_attempts
        self.recovery_backoff_seconds = recovery_backoff_seconds
        self.tts_timeout_threshold = tts_timeout_threshold
        self.tts_timeout_window_seconds = tts_timeout_window_seconds
        self.tts_cooldown_seconds = tts_cooldown_seconds
        self._target = target
        self._process = None
        self._connection = None
        self._health = WorkerHealth()
        self._lock = Lock()
        self._closing = Event()
        self._recovery = None
        self._reset_tts_timeouts()

    def _reset_tts_timeouts(self):
        self._tts_timeouts = 0
        self._last_tts_timeout = 0.0
        self._tts_cooldown_until: float | None = 0.0

    def tts_retry_after(self) -> int:
        deadline = self._tts_cooldown_until
        if deadline is None:
            return math.ceil(self.tts_cooldown_seconds)
        return max(0, math.ceil(deadline - monotonic()))

    def _record_tts_timeout(self):
        now = monotonic()
        if now - self._last_tts_timeout > self.tts_timeout_window_seconds:
            self._tts_timeouts = 0
        self._last_tts_timeout = now
        self._tts_timeouts += 1
        if self._tts_timeouts >= self.tts_timeout_threshold:
            # Block TTS now, but start the cooldown clock once ASR is available again.
            self._tts_cooldown_until = None
            logger.warning("TTS cooling down after %d timeouts", self._tts_timeouts)

    def health(self) -> WorkerHealth:
        current = self._health
        process = self._process
        if current.state == "ready" and process is not None and not process.is_alive():
            # A health probe can notice an idle worker exit before the next inference.
            if self._lock.acquire(blocking=False):
                try:
                    if self._health is current and not self._closing.is_set():
                        self._schedule_recovery()
                finally:
                    self._lock.release()
            return self._health if self._health is not current else WorkerHealth(state="recovering")
        return current

    def start(self):
        with self._lock:
            self._closing.clear()
            try:
                self._start_locked()
            except Exception:
                self._health = WorkerHealth(state="failed")
                raise

    def _start_locked(self):
        if self._health.state == "ready":
            return
        if self._process is not None:
            self._stop_locked()
        if self._health.state != "recovering":
            self._health = WorkerHealth(state="starting")
        context = multiprocessing.get_context("spawn")
        parent, child = context.Pipe()
        process = context.Process(target=self._target, args=(child,), name="speech-inference", daemon=True)
        try:
            process.start()
        except Exception:
            parent.close()
            raise
        finally:
            child.close()
        self._process = process
        self._connection = parent
        try:
            status, result, tts = self._exchange("boot", {}, self.startup_seconds)
            if status != "ok":
                raise WorkerUnavailable(f"ASR startup failed: {result}")
            if self._tts_cooldown_until is None:
                self._tts_cooldown_until = monotonic() + self.tts_cooldown_seconds
            self._health = WorkerHealth(state="ready", tts=tts, **result)
        except Exception:
            self._stop_locked()
            raise

    def _exchange(self, operation: str, arguments: dict, seconds: float):
        connection = self._connection
        identifier = request_id.get()
        replies = Queue(maxsize=1)

        def transfer():
            try:
                connection.send((operation, arguments, identifier))
                replies.put((True, connection.recv()))
            except Exception as exc:
                replies.put((False, exc))

        # Even a stalled send or a partially received reply is subject to the deadline.
        deadline = monotonic() + seconds
        Thread(target=transfer, name="model-ipc", daemon=True).start()
        while not self._closing.is_set():
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise WorkerTimeout(f"{operation} exceeded its execution deadline")
            try:
                ok, reply = replies.get(timeout=min(remaining, 0.2))
            except Empty:
                continue
            if not ok:
                raise WorkerUnavailable("Model process disconnected") from reply
            return reply
        raise WorkerUnavailable("Model process is shutting down")

    def call(self, operation: str, **arguments):
        is_tts = operation in ("tts", "warmup")
        retry_after = self.tts_retry_after() if is_tts else 0
        if retry_after:
            raise TTSOnCooldown(retry_after)
        if self.health().state != "ready":
            raise WorkerUnavailable("Model process is unavailable")
        with self._lock:
            retry_after = self.tts_retry_after() if is_tts else 0
            if retry_after:
                raise TTSOnCooldown(retry_after)
            if self._health.state != "ready" or self._closing.is_set():
                raise WorkerUnavailable("Model process is unavailable")
            tts = self._health.tts
            if is_tts and tts in ("cold", "failed"):
                self._health = replace(self._health, tts="loading")
            try:
                status, result, tts = self._exchange(operation, arguments, self.execution_seconds)
            except (WorkerTimeout, WorkerUnavailable) as exc:
                if not self._closing.is_set():
                    if is_tts and isinstance(exc, WorkerTimeout):
                        self._record_tts_timeout()
                    self._schedule_recovery()
                raise
            self._health = replace(self._health, tts=tts)
            if status == "unavailable":
                raise WorkerUnavailable(str(result))
            if status == "error":
                raise ModelFailure(str(result))
            if is_tts:
                self._reset_tts_timeouts()
            return result

    def _schedule_recovery(self):
        self._health = WorkerHealth(state="recovering", tts="recovering")
        self._recovery = Thread(target=self._recover, name="model-recovery", daemon=True)
        self._recovery.start()

    def _recover(self):
        delay = min(self.recovery_backoff_seconds, 30)
        for attempt in range(1, self.recovery_attempts + 1):
            with self._lock:
                if self._closing.is_set():
                    return
                self._health = replace(self._health, recovery_attempt=attempt)
                try:
                    self._start_locked()
                except Exception as exc:
                    logger.warning(
                        "Model process recovery attempt %d/%d failed: %s",
                        attempt, self.recovery_attempts, type(exc).__name__,
                    )
                else:
                    logger.info("Model process recovered on attempt %d", attempt)
                    return
                if attempt == self.recovery_attempts:
                    if self._tts_cooldown_until is None:
                        self._tts_cooldown_until = 0.0
                    self._health = WorkerHealth(state="failed", tts="failed", recovery_attempt=attempt)
                    return
            if self._closing.wait(delay):
                return
            delay = min(delay * 2, 30)

    def _stop_locked(self):
        process = self._process
        if process is not None:
            if process.is_alive():
                process.terminate()
                process.join(timeout=2)
            if process.is_alive():
                process.kill()
                process.join(timeout=2)
            if process.is_alive():
                raise WorkerUnavailable("Previous model process is still running")
            process.join()
        if self._connection is not None:
            self._connection.close()
        self._connection = None
        self._process = None

    def close(self):
        self._closing.set()
        with self._lock:
            self._health = WorkerHealth()
            self._stop_locked()
            self._reset_tts_timeouts()
        if self._recovery is not None:
            self._recovery.join()
            self._recovery = None


worker = InferenceWorker(
    startup_seconds=float(os.getenv("INFERENCE_STARTUP_SECONDS", "180")),
    execution_seconds=float(os.getenv("INFERENCE_EXECUTION_SECONDS", "120")),
    recovery_attempts=int(os.getenv("INFERENCE_RECOVERY_ATTEMPTS", "3")),
    recovery_backoff_seconds=float(os.getenv("INFERENCE_RECOVERY_BACKOFF_SECONDS", "2")),
    tts_timeout_threshold=int(os.getenv("TTS_TIMEOUT_THRESHOLD", "2")),
    tts_timeout_window_seconds=float(os.getenv("TTS_TIMEOUT_WINDOW_SECONDS", "300")),
    tts_cooldown_seconds=float(os.getenv("TTS_COOLDOWN_SECONDS", "120")),
)
