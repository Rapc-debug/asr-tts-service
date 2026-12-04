"""Own the single model process and recover it after an execution timeout."""

import logging
import math
import multiprocessing
import os
from collections import deque
from contextlib import closing
from dataclasses import dataclass, replace
from queue import Empty, Full, Queue
from threading import Event, Lock, Thread
from time import monotonic, perf_counter, perf_counter_ns

from app.telemetry import record_gpu_snapshot, request_id

logger = logging.getLogger("uvicorn.error.service")
TTS_OPERATIONS = ("tts", "tts_stream", "tts_prepare", "warmup")
TTS_CANCEL = "cancel_tts"
TTS_INPUT = "tts_text_delta"


class WorkerUnavailable(RuntimeError):
    pass


class WorkerNotReady(WorkerUnavailable):
    """The worker rejected a call before sending it to the model process."""


class TTSOnCooldown(WorkerUnavailable):
    def __init__(self, retry_after: int):
        super().__init__("TTS is cooling down after repeated execution timeouts")
        self.retry_after = retry_after


class TTSInitializationUnavailable(WorkerUnavailable):
    def __init__(self, retry_at, *, attempted):
        super().__init__("TTS initialization is unavailable")
        self.retry_at = retry_at
        self.attempted = attempted


class WorkerTimeout(TimeoutError):
    pass


class WorkerRequestTimeout(WorkerTimeout):
    """The model reached a safe stop and can serve the next request."""


class WorkerRequestCanceled(RuntimeError):
    """The model acknowledged cancellation and released its request state."""


class ModelFailure(RuntimeError):
    pass


@dataclass(frozen=True)
class WorkerHealth:
    state: str = "stopped"
    cuda_available: bool = False
    diarization: bool = False
    tts: str = "cold"
    recovery_attempt: int = 0
    initialization_retry_at: float = 0.0


def _progress_sender(connection, send_lock):
    active = True

    def report(name, event):
        with send_lock:
            if active:
                try:
                    connection.send(("progress", (name, event), None))
                except (OSError, EOFError):
                    pass

    def close():
        nonlocal active
        with send_lock:
            active = False

    return report, close


def _tts_cancel_checker(connection, identifier, pending_text=None):
    # Token decoding and the acoustic pipeline may both check for cancellation.
    read_lock = Lock()
    canceled = False

    def check():
        nonlocal canceled
        with read_lock:
            while not canceled and connection.poll():
                operation, payload, request = connection.recv()
                if request != identifier:
                    raise RuntimeError("Unexpected synthesis control message")
                if operation == TTS_CANCEL:
                    canceled = True
                elif operation == TTS_INPUT and pending_text is not None:
                    pending_text.extend(payload)
                else:
                    raise RuntimeError("Unexpected synthesis control message")
            return canceled

    return check


def _text_fragments(first, pending, canceled, deadline, closed, consumed):
    from app.tts.diagnostics import SynthesisCanceled, SynthesisDeadlineExceeded, check_canceled

    yield first
    while not closed.is_set():
        check_canceled(canceled)
        if monotonic() >= deadline:
            raise SynthesisDeadlineExceeded
        if not pending:
            closed.wait(0.02)
            continue
        fragment = pending.popleft()
        if fragment is None:
            consumed.set()
            return
        yield fragment
    raise SynthesisCanceled


def serve_models(connection):
    # Imports stay in the child so the HTTP process does not load GPU models.
    import torch

    from app.asr.service import get_asr_service
    from app.tts.diagnostics import SynthesisCanceled, SynthesisDeadlineExceeded, check_canceled
    from app.tts.service import TTSUnavailable, get_tts_service, tts_status

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    send_lock = Lock()
    with connection:
        while True:
            try:
                operation, arguments, identifier = connection.recv()
            except EOFError:
                return
            if operation in (TTS_CANCEL, TTS_INPUT):
                # In-flight controls can arrive after a synthesis error.
                continue
            token = request_id.set(identifier)
            progress, close_progress = _progress_sender(connection, send_lock) if operation in TTS_OPERATIONS else (None, None)
            try:
                canceled = None
                if operation in ("tts_prepare", "tts_stream", "tts"):
                    pending_text = deque() if operation == "tts_stream" and arguments.pop("incremental", False) else None
                    canceled = _tts_cancel_checker(connection, identifier, pending_text)
                    if pending_text is not None:
                        input_closed = Event()
                        input_consumed = Event()
                        arguments["text"] = _text_fragments(arguments["text"], pending_text, canceled,
                                                            arguments["deadline"], input_closed, input_consumed)
                        arguments["input_closed"] = input_closed
                    check_canceled(canceled)
                if operation == "boot":
                    asr = get_asr_service()
                    result = {"cuda_available": torch.cuda.is_available(), "diarization": asr.diarization}
                elif operation == "asr":
                    result = get_asr_service().recognize(**arguments)
                elif operation == "tts_prepare":
                    result = get_tts_service(progress=progress).prepare_wav(**arguments, progress=progress)
                    check_canceled(canceled)
                elif operation == "tts":
                    started = perf_counter()
                    model = get_tts_service(progress=progress)
                    timings = {"tts_model_ready": (perf_counter() - started) * 1000}
                    result = model.synthesize(**arguments, timings=timings, progress=progress, canceled=canceled)
                    result["_worker_ms"] = (perf_counter() - started) * 1000
                    result["_timings"] = timings
                elif operation == "tts_stream":
                    trace_chunks = arguments.pop("trace_chunks", False)
                    with closing(get_tts_service(progress=progress).stream_pcm(
                        **arguments, progress=progress, canceled=canceled,
                    )) as chunks:
                        for chunk in chunks:
                            if trace_chunks:
                                chunk = (*chunk, perf_counter_ns())
                            with send_lock:
                                connection.send(("chunk", chunk, tts_status()))
                    if pending_text is not None and not input_consumed.is_set():
                        check_canceled(canceled)
                        raise ModelFailure("TTS stream ended before consuming all text")
                    result = None
                elif operation == "warmup":
                    get_tts_service(warm_up=True, progress=progress)
                    result = None
                else:
                    raise ValueError("Unknown worker operation")
                reply = ("ok", result, tts_status())
            except SynthesisCanceled:
                reply = ("canceled", None, tts_status())
            except SynthesisDeadlineExceeded:
                reply = ("deadline", None, tts_status())
            except TTSUnavailable as exc:
                if exc.retry_at:
                    reply = ("init_failed" if exc.attempted else "init_deferred", exc.retry_at, tts_status())
                else:
                    reply = ("unavailable", "TTSUnavailable", tts_status())
            except Exception as exc:
                logger.error(
                    "request_id=%s operation=%s outcome=%s", identifier, operation, type(exc).__name__,
                )
                reply = ("error", type(exc).__name__, tts_status())
            finally:
                if close_progress is not None:
                    close_progress()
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
        self._preload_retry_thread = None
        self._retry_scheduled = False
        self._preload_on_recovery = False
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

    def wait_until_ready(self, deadline: float, *, stop: Event | None = None):
        while not self._closing.is_set() and (stop is None or not stop.is_set()):
            state = self.health().state
            if state == "ready":
                return
            remaining = deadline - monotonic()
            if state not in ("starting", "recovering") or remaining <= 0:
                break
            self._closing.wait(min(remaining, 0.1))
            if monotonic() >= deadline:
                break
        raise WorkerNotReady("Model process did not become ready within the wait budget")

    def start(self, *, preload_on_recovery=False):
        with self._lock:
            self._closing.clear()
            self._preload_on_recovery = preload_on_recovery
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
            self._retry_scheduled = False
        except Exception:
            self._stop_locked()
            raise

    def _exchange(self, operation: str, arguments: dict, seconds: float):
        with closing(self._messages(operation, arguments, seconds)) as messages:
            return next(messages)

    def _messages(self, operation: str, arguments: dict, seconds: float, *, stop: Event | None = None,
                  text_updates: Queue | None = None):
        connection = self._connection
        identifier = request_id.get()
        replies = Queue(maxsize=1)
        stopped = Event()

        def enqueue(ok, reply):
            while not stopped.is_set():
                try:
                    replies.put((ok, reply), timeout=0.2)
                    return True
                except Full:
                    continue
            return False

        def transfer():
            try:
                connection.send((operation, model_arguments, identifier))
                cancel_sent = False
                while not stopped.is_set():
                    if stop is not None:
                        if not cancel_sent and stop.is_set():
                            connection.send((TTS_CANCEL, {}, identifier))
                            cancel_sent = True
                        if text_updates is not None and not cancel_sent:
                            batch = []
                            while True:
                                try:
                                    batch.append(text_updates.get_nowait())
                                except Empty:
                                    break
                            if batch:
                                connection.send((TTS_INPUT, batch, identifier))
                        if not connection.poll(0.05):
                            continue
                    reply = connection.recv()
                    if not enqueue(True, reply) or reply[0] not in ("chunk", "progress"):
                        return
            except Exception as exc:
                enqueue(False, exc)

        # Even a stalled send or a partially received reply is subject to the deadline.
        started = last_at = monotonic()
        deadline = started + seconds
        model_arguments = arguments
        if operation in ("tts", "tts_stream"):
            # Let an advancing synthesis stop at a token boundary before the
            # parent must terminate a stalled worker at the hard deadline.
            model_arguments = {**arguments, "deadline": deadline - min(2, seconds / 10)}
        sample_gpu = operation in TTS_OPERATIONS and self._health.cuda_available
        snapshot_at = deadline - min(2.5, seconds / 2)
        sampled_before_timeout = False
        active_phases = {}
        last_phase, last_event = "-", "-"

        def sample(trigger):
            Thread(target=record_gpu_snapshot, args=(identifier, operation, perf_counter(), trigger),
                   name="gpu-timeout-snapshot", daemon=True).start()

        Thread(target=transfer, name="model-ipc", daemon=True).start()
        try:
            while not self._closing.is_set():
                now = monotonic()
                remaining = deadline - now
                if remaining <= 0:
                    if operation in TTS_OPERATIONS:
                        logger.warning(
                            "request_id=%s stage=model_timeout operation=%s active_phases=%s "
                            "last_phase=%s last_event=%s idle_ms=%.1f",
                            identifier, operation, ",".join(active_phases) or "-",
                            last_phase, last_event, (monotonic() - last_at) * 1000,
                        )
                        if sample_gpu:
                            sample("at_timeout")
                    raise WorkerTimeout(f"{operation} exceeded its execution deadline")
                if sample_gpu and not sampled_before_timeout and now >= snapshot_at:
                    sampled_before_timeout = True
                    sample("before_deadline")
                try:
                    ok, reply = replies.get(timeout=min(remaining, 0.2))
                except Empty:
                    continue
                if not ok:
                    raise WorkerUnavailable("Model process disconnected") from reply
                if reply[0] == "progress":
                    last_phase, last_event = reply[1]
                    last_at = monotonic()
                    if last_event == "started":
                        active_phases[last_phase] = None
                    else:
                        active_phases.pop(last_phase, None)
                    logger.info("request_id=%s stage=tts_progress operation=%s phase=%s event=%s elapsed_ms=%.1f",
                                identifier, operation, last_phase, last_event, (last_at - started) * 1000)
                    continue
                yield reply
                if reply[0] != "chunk":
                    return
            raise WorkerUnavailable("Model process is shutting down")
        finally:
            stopped.set()

    def call(self, operation: str, *, deadline: float | None = None, reset_tts_timeouts: bool = True,
             stop: Event | None = None, expected_process=None, **arguments):
        result, = self._execute(
            operation, arguments, deadline=deadline, reset_tts_timeouts=reset_tts_timeouts, stop=stop,
            expected_process=expected_process,
        )
        return result

    def stream(self, *, stop: Event | None = None, text_updates: Queue | None = None, **arguments):
        if text_updates is not None:
            arguments["incremental"] = True
        return self._execute("tts_stream", arguments, stop=stop if stop is not None else Event(),
                             text_updates=text_updates)

    def _execute(self, operation: str, arguments: dict, *, stop: Event | None = None,
                 deadline: float | None = None, reset_tts_timeouts: bool = True, text_updates: Queue | None = None,
                 expected_process=None):
        is_tts = operation in TTS_OPERATIONS
        retry_after = self.tts_retry_after() if is_tts else 0
        if retry_after:
            raise TTSOnCooldown(retry_after)
        if self.health().state != "ready":
            raise WorkerNotReady("Model process is unavailable")
        with self._lock:
            if expected_process is not None and self._process is not expected_process:
                raise WorkerNotReady("Model process has been replaced")
            retry_after = self.tts_retry_after() if is_tts else 0
            if retry_after:
                raise TTSOnCooldown(retry_after)
            if self._health.state != "ready" or self._closing.is_set():
                raise WorkerNotReady("Model process is unavailable")
            retry_at = self._health.initialization_retry_at
            if is_tts and monotonic() < retry_at:
                raise TTSInitializationUnavailable(retry_at, attempted=False)
            seconds = self.execution_seconds
            if deadline is not None:
                seconds = min(seconds, deadline - monotonic())
                if seconds <= 0:
                    raise WorkerRequestTimeout("The request deadline expired before model admission")
            tts = self._health.tts
            if is_tts and tts in ("cold", "failed"):
                self._health = replace(self._health, tts="loading")
            discarded = False
            with closing(self._messages(operation, arguments, seconds, stop=stop, text_updates=text_updates)) as replies:
                while True:
                    try:
                        status, result, tts = next(replies)
                    except (WorkerTimeout, WorkerUnavailable) as exc:
                        if not self._closing.is_set():
                            if is_tts and isinstance(exc, WorkerTimeout):
                                self._record_tts_timeout()
                            self._schedule_recovery(after_warmup=operation == "warmup")
                        if discarded:
                            return
                        raise
                    if is_tts and tts == "ready" and self._health.tts == "loading":
                        # The child may have loaded a repaired speaker configuration.
                        from app.tts.service import invalidate_speaker_references
                        invalidate_speaker_references()
                    retry_at = self._health.initialization_retry_at if tts == "failed" else 0.0
                    if status in ("init_failed", "init_deferred"):
                        retry_at = result
                    self._health = replace(self._health, tts=tts, initialization_retry_at=retry_at)
                    if status != "chunk":
                        break
                    if not discarded:
                        try:
                            yield result
                        except GeneratorExit:
                            # Keep the slot until the child acknowledges that it has cleaned up.
                            if stop is not None:
                                stop.set()
                            discarded = True
            if status == "ok" and is_tts and operation != "tts_prepare" and reset_tts_timeouts:
                self._reset_tts_timeouts()
            if discarded:
                return
            if status == "canceled":
                if operation == "tts_stream":
                    return
                raise WorkerRequestCanceled("TTS stopped after the client disconnected")
            if status == "deadline":
                raise WorkerRequestTimeout("TTS stopped before the execution deadline")
            if status in ("init_failed", "init_deferred"):
                if self._preload_on_recovery and not self._retry_scheduled:
                    self._retry_scheduled = True
                    self._preload_retry_thread = Thread(
                        target=self._warm_when_idle, args=(self._process,), kwargs={"retry_failed": True},
                        name="tts-preload-retry", daemon=True,
                    )
                    self._preload_retry_thread.start()
                raise TTSInitializationUnavailable(result, attempted=status == "init_failed")
            if status == "unavailable":
                raise WorkerUnavailable(str(result))
            if status == "error":
                raise ModelFailure(str(result))
            if operation != "tts_stream":
                yield result

    def _schedule_recovery(self, *, after_warmup=False):
        self._health = WorkerHealth(state="recovering", tts="recovering")
        self._recovery = Thread(target=self._recover, args=(self._preload_on_recovery and not after_warmup,),
                                name="model-recovery", daemon=True)
        self._recovery.start()

    def _recover(self, preload):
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
                    recovered_process = self._process
                    break
                if attempt == self.recovery_attempts:
                    if self._tts_cooldown_until is None:
                        self._tts_cooldown_until = 0.0
                    self._health = WorkerHealth(state="failed", tts="failed", recovery_attempt=attempt)
                    return
            if self._closing.wait(delay):
                return
            delay = min(delay * 2, 30)
        if preload:
            self._warm_when_idle(recovered_process)

    def _warm_when_idle(self, recovered_process, *, retry_failed=False):
        from fastapi import HTTPException
        from app.inference import inference_slot

        # A failed load can be retried twice per child. Waiting for an idle
        # slot or for a foreground load to finish does not spend an attempt.
        target_state = "failed" if retry_failed else "cold"
        attempts = 2 if retry_failed else 1
        delay = max(0, self._health.initialization_retry_at - monotonic()) if retry_failed else 0.25
        while attempts and not self._closing.wait(delay):
            delay = 0.25
            if self._process is not recovered_process or self._health.state != "ready":
                return
            if self._health.tts == "loading":
                continue
            if self._health.tts != target_state:
                return
            remaining = self._health.initialization_retry_at - monotonic()
            if remaining > 0:
                delay = remaining
                continue
            if self.tts_retry_after():
                continue
            try:
                with inference_slot(kind="tts", idle_only=True):
                    if self._health.tts != target_state or self._process is not recovered_process:
                        continue
                    self.call("warmup", reset_tts_timeouts=False, expected_process=recovered_process)
                return
            except HTTPException:
                continue  # No place in the foreground queue is consumed.
            except TTSInitializationUnavailable as exc:
                if exc.attempted:
                    attempts -= 1
                    logger.warning("TTS warmup initialization failed")
                delay = max(0, exc.retry_at - monotonic())
            except TTSOnCooldown as exc:
                delay = exc.retry_after
            except (WorkerUnavailable, WorkerTimeout, ModelFailure) as exc:
                logger.warning("TTS warmup failed: %s", type(exc).__name__)
                return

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
        if self._preload_retry_thread is not None:
            self._preload_retry_thread.join()
            self._preload_retry_thread = None


worker = InferenceWorker(
    startup_seconds=float(os.getenv("INFERENCE_STARTUP_SECONDS", "180")),
    execution_seconds=float(os.getenv("INFERENCE_EXECUTION_SECONDS", "120")),
    recovery_attempts=int(os.getenv("INFERENCE_RECOVERY_ATTEMPTS", "3")),
    recovery_backoff_seconds=float(os.getenv("INFERENCE_RECOVERY_BACKOFF_SECONDS", "2")),
    tts_timeout_threshold=int(os.getenv("TTS_TIMEOUT_THRESHOLD", "2")),
    tts_timeout_window_seconds=float(os.getenv("TTS_TIMEOUT_WINDOW_SECONDS", "300")),
    tts_cooldown_seconds=float(os.getenv("TTS_COOLDOWN_SECONDS", "120")),
)
