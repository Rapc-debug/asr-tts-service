import os
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Lock
from time import monotonic, sleep
from unittest import TestCase
from unittest.mock import MagicMock, Mock, patch

from app.telemetry import request_id
from app.worker import (
    TTS_CANCEL, InferenceWorker, ModelFailure, TTSInitializationUnavailable, TTSOnCooldown, WorkerHealth, WorkerNotReady,
    WorkerRequestCanceled, WorkerRequestTimeout, WorkerTimeout, WorkerUnavailable, _progress_sender,
)


def fake_model_process(connection, boot_log=None, failing_boots=(), cuda=False, crash_on_warmup=False,
                       initialization_failures=None):
    attempts = 0
    with connection:
        while True:
            operation, arguments, identifier = connection.recv()
            if operation == TTS_CANCEL:
                continue
            if operation == "tts" and arguments.get("diagnostic_hang"):
                for phase, event in (("tts_tokens", "started"), ("tts_flow", "started"),
                                     ("tts_flow", "finished"), ("tts_vocoder", "started")):
                    connection.send(("progress", (phase, event), None))
                sleep(60)
            if operation in ("tts", "tts_stream") and arguments.get("stop_at_deadline"):
                if arguments.get("emit_chunk"):
                    connection.send(("chunk", (24000, b"ab"), "ready"))
                sleep(max(0, arguments["deadline"] - monotonic()))
                connection.send(("deadline", None, "ready"))
                continue
            if operation == "hang" or operation == "tts" and arguments.get("hang"):
                sleep(60)
            if operation == "exit" or (crash_on_warmup and operation == "warmup"):
                os._exit(7)
            if initialization_failures is not None:
                if operation in ("tts", "warmup"):
                    attempts += 1
                    if attempts <= initialization_failures:
                        connection.send(("init_failed", monotonic() + .03, "failed"))
                    else:
                        connection.send(("ok", None, "ready"))
                    continue
                if operation == "attempts":
                    connection.send(("ok", attempts, "ready" if attempts > initialization_failures else "failed"))
                    continue
            if operation == "tts" and arguments.get("wait_for_cancel"):
                connection.send(("progress", ("tts_tokens", "started"), None))
                assert connection.recv() == (TTS_CANCEL, {}, identifier)
                connection.send(("canceled", None, "ready"))
                continue
            if operation == "tts_stream":
                connection.send(("progress", ("tts_tokens", "started"), None))
                if arguments.get("wait_for_cancel"):
                    if arguments.get("emit_chunk"):
                        connection.send(("chunk", (24000, b"\x01\x00"), "ready"))
                    assert connection.recv() == (TTS_CANCEL, {}, identifier)
                    connection.send(("canceled", None, "ready"))
                    continue
                connection.send(("chunk", (24000, b"\x01\x00"), "ready"))
                if arguments.get("token_error"):
                    connection.send(("progress", ("tts_tokens", "RuntimeError"), None))
                    connection.send(("error", "TokenGenerationError", "ready"))
                    continue
                if arguments.get("hang"):
                    sleep(60)
                connection.send(("chunk", (24000, b"\x02\x00"), "ready"))
                connection.send(("progress", ("tts_tokens", "finished"), None))
                connection.send(("ok", None, "ready"))
                continue
            if operation == "boot" and boot_log is not None:
                count = int(boot_log.read_text()) + 1
                boot_log.write_text(str(count))
                if count in failing_boots:
                    connection.send(("error", "RuntimeError", "disabled"))
                    continue
            result = {"cuda_available": cuda, "diarization": False} if operation == "boot" else os.getpid()
            cold = crash_on_warmup or initialization_failures is not None
            connection.send(("ok", result, "cold" if cold else "disabled"))


class WorkerTests(TestCase):
    def test_foreground_failures_extend_cooldown_without_spending_idle_retries(self):
        runtime = InferenceWorker(startup_seconds=2, execution_seconds=2)
        child = runtime._process = Mock()
        runtime._health = WorkerHealth(state="ready", tts="cold")
        now = 0
        requests = []

        def replies(operation, *args, **kwargs):
            requests.append((operation, now))
            if operation == "warmup" and now == 45:
                # A child-side admission deferral must not consume an attempt either.
                yield "init_deferred", 46, "failed"
            elif now < 61:
                yield "init_failed", now + 15, "failed"
            else:
                yield "ok", None, "ready"

        def wake(delay):
            nonlocal now
            now += delay
            if now in (15, 30):
                with self.assertRaises(TTSInitializationUnavailable) as failed:
                    runtime.call("tts")
                self.assertTrue(failed.exception.attempted)
                now += 1
                with self.assertRaises(TTSInitializationUnavailable) as deferred:
                    runtime.call("tts")
                self.assertFalse(deferred.exception.attempted)
                self.assertEqual(runtime.health().tts, "failed")
            return False

        with patch("app.worker.monotonic", side_effect=lambda: now), patch.object(runtime, "_messages", replies):
            with self.assertRaises(TTSInitializationUnavailable):
                runtime.call("tts")
            with patch.object(runtime._closing, "wait", side_effect=wake):
                runtime._warm_when_idle(child, retry_failed=True)
        self.assertEqual(requests, [("tts", 0), ("tts", 15), ("tts", 30), ("warmup", 45),
                                    ("warmup", 46), ("warmup", 61)])
        self.assertEqual(runtime.health().tts, "ready")
        self.assertEqual(runtime.health().initialization_retry_at, 0)

    def test_shutdown_interrupts_initialization_retry_deadline(self):
        runtime = InferenceWorker(startup_seconds=2, execution_seconds=2)
        child = runtime._process = Mock()
        runtime._health = WorkerHealth(state="ready", tts="failed", initialization_retry_at=monotonic()+300)
        with patch.object(runtime, "call") as warm, ThreadPoolExecutor(1) as pool:
            task = pool.submit(runtime._warm_when_idle, child, retry_failed=True)
            runtime._closing.set()
            task.result(timeout=1)
            warm.assert_not_called()

    def test_replacement_retries_failed_preload_without_a_synthesis_request(self):
        runtime = InferenceWorker(startup_seconds=20, execution_seconds=2,
                                  target=partial(fake_model_process, initialization_failures=1))
        self.addCleanup(runtime.close)
        runtime.start(preload_on_recovery=True)
        old = runtime._process
        with self.assertRaises(WorkerUnavailable):
            runtime.call("exit")
        runtime._recovery.join(20)
        runtime._preload_retry_thread.join(3)
        self.assertIsNot(runtime._process, old)
        self.assertEqual(runtime.health().tts, "ready")
        self.assertEqual(runtime.call("attempts"), 2)

    def test_soft_initialization_failure_retries_only_with_preload_and_within_budget(self):
        for failures, preload, operation, expected in [(1, True, "warmup", 2), (4, True, "tts", 3),
                                                      (1, False, "tts", 1)]:
            with self.subTest(failures=failures, preload=preload):
                runtime = InferenceWorker(startup_seconds=20, execution_seconds=2,
                                          target=partial(fake_model_process, initialization_failures=failures))
                try:
                    runtime.start(preload_on_recovery=preload)
                    process = runtime._process
                    with self.assertRaises(WorkerUnavailable):
                        runtime.call(operation)
                    if preload:
                        runtime._preload_retry_thread.join(3)
                        self.assertFalse(runtime._preload_retry_thread.is_alive())
                    self.assertEqual(runtime.health().tts, "ready" if expected > failures else "failed")
                    self.assertEqual(runtime.call("attempts"), expected)
                    self.assertIs(runtime._process, process)
                finally:
                    runtime.close()

    def test_failed_warmup_recovers_asr_without_scheduling_another_warmup(self):
        runtime = InferenceWorker(startup_seconds=20, execution_seconds=2,
                                  target=partial(fake_model_process, crash_on_warmup=True))
        self.addCleanup(runtime.close)
        runtime.start(preload_on_recovery=True)
        with patch.object(runtime, "_warm_when_idle") as warm:
            with self.assertRaises(WorkerUnavailable):
                runtime.call("warmup")
            runtime._recovery.join(20)
            self.assertEqual(runtime.health().state, "ready")
            self.assertEqual(runtime.call("pid"), runtime._process.pid)
            warm.assert_not_called()

    def test_recovery_preload_waits_for_cooldown_and_free_slot(self):
        from app.inference import inference_slot
        runtime = InferenceWorker(startup_seconds=2, execution_seconds=2)
        runtime._process = object()
        runtime._health = WorkerHealth(state="ready", tts="cold")
        runtime._tts_cooldown_until = monotonic() + 30
        with patch.object(runtime, "call") as warm, ThreadPoolExecutor(1) as pool:
            try:
                restoring = pool.submit(runtime._warm_when_idle, runtime._process)
                sleep(0.35)
                warm.assert_not_called()
                with inference_slot(kind="asr"):
                    runtime._tts_cooldown_until = 0
                    sleep(0.35)
                    warm.assert_not_called()
                restoring.result(timeout=2)
                warm.assert_called_once_with("warmup", reset_tts_timeouts=False, expected_process=runtime._process)
            finally:
                runtime._closing.set()

    def test_preload_skips_replaced_or_already_loaded_model(self):
        runtime = InferenceWorker(startup_seconds=2, execution_seconds=2)
        process = runtime._process = object()
        with patch.object(runtime, "call") as warm:
            runtime._health = WorkerHealth(state="ready", tts="cold")
            runtime._warm_when_idle(object())
            runtime._health = WorkerHealth(state="ready", tts="ready")
            runtime._warm_when_idle(process)
            warm.assert_not_called()

    def test_incremental_worker_requires_model_to_consume_input_end(self):
        from app.worker import serve_models, TTS_INPUT
        for consume_rest in (False, True):
            with self.subTest(consume_rest=consume_rest):
                connection = MagicMock()
                connection.recv.side_effect = [
                    ("tts_stream", {"incremental": True, "text": "first", "deadline": monotonic() + 3}, "turn"),
                    (TTS_INPUT, ["rest", None], "turn"), EOFError(),
                ]
                connection.poll.side_effect = [True, False, False, False]
                def stream(text, **kwargs):
                    self.assertEqual(next(text), "first")
                    if consume_rest:
                        self.assertEqual(list(text), ["rest"])
                    yield (24000, b"ab")
                model = Mock()
                model.stream_pcm.side_effect = stream
                with patch("app.tts.service.get_tts_service", return_value=model):
                    serve_models(connection)
                replies = [call.args[0][0] for call in connection.send.call_args_list]
                self.assertEqual(replies, ["chunk", "ok" if consume_rest else "error"])

    def test_active_wav_waits_for_cancellation_acknowledgement_and_keeps_the_worker(self):
        runtime = InferenceWorker(startup_seconds=20, execution_seconds=2, target=fake_model_process)
        self.addCleanup(runtime.close)
        runtime.start()
        pid = runtime.call("pid")
        stop = Event()
        with ThreadPoolExecutor(max_workers=1) as pool:
            wav = pool.submit(runtime.call, "tts", include_audio=True, wait_for_cancel=True, stop=stop)
            stop.set()
            with self.assertRaises(WorkerRequestCanceled):
                wav.result(timeout=2)
        self.assertEqual(runtime.call("asr"), pid)
        self.assertEqual(runtime.tts_retry_after(), 0)

    def test_finished_operation_cannot_send_late_progress_into_next_operation(self):
        connection = Mock()
        send_lock = Lock()
        prior, close_prior = _progress_sender(connection, send_lock)
        prior("tts_tokens", "started")
        close_prior()

        current, _ = _progress_sender(connection, send_lock)
        prior("tts_tokens", "finished")
        current("tts_generate", "started")

        self.assertEqual([entry.args[0] for entry in connection.send.call_args_list], [
            ("progress", ("tts_tokens", "started"), None),
            ("progress", ("tts_generate", "started"), None),
        ])

    def test_wait_for_ready_stops_at_deadline_or_terminal_state(self):
        runtime = InferenceWorker(startup_seconds=1, execution_seconds=1)
        runtime._health = WorkerHealth(state="recovering")
        with self.assertRaises(WorkerNotReady):
            runtime.wait_until_ready(monotonic() + 0.02)
        runtime._health = WorkerHealth(state="failed")
        with self.assertRaises(WorkerNotReady):
            runtime.wait_until_ready(monotonic() + 10)

    def _wait_out_recovery(self, runtime):
        deadline = monotonic() + 12
        while runtime.health().state == "recovering" and monotonic() < deadline:
            sleep(0.02)

    def _wait_for_ready(self, runtime):
        self._wait_out_recovery(runtime)
        self.assertEqual(runtime.health().state, "ready")

    def _start_with_boot_failures(self, failures, *, recovery_attempts=3, backoff=0.1):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        boot_log = Path(folder.name) / "boot_count"
        boot_log.write_text("0")
        target = partial(fake_model_process, boot_log=boot_log, failing_boots=failures)
        runtime = InferenceWorker(
            startup_seconds=20, execution_seconds=2, target=target,
            recovery_attempts=recovery_attempts, recovery_backoff_seconds=backoff,
        )
        self.addCleanup(runtime.close)
        runtime.start()
        return runtime, boot_log

    def test_timeout_replaces_process_and_accepts_next_request(self):
        runtime = InferenceWorker(startup_seconds=20, execution_seconds=0.45, target=fake_model_process)
        self.addCleanup(runtime.close)
        runtime.start()
        previous_pid = runtime.call("pid")
        start = monotonic()
        with self.assertRaises(WorkerTimeout):
            runtime.call("hang")
        self.assertLess(monotonic() - start, 2)
        self._wait_for_ready(runtime)
        self.assertNotEqual(runtime.call("pid"), previous_pid)

    def test_unexpected_child_exit_recovers(self):
        runtime = InferenceWorker(startup_seconds=20, execution_seconds=2, target=fake_model_process)
        self.addCleanup(runtime.close)
        runtime.start()
        previous_pid = runtime.call("pid")
        with self.assertRaises(WorkerUnavailable):
            runtime.call("exit")
        self._wait_for_ready(runtime)
        self.assertNotEqual(runtime.call("pid"), previous_pid)

    def test_tts_timeout_preserves_last_active_stages_and_recovers(self):
        runtime = InferenceWorker(startup_seconds=20, execution_seconds=0.6,
                                  target=partial(fake_model_process, cuda=True))
        self.addCleanup(runtime.close)
        runtime.start()
        previous_pid = runtime.call("pid")
        snapshot = Event()
        triggers = []

        def record_snapshot(_identifier, _operation, _requested, trigger):
            triggers.append(trigger)
            if len(triggers) == 2:
                snapshot.set()

        token = request_id.set("tts-diagnostic-test")
        try:
            with (self.assertLogs("uvicorn.error.service", level="INFO") as captured,
                  patch("app.worker.record_gpu_snapshot", side_effect=record_snapshot) as sample):
                with self.assertRaises(WorkerTimeout):
                    runtime.call("tts", diagnostic_hang=True)
                self.assertTrue(snapshot.wait(2))
                self._wait_for_ready(runtime)
                self.assertNotEqual(runtime.call("asr"), previous_pid)
            self.assertEqual(sample.call_args.args[:2], ("tts-diagnostic-test", "tts"))
            self.assertCountEqual(triggers, ["before_deadline", "at_timeout"])
        finally:
            request_id.reset(token)
        self.assertTrue(any("phase=tts_flow event=finished" in line for line in captured.output))
        self.assertTrue(any(
            "request_id=tts-diagnostic-test stage=model_timeout" in line
            and "active_phases=tts_tokens,tts_vocoder last_phase=tts_vocoder last_event=started" in line
            for line in captured.output
        ))

    def test_stream_close_drains_and_later_timeout_recovers(self):
        runtime = InferenceWorker(startup_seconds=20, execution_seconds=0.6, target=fake_model_process)
        self.addCleanup(runtime.close)
        runtime.start()
        previous_pid = runtime.call("pid")
        stream = runtime.stream()
        self.assertEqual(next(stream), (24000, b"\x01\x00"))
        stream.close()
        self.assertEqual(runtime.call("pid"), previous_pid)

        stream = runtime.stream(hang=True)
        self.assertEqual(next(stream), (24000, b"\x01\x00"))
        with self.assertRaises(WorkerTimeout):
            next(stream)
        self._wait_for_ready(runtime)
        self.assertNotEqual(runtime.call("pid"), previous_pid)

    def test_token_model_error_leaves_asr_available_in_the_same_worker(self):
        runtime = InferenceWorker(startup_seconds=20, execution_seconds=2, target=fake_model_process)
        self.addCleanup(runtime.close)
        runtime.start()
        pid = runtime.call("pid")
        stream = runtime.stream(token_error=True)
        self.assertEqual(next(stream), (24000, b"\x01\x00"))
        with self.assertRaisesRegex(ModelFailure, "TokenGenerationError"):
            next(stream)
        self.assertEqual(runtime.call("asr"), pid)
        self.assertEqual(runtime.tts_retry_after(), 0)

    def test_active_stream_is_canceled_before_and_after_first_audio_without_restart(self):
        runtime = InferenceWorker(startup_seconds=20, execution_seconds=2, target=fake_model_process)
        self.addCleanup(runtime.close)
        runtime.start()
        pid = runtime.call("pid")

        stop = Event()
        with ThreadPoolExecutor(max_workers=1) as executor:
            pending = executor.submit(list, runtime.stream(stop=stop, wait_for_cancel=True))
            stop.set()
            self.assertEqual(pending.result(timeout=1), [])
        self.assertEqual(runtime.call("asr"), pid)

        stream = runtime.stream(wait_for_cancel=True, emit_chunk=True)
        self.assertEqual(next(stream), (24000, b"\x01\x00"))
        stream.close()
        self.assertEqual(runtime.call("asr"), pid)
        self.assertEqual(runtime.tts_retry_after(), 0)

    def test_cooperative_synthesis_timeouts_keep_the_worker_before_and_after_audio(self):
        runtime = InferenceWorker(
            startup_seconds=20, execution_seconds=1.5, target=fake_model_process, tts_timeout_threshold=1,
        )
        self.addCleanup(runtime.close)
        runtime.start()
        pid = runtime.call("pid")
        for include_audio in (True, False):
            with self.assertRaises(WorkerRequestTimeout):
                runtime.call("tts", include_audio=include_audio, stop_at_deadline=True)
            self.assertEqual(runtime.call("asr"), pid)
        for emit_chunk in (True, False):
            stream = runtime.stream(stop_at_deadline=True, emit_chunk=emit_chunk)
            if emit_chunk:
                self.assertEqual(next(stream), (24000, b"ab"))
            with self.assertRaises(WorkerRequestTimeout):
                next(stream)
            self.assertEqual(runtime.call("asr"), pid)
        self.assertEqual(runtime.tts_retry_after(), 0)

    def test_consecutive_tts_timeouts_survive_worker_restarts(self):
        runtime = InferenceWorker(startup_seconds=20, execution_seconds=0.3, target=fake_model_process)
        self.addCleanup(runtime.close)
        runtime.start()

        with self.assertRaises(WorkerTimeout):
            runtime.call("tts", hang=True)
        self._wait_for_ready(runtime)
        self.assertEqual(runtime.tts_retry_after(), 0)
        runtime.call("tts")  # A successful synthesis resets the consecutive count.

        with self.assertRaises(WorkerTimeout):
            runtime.call("tts", hang=True)
        self._wait_for_ready(runtime)
        self.assertEqual(runtime.tts_retry_after(), 0)
        with self.assertRaises(WorkerTimeout):
            runtime.call("tts", hang=True)
        self._wait_for_ready(runtime)
        pid = runtime.call("asr")
        with self.assertRaises(TTSOnCooldown) as blocked:
            runtime.call("tts")
        self.assertGreater(blocked.exception.retry_after, 0)
        self.assertEqual(runtime.call("asr"), pid)

        runtime._tts_cooldown_until = monotonic() - 1
        self.assertEqual(runtime.call("tts"), pid)
        self.assertEqual(runtime.tts_retry_after(), 0)

    def test_recovery_retries_a_failed_boot(self):
        runtime, boot_log = self._start_with_boot_failures((2,))
        with self.assertRaises(WorkerUnavailable):
            runtime.call("exit")
        self._wait_for_ready(runtime)
        self.assertEqual(boot_log.read_text(), "3")
        self.assertIsInstance(runtime.call("asr"), int)

    def test_recovery_time_does_not_use_up_tts_cooldown(self):
        runtime = InferenceWorker(startup_seconds=20, execution_seconds=2, target=fake_model_process)
        self.addCleanup(runtime.close)
        with patch("app.worker.monotonic", side_effect=[100, 101]):
            runtime._record_tts_timeout()
            runtime._record_tts_timeout()
        with patch("app.worker.monotonic", return_value=1000):
            self.assertEqual(runtime.tts_retry_after(), 120)
        runtime.start()
        self.assertGreaterEqual(runtime.tts_retry_after(), 119)

    def test_recovery_stops_after_retry_budget_is_exhausted(self):
        runtime, boot_log = self._start_with_boot_failures((2, 3), recovery_attempts=2)
        with self.assertRaises(WorkerUnavailable):
            runtime.call("exit")
        self._wait_out_recovery(runtime)
        self.assertEqual(runtime.health().state, "failed")
        self.assertEqual(runtime.health().recovery_attempt, 2)
        with self.assertRaises(WorkerUnavailable):
            runtime.call("asr")
        self.assertEqual(boot_log.read_text(), "3")

    def test_shutdown_interrupts_recovery_backoff(self):
        runtime, boot_log = self._start_with_boot_failures((2,), backoff=30)
        with self.assertRaises(WorkerUnavailable):
            runtime.call("exit")
        deadline = monotonic() + 10
        while boot_log.read_text() != "2" and monotonic() < deadline:
            sleep(0.02)
        self.assertEqual(boot_log.read_text(), "2")
        start = monotonic()
        runtime.close()
        self.assertLess(monotonic() - start, 2)
        self.assertEqual(boot_log.read_text(), "2")
        self.assertEqual(runtime.health().state, "stopped")
