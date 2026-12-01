import os
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from unittest import TestCase
from unittest.mock import patch

from app.worker import InferenceWorker, TTSOnCooldown, WorkerHealth, WorkerNotReady, WorkerTimeout, WorkerUnavailable


def fake_model_process(connection, boot_log=None, failing_boots=()):
    with connection:
        while True:
            operation, arguments, _ = connection.recv()
            if operation == "hang" or operation == "tts" and arguments.get("hang"):
                sleep(60)
            if operation == "exit":
                os._exit(7)
            if operation == "tts_stream":
                connection.send(("chunk", (24000, b"\x01\x00"), "ready"))
                if arguments.get("hang"):
                    sleep(60)
                connection.send(("chunk", (24000, b"\x02\x00"), "ready"))
                connection.send(("ok", None, "ready"))
                continue
            if operation == "boot" and boot_log is not None:
                count = int(boot_log.read_text()) + 1
                boot_log.write_text(str(count))
                if count in failing_boots:
                    connection.send(("error", "RuntimeError", "disabled"))
                    continue
            result = {"cuda_available": False, "diarization": False} if operation == "boot" else os.getpid()
            connection.send(("ok", result, "disabled"))


class WorkerTests(TestCase):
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
