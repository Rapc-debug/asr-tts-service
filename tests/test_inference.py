from concurrent.futures import ThreadPoolExecutor
from threading import Event
from time import monotonic, sleep
from unittest import TestCase

from fastapi import HTTPException

from app.inference import InferenceQueue


class InferenceQueueTests(TestCase):
    def _wait_until_queued(self, queue, count):
        deadline = monotonic() + 1
        while monotonic() < deadline:
            with queue._ready:
                if len(queue._waiting) == count:
                    return
            sleep(0.005)
        self.fail(f"Expected {count} queued requests")

    def test_queue_is_bounded_and_fifo(self):
        queue = InferenceQueue(max_waiters=2, wait_seconds=3)
        processed = []
        release_first = Event()

        def execute(request_id):
            with queue.slot():
                processed.append(request_id)
                if request_id == 1:
                    self.assertTrue(release_first.wait(2))

        with ThreadPoolExecutor(max_workers=2) as workers:
            try:
                with queue.slot():
                    first = workers.submit(execute, 1)
                    self._wait_until_queued(queue, 1)
                    second = workers.submit(execute, 2)
                    self._wait_until_queued(queue, 2)
                    with self.assertRaises(HTTPException) as busy:
                        with queue.slot():
                            self.fail("Queue limit was bypassed")
                    self.assertEqual(busy.exception.status_code, 503)
                    self.assertEqual(busy.exception.headers, {"Retry-After": "1"})
                self.assertEqual(second.done(), False)
            finally:
                release_first.set()
            first.result(timeout=3)
            second.result(timeout=3)
        self.assertEqual(processed, [1, 2])

    def test_expired_waiter_is_removed(self):
        queue = InferenceQueue(max_waiters=1, wait_seconds=0.05)

        def acquire():
            with queue.slot():
                self.fail("Waiter entered while inference was active")

        with queue.slot(), ThreadPoolExecutor(max_workers=1) as workers:
            with self.assertRaises(HTTPException) as busy:
                workers.submit(acquire).result(timeout=2)
            self.assertEqual(busy.exception.status_code, 503)
            self.assertEqual(len(queue._waiting), 0)
        with queue.slot():
            self.assertTrue(queue._active)

    def test_job_has_a_reserved_waiting_position_without_bypassing_fifo(self):
        queue = InferenceQueue(max_waiters=1, wait_seconds=2, job_wait_seconds=3)
        order = []

        def execute(background):
            with queue.slot(background=background):
                order.append(background)

        with ThreadPoolExecutor(max_workers=2) as workers:
            with queue.slot():
                sync = workers.submit(execute, False)
                self._wait_until_queued(queue, 1)
                job = workers.submit(execute, True)
                self._wait_until_queued(queue, 2)
                with self.assertRaises(HTTPException):
                    execute(False)
            sync.result(timeout=3)
            job.result(timeout=3)
        self.assertEqual(order, [False, True])

    def test_mixed_requests_alternate_and_each_kind_keeps_its_order(self):
        queue = InferenceQueue(max_waiters=4, wait_seconds=2)
        order = []

        def execute(kind, number):
            with queue.slot(kind=kind):
                order.append((kind, number))

        arrivals = [("tts", 1), ("tts", 2), ("asr", 1), ("asr", 2)]
        with ThreadPoolExecutor(max_workers=len(arrivals)) as workers:
            with queue.slot(kind="tts"):
                pending = []
                for index, request in enumerate(arrivals, 1):
                    pending.append(workers.submit(execute, *request))
                    self._wait_until_queued(queue, index)
            for future in pending:
                future.result(timeout=3)
        self.assertEqual(order, [("asr", 1), ("tts", 1), ("asr", 2), ("tts", 2)])

    def test_foreground_passes_older_batch_job_up_to_its_burst_limit(self):
        queue = InferenceQueue(max_waiters=3, wait_seconds=2, job_wait_seconds=3, foreground_burst=2)
        order = []

        def execute(label, kind, background=False):
            with queue.slot(kind=kind, background=background):
                order.append(label)

        arrivals = [("job", "asr", True), ("tts", "tts"), ("asr1", "asr"), ("asr2", "asr")]
        with ThreadPoolExecutor(max_workers=len(arrivals)) as workers:
            with queue.slot(kind="tts"):
                pending = []
                for index, request in enumerate(arrivals, 1):
                    pending.append(workers.submit(execute, *request))
                    self._wait_until_queued(queue, index)
            for future in pending:
                future.result(timeout=3)
        self.assertEqual(order, ["asr1", "tts", "job", "asr2"])

    def test_short_asr_can_finish_twice_before_tts_with_time_to_spare(self):
        queue = InferenceQueue(max_waiters=4, wait_seconds=2, short_asr_burst=2)
        order = []

        def execute(label, kind, short_asr):
            with queue.slot(kind=kind, short_asr=short_asr):
                order.append(label)

        requests = [("tts", "tts", False), ("asr1", "asr", True),
                    ("asr2", "asr", True), ("asr3", "asr", True)]
        with ThreadPoolExecutor(max_workers=len(requests)) as workers:
            with queue.slot(kind="tts"):
                pending = []
                for index, request in enumerate(requests, 1):
                    pending.append(workers.submit(execute, *request))
                    self._wait_until_queued(queue, index)
            for future in pending:
                future.result(timeout=3)
        self.assertEqual(order, ["asr1", "asr2", "tts", "asr3"])

    def test_short_asr_yields_to_tts_near_its_wait_deadline(self):
        queue = InferenceQueue(max_waiters=2, wait_seconds=2, short_asr_burst=2)
        order = []

        def execute_tts():
            with queue.slot(kind="tts", deadline=monotonic() + 0.4):
                order.append("tts")

        def execute_asr():
            with queue.slot(kind="asr", short_asr=True):
                order.append("asr")

        with ThreadPoolExecutor(max_workers=2) as workers:
            with queue.slot(kind="tts"):
                tts = workers.submit(execute_tts)
                self._wait_until_queued(queue, 1)
                asr = workers.submit(execute_asr)
                self._wait_until_queued(queue, 2)
            tts.result(timeout=3)
            asr.result(timeout=3)
        self.assertEqual(order, ["tts", "asr"])

    def test_interactive_grace_lets_short_asr_enter_before_simultaneous_tts(self):
        queue = InferenceQueue(max_waiters=3, wait_seconds=3, interactive_grace=0.5)
        order = []

        def execute(label, **kwargs):
            with queue.slot(**kwargs):
                order.append(label)

        with ThreadPoolExecutor(max_workers=3) as workers:
            wav = workers.submit(execute, "wav", kind="tts")
            self._wait_until_queued(queue, 1)
            stream = workers.submit(execute, "stream", kind="tts", streaming=True)
            self._wait_until_queued(queue, 2)
            short = workers.submit(execute, "asr", kind="asr", short_asr=True)
            for future in (short, stream, wav):
                future.result(timeout=3)
        self.assertEqual(order, ["asr", "stream", "wav"])

    def test_interactive_stream_bypasses_waiting_wav_once(self):
        queue = InferenceQueue(max_waiters=3, wait_seconds=3, interactive_grace=0.12)
        order = []

        def execute(label, streaming):
            with queue.slot(kind="tts", streaming=streaming):
                order.append(label)

        with ThreadPoolExecutor(max_workers=3) as workers:
            with queue.slot():
                pending = []
                for index, (label, streaming) in enumerate((("wav", False), ("stream1", True), ("stream2", True)), 1):
                    pending.append(workers.submit(execute, label, streaming))
                    self._wait_until_queued(queue, index)
            for future in pending:
                future.result(timeout=3)
        self.assertEqual(order, ["stream1", "wav", "stream2"])

    def test_full_tts_wait_budget_does_not_extend_streaming_wait(self):
        queue = InferenceQueue(max_waiters=2, wait_seconds=0.05, full_tts_wait_seconds=2)

        def execute(streaming):
            with queue.slot(kind="tts", streaming=streaming):
                return "admitted"

        with ThreadPoolExecutor(max_workers=2) as workers:
            with queue.slot():
                wav = workers.submit(execute, False)
                self._wait_until_queued(queue, 1)
                stream = workers.submit(execute, True)
                with self.assertRaises(HTTPException) as busy:
                    stream.result(timeout=1)
                self.assertEqual(busy.exception.status_code, 503)
                self.assertFalse(wav.done())
            self.assertEqual(wav.result(timeout=1), "admitted")

    def test_wave_checkpoint_preserves_its_admission_and_lets_waiting_asr_run(self):
        queue = InferenceQueue(max_waiters=1, wait_seconds=2)
        order = []

        def recognize():
            with queue.slot(kind="asr", short_asr=True):
                order.append("asr")

        with ThreadPoolExecutor(max_workers=1) as workers:
            with queue.slot(kind="tts", resumable=True) as checkpoint:
                order.append("first wav segment")
                pending = workers.submit(recognize)
                self._wait_until_queued(queue, 1)
                self.assertTrue(checkpoint(monotonic() + 2))
                order.append("next wav segment")
            pending.result(timeout=2)
        self.assertEqual(order, ["first wav segment", "asr", "next wav segment"])

    def test_expired_wave_checkpoint_does_not_release_another_requests_slot(self):
        queue = InferenceQueue(max_waiters=1, wait_seconds=2)
        release = Event()
        asr_active = Event()

        def recognize():
            with queue.slot(kind="asr", short_asr=True):
                asr_active.set()
                self.assertTrue(release.wait(2))

        with ThreadPoolExecutor(max_workers=1) as workers:
            try:
                with queue.slot(kind="tts", resumable=True) as checkpoint:
                    pending = workers.submit(recognize)
                    self._wait_until_queued(queue, 1)
                    self.assertFalse(checkpoint(monotonic() + 0.3))
                self.assertTrue(asr_active.is_set())
                self.assertTrue(queue._active)
                self.assertFalse(queue._waiting)
            finally:
                release.set()
            pending.result(timeout=2)

    def test_wave_checkpoint_also_gives_a_waiting_background_job_a_turn(self):
        queue = InferenceQueue(max_waiters=1, wait_seconds=2, foreground_burst=3)
        order = []

        def recognize():
            with queue.slot(kind="asr", background=True):
                order.append("background asr")

        with ThreadPoolExecutor(max_workers=1) as workers:
            with queue.slot(kind="tts", resumable=True) as checkpoint:
                pending = workers.submit(recognize)
                self._wait_until_queued(queue, 1)
                self.assertTrue(checkpoint(monotonic() + 2))
                order.append("next wav segment")
            pending.result(timeout=2)
        self.assertEqual(order, ["background asr", "next wav segment"])
