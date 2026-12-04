import io
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from subprocess import TimeoutExpired
from tempfile import SpooledTemporaryFile, TemporaryDirectory
from threading import BoundedSemaphore, Event, Lock
from time import monotonic, sleep
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import MagicMock, Mock, patch

import anyio
import numpy as np
import torch
from fastapi import HTTPException, Request, UploadFile
from fastapi.testclient import TestClient

from app import request_limits
from app.api import asr_routes, tts_routes
from app.asr import service as asr
from app.asr.jobs import ASRJobs
from app.inference import InferenceQueue, inference_slot
from app.main import app
from app.telemetry import RequestTelemetry
from app.tts import service as tts
from app.worker import (
    InferenceWorker, ModelFailure, WorkerHealth, WorkerRequestCanceled, WorkerRequestTimeout, WorkerTimeout,
    WorkerUnavailable,
)


def fake_ffmpeg(pcm=b"\x01\x00"):
    process = MagicMock(returncode=0)
    process.__enter__.return_value = process
    process.poll.return_value = 0
    process.communicate.return_value = (pcm, None)
    return process


class ASRTests(TestCase):
    def test_expiry_keeps_advancing_with_bounded_cleanup_backlog(self):
        jobs = ASRJobs(2, 8, 60, wait_seconds=0.15)
        running, finish, cleaning, release = (Event() for _ in range(4))
        def hold(job):
            job.begin_inference()
            running.set()
            finish.wait(5)
            return {}
        class Directory:
            def cleanup(self):
                cleaning.set()
                release.wait(5)
        jobs.start()
        try:
            jobs.submit(TemporaryDirectory(), hold)
            self.assertTrue(running.wait(2))
            jobs.submit(Directory(), hold)
            self.assertTrue(cleaning.wait(2))
            for _ in range(2):
                identifier = jobs.submit(TemporaryDirectory(), hold)
                until = monotonic() + 1
                while jobs.get(identifier)["status"] == "queued" and monotonic() < until:
                    sleep(0.005)
                self.assertEqual(jobs.get(identifier)["error"]["status_code"], 408)
            with self.assertRaises(HTTPException) as busy, jobs.reserve():
                self.fail("admitted more recordings while cleanup was blocked")
            self.assertEqual(busy.exception.status_code, 503)
            self.assertEqual(busy.exception.headers["Retry-After"], "1")
        finally:
            release.set()
            finish.set()
            jobs.close()
        jobs.start()
        try:
            with jobs.reserve():
                pass
            self.assertFalse(jobs._owned)
        finally:
            jobs.close()

    def test_decoded_job_can_release_audio_before_inference_completes(self):
        jobs = ASRJobs(1, 2, 60)
        audio = TemporaryDirectory()
        path = Path(audio.name) / "sample.pcm"
        path.write_bytes(bytes(32))
        def infer(samples, speaker_count, *, job):
            job.begin_inference()
            until = monotonic() + 1
            while path.exists() and monotonic() < until:
                sleep(0.005)
            self.assertFalse(path.exists())
            return asr_routes.ASRResponse(success=True, message="ok", text="完成", sentences=[])
        jobs.start()
        try:
            with patch.object(asr_routes, "_recognize", infer):
                identifier = jobs.submit(audio, lambda job: asr_routes._run_job(path, "s16le", None, job))
                until = monotonic() + 2
                while jobs.get(identifier)["status"] in ("running", "queued") and monotonic() < until:
                    sleep(0.005)
                self.assertEqual(jobs.get(identifier)["status"], "succeeded")
        finally:
            jobs.close()

    def test_shutdown_drains_cleanup_and_retries_a_transient_file_lock(self):
        jobs = ASRJobs(1, 1, 60)
        jobs.start()
        jobs.start()
        deleting, release = Event(), Event()
        audio = TemporaryDirectory()
        remove = audio.cleanup
        calls = []
        def cleanup():
            calls.append(1)
            if len(calls) == 1:
                raise PermissionError("temporary file lock")
            deleting.set()
            release.wait(3)
            remove()
        try:
            with patch.object(audio, "cleanup", cleanup), ThreadPoolExecutor(1) as pool:
                identifier = jobs.submit(audio, lambda job: {})
                self.assertTrue(deleting.wait(2))
                self.assertEqual(jobs.get(identifier)["status"], "succeeded")
                stopping = pool.submit(jobs.close)
                try:
                    with jobs._ready:
                        self.assertTrue(jobs._ready.wait_for(lambda: not jobs._started, 1))
                    self.assertFalse(stopping.done())
                finally:
                    release.set()
                stopping.result(2)
                self.assertFalse(Path(audio.name).exists())
                self.assertEqual(len(calls), 2)
        finally:
            release.set()
            jobs.close()

    def test_pcm_wav_reader_preserves_samples_and_enforces_limits(self):
        pcm = np.array([-32768, -1, 0, 1, 32767], dtype="<i2")

        def wav_bytes(data, rate=16000):
            stream = io.BytesIO()
            with wave.open(stream, "wb") as wav:
                wav.setparams((1, 2, rate, 0, "NONE", ""))
                wav.writeframes(data)
            return stream.getvalue()

        canonical = wav_bytes(pcm.tobytes())
        metadata = b"JUNK" + (3).to_bytes(4, "little") + b"abc\0"
        padded = (canonical[:4] + (len(canonical) + len(metadata) - 8).to_bytes(4, "little")
                  + canonical[8:36] + metadata + canonical[36:])
        def append_chunks(wav, chunks):
            return wav[:4] + (len(wav) + len(chunks) - 8).to_bytes(4, "little") + wav[8:] + chunks

        info = b"LIST\x12\0\0\0INFOINAM\x06\0\0\0hello\0"
        with TemporaryDirectory() as directory, patch.object(asr_routes, "_ffmpeg_pcm") as fallback:
            path = Path(directory) / "sample.wav"
            def decode(data):
                path.write_bytes(data)
                return asr_routes._decode(path, "wav", check_waiting=lambda: None)

            for data in (canonical, padded, append_chunks(canonical, info), append_chunks(padded, metadata + info)):
                samples = decode(data)
                self.assertEqual(samples.dtype, np.float32)
                np.testing.assert_array_equal(samples, pcm.astype(np.float32) / 32768)
            with patch.object(asr_routes, "MAX_AUDIO_SECONDS", 1):
                self.assertEqual(decode(wav_bytes(bytes(32000))).size, 16000)
                for data, status in ((canonical[:-2], 400), (wav_bytes(b""), 400),
                                     (append_chunks(wav_bytes(b""), metadata + info), 400),
                                     (wav_bytes(bytes(32002)), 413)):
                    with self.assertRaises(HTTPException) as caught:
                        decode(data)
                    self.assertEqual(caught.exception.status_code, status)

            path.write_bytes(wav_bytes(bytes(512 * 1024)))
            cancel = Mock(side_effect=[None, None, None, HTTPException(499, "disconnected")])
            with self.assertRaises(HTTPException) as stopped:
                asr_routes._decode(path, "wav", check_waiting=cancel)
            self.assertEqual(stopped.exception.status_code, 499)
            path.write_bytes(pcm.tobytes())
            raw = asr_routes._decode(path, "s16le", check_waiting=lambda: None)
            np.testing.assert_array_equal(raw, pcm.astype(np.float32) / 32768)
            for suffix in (b"x", b"LIST\x12\0\0\0INFO", metadata[:-1]):
                with self.assertRaises(HTTPException) as truncated:
                    decode(append_chunks(canonical, suffix))
                self.assertEqual(truncated.exception.status_code, 400)
            path.write_bytes(pcm.tobytes() + b"x")
            with self.assertRaises(HTTPException) as truncated:
                asr_routes._decode(path, "s16le", check_waiting=lambda: None)
            self.assertEqual(truncated.exception.status_code, 400)
            fallback.assert_not_called()
            fallback.return_value = pcm.tobytes()
            for data in (wav_bytes(pcm.tobytes(), rate=8000), canonical[:4] + b"\xff" * 4 + canonical[8:],
                         append_chunks(canonical, b"LIST\x04\0\0\0wavl"),
                         append_chunks(canonical, b"data\x02\0\0\0ab")):
                decode(data)
            self.assertEqual(fallback.call_count, 4)

    def test_disconnect_stops_staging_upload_between_reads(self):
        asr_routes.asr_jobs.start()
        self.addCleanup(asr_routes.asr_jobs.close)
        stop = Event()
        stream = Mock()
        def read_chunk(size):
            stop.set()
            return bytes(size)
        stream.read.side_effect = read_chunk
        upload = UploadFile(stream, filename="sample.mp3")
        with patch.object(asr_routes, "_check_asr"), patch.object(asr_routes, "_ffmpeg_pcm") as decode:
            with self.assertRaises(HTTPException) as caught:
                asr_routes._recognize_upload(upload, None, stop=stop)
        self.assertEqual(caught.exception.status_code, 499)
        stream.read.assert_called_once()
        decode.assert_not_called()

    def test_sync_pcm_upload_reads_the_spool_without_staging_or_forcing_rollover(self):
        samples = np.array([-32768, 0, 32767], dtype="<i2")
        for threshold in (1, 1000):
            with self.subTest(threshold=threshold), SpooledTemporaryFile(max_size=threshold) as stream:
                stream.write(samples.tobytes())
                stream.seek(0)
                upload = UploadFile(stream, filename="sample.pcm")
                with (patch.object(asr_routes, "_check_asr"), patch.object(asr_routes, "_recognize") as infer,
                      patch.object(asr_routes.asr_jobs, "decoder_input", side_effect=AssertionError("staged upload"))):
                    asr_routes._recognize_upload(upload, None, stop=Event())
                    np.testing.assert_array_equal(infer.call_args.args[0], samples.astype(np.float32) / 32768)
                    self.assertEqual(stream._rolled, threshold == 1)
                    with patch.object(asr_routes, "MAX_AUDIO_BYTES", 4), self.assertRaises(HTTPException) as caught:
                        asr_routes._recognize_upload(upload, None, stop=Event())
                    self.assertEqual(caught.exception.status_code, 413)

    def test_queued_audio_cleanup_allows_concurrent_status_and_admission(self):
        for action in ("cancel", "expire"):
            with self.subTest(action=action):
                jobs = ASRJobs(2, 3, 60, wait_seconds=0.5 if action == "expire" else 10)
                running, finish, cleaning, release, cleaned = (Event() for _ in range(5))
                def hold(job):
                    job.begin_inference()
                    running.set()
                    finish.wait(8)
                    return {}

                audio = TemporaryDirectory()
                original_cleanup = audio.cleanup
                def slow_cleanup():
                    cleaning.set()
                    release.wait(5)
                    original_cleanup()
                    cleaned.set()

                jobs.start()
                try:
                    active = jobs.submit(TemporaryDirectory(), hold)
                    self.assertTrue(running.wait(2))
                    with ThreadPoolExecutor(2) as pool, patch.object(audio, "cleanup", side_effect=slow_cleanup) as cleanup:
                        queued = jobs.submit(audio, hold)
                        future = pool.submit(jobs.cancel, queued) if action == "cancel" else None
                        try:
                            self.assertTrue(cleaning.wait(3))
                            def probe():
                                with jobs.reserve():
                                    return jobs.get(active), jobs.get(queued)
                            first, second = pool.submit(probe).result(timeout=1)
                            self.assertEqual(first["status"], "running")
                            self.assertTrue(Path(audio.name).exists())
                            if action == "cancel":
                                self.assertEqual(second["status"], "canceled")
                            else:
                                self.assertEqual(second["status"], "failed")
                                self.assertEqual(second["error"]["status_code"], 408)
                        finally:
                            release.set()
                        if future is not None:
                            self.assertEqual(future.result(timeout=2)["status"], "canceled")
                        self.assertTrue(cleaned.wait(2))
                        self.assertFalse(Path(audio.name).exists())
                        cleanup.assert_called_once()
                finally:
                    finish.set()
                    release.set()
                    jobs.close()
                    audio.cleanup()

    def test_full_upload_reservation_skips_copy_and_failed_upload_returns_capacity(self):
        jobs = ASRJobs(max_pending=1, max_results=1, result_ttl=60)
        writing, finish = Event(), Event()
        paths = []
        def fail_copy(_file, path, *, check_waiting):
            paths.append(path)
            path.write_bytes(b"partial")
            writing.set()
            self.assertTrue(finish.wait(3))
            raise OSError("copy interrupted")

        def upload():
            return UploadFile(io.BytesIO(b"x" * (1024 * 1024)), filename="sample.wav")

        jobs.start()
        self.addCleanup(jobs.close)
        with (patch.object(asr_routes, "asr_jobs", jobs), patch.object(asr_routes, "_check_asr"),
              patch.object(asr_routes, "_run_job", return_value={"text": "完成"})):
            with (ThreadPoolExecutor(1) as executor, patch.object(asr_routes, "_save_upload", side_effect=fail_copy),
                  patch.object(asr_routes, "_preprocess_slot", wraps=asr_routes._preprocess_slot) as slot,
                  patch.object(jobs.spool, "create", wraps=jobs.spool.create) as directory):
                first = executor.submit(asr_routes._submit_job, Mock(), upload(), None, stop=Event())
                try:
                    self.assertTrue(writing.wait(2))
                    rejected = upload()
                    with self.assertRaises(HTTPException) as busy:
                        asr_routes._submit_job(Mock(), rejected, None, stop=Event())
                    self.assertEqual(busy.exception.status_code, 503)
                    self.assertEqual(busy.exception.headers, {"Retry-After": "1"})
                    self.assertEqual(rejected.file.tell(), 0)
                    self.assertEqual(slot.call_count, 1)
                    self.assertEqual(directory.call_count, 1)
                finally:
                    finish.set()
                with self.assertRaises(OSError):
                    first.result(2)
            self.assertFalse(paths[0].exists())
            self.assertEqual(asr_routes._submit_job(Mock(), upload(), None, stop=Event()).status_code, 202)

    def test_async_upload_disconnect_before_enqueue_discards_staged_audio(self):
        staged = Event()
        paths = []
        def stage(_file, path, *, check_waiting):
            path.write_bytes(b"sample")
            paths.append(path)
            staged.set()
            deadline = monotonic() + 2
            while monotonic() < deadline:
                try:
                    check_waiting()
                except HTTPException:
                    return
                sleep(0.001)
            self.fail("Disconnect did not reach the staging worker")

        async def receive():
            while not staged.is_set():
                await anyio.sleep(0.001)
            return {"type": "http.disconnect"}

        async def exchange():
            with anyio.fail_after(3), self.assertRaises(HTTPException) as caught:
                await asr_routes.submit_job(Request({"type": "http"}, receive),
                                            UploadFile(io.BytesIO(), filename="audio.wav"))
            self.assertEqual(caught.exception.status_code, 499)

        jobs = ASRJobs(1, 1, 60)
        jobs.start()
        self.addCleanup(jobs.close)
        with (patch.object(asr_routes, "asr_jobs", jobs), patch.object(asr_routes, "_check_asr"),
              patch.object(asr_routes, "_save_upload", stage), patch.object(jobs, "_enqueue") as enqueue):
            anyio.run(exchange)
            enqueue.assert_not_called()
            self.assertFalse(paths[0].exists())
            with jobs.reserve():
                pass

    def test_stale_reservation_cannot_enqueue_after_restart(self):
        jobs = ASRJobs(max_pending=1, max_results=1, result_ttl=60)
        jobs.start()
        self.addCleanup(jobs.close)
        with jobs.reserve() as enqueue:
            jobs.close()
            jobs.start()
            with self.assertRaises(HTTPException) as stopped:
                enqueue(Mock(), Mock())
            self.assertEqual(stopped.exception.status_code, 503)
            self.assertIsInstance(jobs.submit(TemporaryDirectory(), lambda job: {}), str)

    def test_medium_queue_class_uses_decoded_duration_and_excludes_diarization(self):
        model = Mock()
        model.call.return_value = {"text": "语音", "sentences": []}
        rate = asr_routes.SAMPLE_RATE
        with patch.object(asr_routes, "worker", model), patch.object(asr_routes, "inference_slot") as slot:
            for samples, diarization, short, medium in (
                (10 * rate, False, True, False), (10 * rate + 1, False, False, True),
                (30 * rate, False, False, True), (30 * rate + 1, False, False, False),
                (18 * rate, True, False, False),
            ):
                with self.subTest(samples=samples, diarization=diarization):
                    model.health.return_value = WorkerHealth(state="ready", diarization=diarization)
                    asr_routes._recognize(np.zeros(samples, dtype=np.float32), None)
                    self.assertEqual(slot.call_args.kwargs["short_asr"], short)
                    self.assertEqual(slot.call_args.kwargs["medium_asr"], medium)

    def test_completed_job_expires_without_polling_or_new_work(self):
        jobs = ASRJobs(max_pending=1, max_results=1, result_ttl=0.2)
        ran = Event()

        def run(_job):
            ran.set()
            return {"text": "本地测试"}

        jobs.start()
        try:
            identifier = jobs.submit(TemporaryDirectory(), run)
            self.assertTrue(ran.wait(2))
            deadline = monotonic() + 2
            while monotonic() < deadline:
                with jobs._ready:
                    if identifier not in jobs._jobs:
                        break
                sleep(0.01)
            else:
                self.fail("Expired transcript was retained in an idle worker")
        finally:
            jobs.close()

    def test_decoding_allows_another_request_to_use_the_inference_slot(self):
        model = Mock()
        model.health.return_value = WorkerHealth(state="ready")
        model.call.return_value = {"text": "转写", "sentences": []}
        decoding, resume = Event(), Event()
        process = fake_ffmpeg()

        def decode(*args, **kwargs):
            decoding.set()
            if not resume.wait(3):
                raise RuntimeError("GPU slot was blocked by the decoder")
            return b"\x01\x00", None

        process.communicate.side_effect = decode

        with (
            patch("app.main.worker", model), patch.object(asr_routes, "worker", model),
            patch.object(asr_routes.subprocess, "Popen", return_value=process), TestClient(app) as client,
            ThreadPoolExecutor(max_workers=1) as executor,
        ):
            future = executor.submit(client.post, "/api/v1/asr/recognize", files={"file": ("sample.wav", b"test")})
            try:
                self.assertTrue(decoding.wait(2))
                with inference_slot():
                    model.call.assert_not_called()
            finally:
                resume.set()
            self.assertEqual(future.result(3).status_code, 200)

    def test_synchronous_asr_disconnect_releases_queue_without_dispatch(self):
        asr_routes.asr_jobs.start()
        self.addCleanup(asr_routes.asr_jobs.close)
        queue = InferenceQueue(max_waiters=1, wait_seconds=5)
        model = Mock()
        model.health.return_value = WorkerHealth(state="ready")

        async def receive():
            while True:
                with queue._ready:
                    if queue._waiting:
                        return {"type": "http.disconnect"}
                await anyio.sleep(0.01)

        async def exchange(route, parameters):
            with queue.slot(), anyio.fail_after(2):
                with self.assertRaises(HTTPException) as canceled:
                    await route(Request({"type": "http"}, receive), speaker_count=None, **parameters)
                self.assertEqual(canceled.exception.status_code, 499)
                self.assertFalse(queue._waiting)
                model.call.assert_not_called()

        with TemporaryDirectory() as directory:
            sample = Path(directory) / "sample.wav"
            sample.write_bytes(b"test")
            with (
                patch.multiple(asr_routes, worker=model, inference_slot=queue.slot, AUDIO_DIR=sample.parent.resolve()),
                patch.object(asr_routes.subprocess, "Popen", return_value=fake_ffmpeg()),
            ):
                upload = UploadFile(io.BytesIO(b"test"), filename="sample.wav")
                anyio.run(exchange, asr_routes.recognize_audio, {"file": upload})
                anyio.run(exchange, asr_routes.recognize_by_path, {"audio_path": "sample.wav"})

    def test_disconnect_kills_and_reaps_the_decoder_before_releasing_its_slot(self):
        asr_routes.asr_jobs.start()
        self.addCleanup(asr_routes.asr_jobs.close)
        model = Mock()
        model.health.return_value = WorkerHealth(state="ready")
        decoding, killed = Event(), Event()
        slot = BoundedSemaphore(1)
        process = fake_ffmpeg()
        process.poll.side_effect = lambda: -9 if killed.is_set() else None
        process.kill.side_effect = killed.set

        def communicate(*, timeout=None):
            if timeout is None:
                self.assertEqual(process.poll(), -9)
                self.assertFalse(slot.acquire(blocking=False))
                return b"", None
            decoding.set()
            sleep(timeout)
            raise TimeoutExpired("ffmpeg", timeout)

        async def receive():
            while not decoding.is_set():
                await anyio.sleep(0.01)
            return {"type": "http.disconnect"}

        async def exchange():
            upload = UploadFile(io.BytesIO(b"test"), filename="sample.wav")
            with anyio.fail_after(2), self.assertRaises(HTTPException) as canceled:
                await asr_routes.recognize_audio(Request({"type": "http"}, receive), upload, None)
            self.assertEqual(canceled.exception.status_code, 499)

        process.communicate.side_effect = communicate
        with (
            patch.multiple(asr_routes, worker=model, _preprocessing=slot),
            patch.object(asr_routes.subprocess, "Popen", return_value=process) as launch,
        ):
            anyio.run(exchange)
        process.kill.assert_called_once_with()
        process.communicate.assert_called_with()
        command = launch.call_args.args[0]
        self.assertFalse(Path(command[command.index("-i") + 1]).exists())
        self.assertTrue(slot.acquire(blocking=False))
        model.call.assert_not_called()

    def test_async_job_admission_polling_and_failure(self):
        jobs = ASRJobs(max_pending=1, max_results=1, result_ttl=900)
        model = Mock()
        model.health.return_value = WorkerHealth(state="ready")
        running, resume = Event(), Event()

        def infer(*args, **kwargs):
            running.set()
            if not resume.wait(4):
                raise RuntimeError("Job was not released")
            return {"text": "转写", "sentences": []}

        def poll(client, url):
            deadline = monotonic() + 3
            while monotonic() < deadline:
                response = client.get(url)
                self.assertEqual(response.status_code, 200)
                snapshot = response.json()
                if snapshot["status"] in ("succeeded", "failed"):
                    return snapshot
                sleep(0.01)
            self.fail("ASR job did not finish")

        model.call.side_effect = infer
        files = {"file": ("test.wav", b"test")}
        process = fake_ffmpeg()
        with (
            patch("app.main.worker", model), patch("app.main.asr_jobs", jobs),
            patch.multiple(asr_routes, worker=model, asr_jobs=jobs),
            patch.object(asr_routes.subprocess, "Popen", return_value=process),
            TestClient(app) as client,
        ):
            accepted = client.post("/api/v1/asr/jobs", files=files)
            self.assertEqual(accepted.status_code, 202)
            url = accepted.headers["location"]
            try:
                self.assertTrue(running.wait(2))
                self.assertEqual(client.get(url).json()["status"], "running")
                self.assertEqual(client.delete(url).status_code, 409)
                self.assertEqual(client.post("/api/v1/asr/jobs", files=files).status_code, 503)
            finally:
                resume.set()
            self.assertEqual(poll(client, url)["result"]["text"], "转写")

            process.returncode = 1
            rejected_audio = client.post("/api/v1/asr/jobs", files=files)
            self.assertEqual(rejected_audio.status_code, 202)
            failed = poll(client, rejected_audio.headers["location"])
            self.assertEqual((failed["status"], failed["error"]["status_code"]), ("failed", 400))
            self.assertEqual(client.get(url).status_code, 404)
            with patch.object(request_limits, "MAX_UPLOAD_BODY_BYTES", 200):
                self.assertEqual(client.post("/api/v1/asr/jobs", files={"file": ("test.wav", bytes(500))}).status_code, 413)

    def test_accepted_job_waits_for_recovery_after_previous_job_times_out(self):
        runtime = InferenceWorker(startup_seconds=1, execution_seconds=1)
        runtime._health = WorkerHealth(state="ready")
        jobs = ASRJobs(max_pending=2, max_results=2, result_ttl=60, wait_seconds=3)
        started, trigger_timeout, waiting_for_recovery = Event(), Event(), Event()
        wait_for_model = runtime.wait_until_ready

        def wait_until_ready(deadline, *, stop=None):
            if runtime.health().state == "recovering":
                waiting_for_recovery.set()
            return wait_for_model(deadline, stop=stop)

        def infer(*args, **kwargs):
            if not started.is_set():
                started.set()
                self.assertTrue(trigger_timeout.wait(5))
                runtime._health = WorkerHealth(state="recovering")
                raise WorkerTimeout()
            return {"text": "恢复后转写", "sentences": []}

        files = {"file": ("sample.wav", b"sample")}
        with (
            patch("app.main.worker", runtime), patch("app.main.asr_jobs", jobs), patch.object(runtime, "start"),
            patch.object(runtime, "wait_until_ready", side_effect=wait_until_ready),
            patch.object(runtime, "call", side_effect=infer) as call,
            patch.multiple(asr_routes, worker=runtime, asr_jobs=jobs),
            patch.object(asr_routes.subprocess, "Popen", return_value=fake_ffmpeg(bytes(2))),
            TestClient(app) as client,
        ):
            first = client.post("/api/v1/asr/jobs", files=files)
            self.assertEqual(first.status_code, 202)
            self.assertTrue(started.wait(2))
            second = client.post("/api/v1/asr/jobs", files=files)
            self.assertEqual(second.status_code, 202)
            trigger_timeout.set()
            self.assertTrue(waiting_for_recovery.wait(2))
            self.assertEqual(client.get(first.headers["location"]).json()["error"]["status_code"], 504)
            self.assertEqual(client.get(second.headers["location"]).json()["status"], "running")
            self.assertEqual(call.call_count, 1)

            runtime._health = WorkerHealth(state="ready")
            deadline = monotonic() + 2
            while monotonic() < deadline:
                snapshot = client.get(second.headers["location"]).json()
                if snapshot["status"] == "succeeded":
                    self.assertEqual(snapshot["result"]["text"], "恢复后转写")
                    break
                sleep(0.01)
            else:
                self.fail("The queued job did not resume after recovery")
            self.assertEqual(call.call_count, 2)

    def test_cancel_while_queued_releases_capacity_and_keeps_the_status(self):
        model = Mock()
        model.health.return_value = WorkerHealth(state="ready")
        jobs = ASRJobs(max_pending=2, max_results=3, result_ttl=60)
        started, finish = Event(), Event()

        def infer(*args, **kwargs):
            started.set()
            self.assertTrue(finish.wait(3))
            return {"text": "转写", "sentences": []}

        model.call.side_effect = infer
        with (
            patch("app.main.worker", model), patch("app.main.asr_jobs", jobs),
            patch.multiple(asr_routes, worker=model, asr_jobs=jobs),
            patch.object(asr_routes.subprocess, "Popen", return_value=fake_ffmpeg(bytes(2))),
            TestClient(app) as client,
        ):
            files = {"file": ("sample.wav", b"sample")}
            try:
                self.assertEqual(client.post("/api/v1/asr/jobs", files=files).status_code, 202)
                self.assertTrue(started.wait(2))
                queued = client.post("/api/v1/asr/jobs", files=files)
                self.assertEqual(queued.status_code, 202)
                url = queued.headers["location"]
                directory = jobs._jobs[queued.json()["job_id"]].directory.path
                self.assertTrue(directory.exists())
                self.assertEqual(client.delete(url).json()["status"], "canceled")
                self.assertEqual(client.delete(url).json()["status"], "canceled")
                self.assertEqual(client.get(url).json()["status"], "canceled")
                self.assertFalse(directory.exists())
                self.assertEqual(client.post("/api/v1/asr/jobs", files=files).status_code, 202)
            finally:
                finish.set()

    def test_queued_deadline_expires_and_cleans_audio_during_active_inference(self):
        jobs = ASRJobs(max_pending=2, max_results=3, result_ttl=60, wait_seconds=0.5)
        started, finish = Event(), Event()

        def run(job):
            job.begin_inference()
            started.set()
            self.assertTrue(finish.wait(3))
            return {"text": "转写"}

        jobs.start()
        try:
            jobs.submit(TemporaryDirectory(), run)
            self.assertTrue(started.wait(2))
            audio = TemporaryDirectory()
            identifier = jobs.submit(audio, run)
            deadline = monotonic() + 2
            while monotonic() < deadline:
                snapshot = jobs.get(identifier)
                if snapshot["status"] == "failed":
                    self.assertEqual(snapshot["error"]["status_code"], 408)
                    if not Path(audio.name).exists():
                        break
                sleep(0.01)
            else:
                self.fail("The queued job survived its submission deadline")
        finally:
            finish.set()
            jobs.close()

    def test_mode_and_timestamp_arguments(self):
        with TemporaryDirectory() as directory:
            with (
                patch.multiple(
                    asr,
                    ASR_MODEL_PATH=directory,
                    VAD_MODEL_PATH=directory,
                    PUNC_MODEL_PATH=directory,
                    SPK_MODEL_PATH=directory,
                ),
                patch.object(asr, "AutoModel") as builder,
            ):
                model = builder.return_value
                model.generate.return_value = [{"text": "全文"}]
                transcription = asr.ASRService(device="cpu", diarization=False)
                self.assertIsNone(builder.call_args.kwargs["spk_model"])
                self.assertEqual(transcription.recognize("test.wav"), {"text": "全文", "sentences": []})
                self.assertTrue(model.generate.call_args.kwargs["sentence_timestamp"])
                self.assertTrue(model.generate.call_args.kwargs["output_timestamp"])

                model.generate.return_value = [
                    {"sentence_info": [{"text": "你好", "start": 0, "end": 100, "spk": 0}]},
                ]
                diarization = asr.ASRService(device="cpu", diarization=True)
                self.assertEqual(builder.call_args.kwargs["spk_model"], directory)
                result = diarization.recognize("test.wav", speaker_count=2)
                self.assertEqual(result["sentences"][0]["spk"], 0)
                self.assertEqual(result["diarization"], {
                    "requested_speakers": 2, "observed_speakers": 1, "status": "count_mismatch",
                })
                self.assertEqual(model.generate.call_args.kwargs["preset_spk_num"], 2)
                diarization.recognize("test.wav")
                self.assertIsNone(model.generate.call_args.kwargs["preset_spk_num"])

    def test_upload_path_and_limits(self):
        model = Mock()
        model.health.return_value = WorkerHealth(state="ready")
        model.call.return_value = {"text": "转写", "sentences": []}
        with (
            patch("app.main.worker", model),
            patch.object(asr_routes, "worker", model),
            patch.object(asr_routes.subprocess, "Popen", return_value=fake_ffmpeg()),
            TestClient(app) as client,
        ):
            with self.assertLogs("uvicorn.error.service") as captured:
                response = client.post("/api/v1/asr/recognize", files={"file": ("test.wav", b"test")})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["text"], "转写")
            self.assertNotIn("diarization", response.json())
            identifier = response.headers["x-request-id"]
            for stage in ("queue", "asr_decode", "asr_inference", "http"):
                self.assertTrue(any(f"request_id={identifier} stage={stage} " in line for line in captured.output))

            files = {"file": ("test.wav", b"test")}
            self.assertEqual(client.post("/api/v1/asr/recognize?speaker_count=0", files=files).status_code, 422)
            self.assertEqual(client.post("/api/v1/asr/recognize?speaker_count=2", files=files).status_code, 400)
            model.health.return_value = WorkerHealth(state="ready", diarization=True)
            self.assertEqual(client.post("/api/v1/asr/recognize?speaker_count=2", files=files).status_code, 200)
            self.assertEqual(model.call.call_args.kwargs["speaker_count"], 2)

            outside = Path(__file__).resolve()
            response = client.post("/api/v1/asr/recognize/path", params={"audio_path": str(outside)})
            self.assertEqual(response.status_code, 403)

            with patch.object(request_limits, "MAX_UPLOAD_BODY_BYTES", 200):
                response = client.post("/api/v1/asr/recognize", files={"file": ("test.wav", bytes(500))})
                self.assertEqual(response.status_code, 413)

            model.call.side_effect = WorkerTimeout
            self.assertEqual(client.post("/api/v1/asr/recognize", files=files).status_code, 504)
            model.health.return_value = WorkerHealth(state="recovering", recovery_attempt=2)
            self.assertEqual(client.get("/health").status_code, 503)
            self.assertEqual(client.get("/health").json()["recovery_attempt"], 2)
            self.assertEqual(client.get("/live").status_code, 200)
            self.assertEqual(client.get("/api/v1/asr/health").status_code, 503)
            self.assertEqual(client.post("/api/v1/asr/recognize", files=files).status_code, 503)
            model.health.return_value = WorkerHealth(state="failed", recovery_attempt=3)
            live = client.get("/live")
            self.assertEqual(live.status_code, 503)
            self.assertEqual(live.json()["status"], "restart_required")


class TTSTests(TestCase):
    def test_segmented_wav_rejects_missing_empty_truncated_and_mismatched_segments(self):
        def wav(rate, frames):
            output = io.BytesIO()
            with wave.open(output, "wb") as audio:
                audio.setparams((1, 2, rate, 0, "NONE", ""))
                audio.writeframes(frames)
            return output.getvalue()
        good = wav(24000, bytes(16))
        for parts in ([], [b"invalid"], [wav(24000, b"")], [good[:-2]], [good, wav(16000, bytes(2))],
                      [good[:-2], good]):
            with self.subTest(lengths=[len(p) for p in parts]):
                model = Mock(execution_seconds=30)
                model.call.return_value = ["测试"] * len(parts)
                with (patch.object(tts_routes, "worker", model),
                      patch.object(tts_routes, "_call_synthesis", side_effect=[{"audio": p} for p in parts]) as synth,
                      self.assertRaises(ModelFailure)):
                    tts_routes._segmented_wav({"text": "测试"}, None)
                if parts and parts[0] == good[:-2]:
                    self.assertEqual(synth.call_count, 1)

    def test_wav_assembly_checks_disconnect_and_deadline_between_blocks(self):
        data = io.BytesIO()
        with wave.open(data, "wb") as wav:
            wav.setparams((1, 2, 24000, 0, "NONE", ""))
            wav.writeframes(bytes(180000))
        for canceled in (True, False):
            stop, writer = Event(), Mock()
            if canceled:
                writer.writeframesraw.side_effect = lambda _: stop.set()
            with (wave.open(io.BytesIO(data.getvalue()), "rb") as wav,
                  patch.object(tts_routes, "monotonic", side_effect=[0, 5]),
                  self.assertRaises(HTTPException if canceled else WorkerRequestTimeout) as caught):
                tts_routes._copy_wav_frames(wav, writer, stop, 4)
            if canceled:
                self.assertEqual(caught.exception.status_code, 499)
            writer.writeframesraw.assert_called_once()

    def test_disconnect_cancels_active_json_and_segmented_wav_synthesis(self):
        first_started = Event()
        model = Mock(execution_seconds=120)
        model.tts_retry_after.return_value = 0
        reference = tts.SpeakerReference("测试音色", "中文", Path("test.wav"), "你好")

        def synthesize(operation, **arguments):
            if operation == "tts_prepare":
                return ["第一段。", "第二段。"]
            if arguments["include_audio"]:
                self.assertEqual(arguments["text"], "第一段。")
            first_started.set()
            self.assertTrue(arguments["stop"].wait(2))
            raise WorkerRequestCanceled

        async def receive():
            while not first_started.is_set():
                await anyio.sleep(0.01)
            return {"type": "http.disconnect"}

        async def exchange(route):
            with anyio.fail_after(3):
                return await route(
                    tts_routes.TTSRequest(text="长文本" * 20), Request({"type": "http"}, receive),
                )

        model.call.side_effect = synthesize
        with (
            patch.multiple(tts_routes, COSYVOICE_AVAILABLE=True, TTS_WAV_SEGMENTED=True, worker=model),
            patch.object(tts_routes, "speaker_references", return_value={"demo": reference}),
        ):
            for route, calls in ((tts_routes.synthesize_audio, 2), (tts_routes.synthesize_speech, 1)):
                first_started.clear()
                model.call.reset_mock()
                with self.subTest(route=route.__name__), self.assertRaises(HTTPException) as canceled:
                    anyio.run(exchange, route)
                self.assertEqual(canceled.exception.status_code, 499)
                self.assertEqual(model.call.call_count, calls)
        with inference_slot():
            pass

    def test_blocking_tts_disconnect_removes_waiting_request_before_model_admission(self):
        queue = InferenceQueue(max_waiters=1, wait_seconds=5)
        model = Mock()
        model.tts_retry_after.return_value = 0
        reference = tts.SpeakerReference("测试音色", "中文", Path("test.wav"), "你好")

        async def receive():
            while True:
                with queue._ready:
                    if queue._waiting:
                        return {"type": "http.disconnect"}
                await anyio.sleep(0.01)

        async def exchange(route):
            with queue.slot(), anyio.fail_after(2):
                with self.assertRaises(HTTPException) as canceled:
                    await route(tts_routes.TTSRequest(text="你好"), Request({"type": "http"}, receive))
                self.assertEqual(canceled.exception.status_code, 499)
                self.assertFalse(queue._waiting)

        with (
            patch.multiple(tts_routes, COSYVOICE_AVAILABLE=True, worker=model, inference_slot=queue.slot),
            patch.object(tts_routes, "speaker_references", return_value={"demo": reference}),
        ):
            anyio.run(exchange, tts_routes.synthesize_audio)
            anyio.run(exchange, tts_routes.synthesize_speech)
        model.call.assert_not_called()

    def test_segmented_wav_preserves_sample_order_format_and_speed(self):
        def make_wav(frames):
            output = io.BytesIO()
            with wave.open(output, "wb") as audio:
                audio.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
                audio.writeframes(frames)
            return output.getvalue()

        first, second = b"\x01\x00", b"\x02\x00"
        segments = ["第一段。", "第二段。"]
        model = Mock(execution_seconds=120)
        model.tts_retry_after.return_value = 0
        model.call.side_effect = [segments, {"audio": make_wav(first)}, {"audio": make_wav(second)}]
        reference = tts.SpeakerReference("测试音色", "中文", Path("test.wav"), "你好")
        with (
            patch("app.main.worker", model),
            patch.multiple(tts_routes, COSYVOICE_AVAILABLE=True, TTS_WAV_SEGMENTED=True, worker=model),
            patch.object(tts_routes, "speaker_references", return_value={"demo": reference}),
            TestClient(app) as client,
        ):
            response = client.post("/api/v1/tts/synthesize/audio", json={"text": "长文本" * 20, "speed": 1.25})
        self.assertEqual(response.status_code, 200)
        with wave.open(io.BytesIO(response.content), "rb") as audio:
            self.assertEqual(audio.getparams()[:4], (1, 2, 24000, 2))
            self.assertEqual(audio.readframes(audio.getnframes()), first + second)
        prepared, first_call, second_call = model.call.call_args_list
        self.assertEqual(prepared.args, ("tts_prepare",))
        self.assertEqual([item.kwargs["text"] for item in (first_call, second_call)], segments)
        self.assertTrue(all(item.kwargs["prepared"] and item.kwargs["speed"] == 1.25
                            for item in (first_call, second_call)))
        self.assertFalse(first_call.kwargs["reset_tts_timeouts"])
        self.assertTrue(second_call.kwargs["reset_tts_timeouts"])
        self.assertEqual(first_call.kwargs["deadline"], second_call.kwargs["deadline"])

    def test_disconnect_before_headers_is_logged_as_client_closed(self):
        async def receive():
            return {"type": "http.disconnect"}

        async def send(_message):
            self.fail("The disconnected client received a response")

        async def abandoned(_scope, read, _send):
            self.assertEqual(await read(), {"type": "http.disconnect"})

        with self.assertLogs("uvicorn.error.service") as captured:
            anyio.run(RequestTelemetry(abandoned), {"type": "http", "method": "POST"}, receive, send)
        self.assertTrue(any("stage=http method=POST" in line and "status=499" in line
                            and "delivery=client_disconnected" in line for line in captured.output))

    def test_wav_timeout_after_a_safe_stop_asks_the_client_to_shorten_the_text(self):
        model = Mock()
        model.tts_retry_after.return_value = 0
        model.call.side_effect = WorkerRequestTimeout
        reference = tts.SpeakerReference("测试音色", "中文", Path("test.wav"), "你好")
        with (
            patch("app.main.worker", model), patch.multiple(tts_routes, COSYVOICE_AVAILABLE=True, worker=model),
            patch.object(tts_routes, "speaker_references", return_value={"demo": reference}),
            TestClient(app) as client,
        ):
            response = client.post("/api/v1/tts/synthesize/audio", json={"text": "你好"})
            self.assertEqual(response.status_code, 504)
            self.assertEqual(response.json(), {"detail": "语音合成超时，请缩短文本后重试"})

    def test_readiness_reports_state_without_loading_model(self):
        model = Mock()
        model.health.return_value = WorkerHealth(state="ready", tts="cold")
        model.tts_retry_after.return_value = 0
        with (
            patch("app.main.worker", model),
            patch.object(tts_routes, "COSYVOICE_AVAILABLE", True),
            patch.object(tts_routes, "worker", model),
            patch.object(tts_routes, "inference_slot") as slot,
            TestClient(app) as client,
        ):
            response = client.get("/api/v1/tts/ready")
            self.assertEqual(response.status_code, 503)
            self.assertEqual(response.json(), {"status": "cold"})
            model.health.return_value = WorkerHealth(state="ready", tts="ready")
            self.assertEqual(client.get("/api/v1/tts/ready").status_code, 200)
        model.call.assert_not_called()
        slot.assert_not_called()

    def test_cooldown_rejects_tts_without_entering_queue(self):
        model = Mock()
        model.health.return_value = WorkerHealth(state="ready")
        model.tts_retry_after.return_value = 40
        with (
            patch("app.main.worker", model),
            patch.object(tts_routes, "COSYVOICE_AVAILABLE", True),
            patch.object(tts_routes, "worker", model),
            patch.object(tts_routes, "inference_slot") as slot,
            TestClient(app) as client,
        ):
            self.assertEqual(client.get("/health").status_code, 200)
            ready = client.get("/api/v1/tts/ready")
            self.assertEqual(ready.json(), {"status": "cooldown"})
            for response in (
                ready,
                client.post("/api/v1/tts/synthesize", json={"text": "测试"}),
                client.post("/api/v1/tts/synthesize/audio", json={"text": "测试"}),
            ):
                self.assertEqual(response.status_code, 503)
                self.assertEqual(response.headers["retry-after"], "40")
        slot.assert_not_called()
        model.call.assert_not_called()

    def test_initialization_cooldown_reports_remaining_time_without_taking_slot(self):
        model = Mock()
        model.health.return_value = WorkerHealth(state="ready", tts="failed", initialization_retry_at=25.1)
        model.tts_retry_after.return_value = 0
        with (
            patch("app.main.worker", model),
            patch.object(tts_routes, "COSYVOICE_AVAILABLE", True),
            patch.object(tts_routes, "worker", model),
            patch.object(tts_routes, "monotonic", return_value=20),
            patch.object(tts_routes, "inference_slot") as slot,
            TestClient(app) as client,
        ):
            ready = client.get("/api/v1/tts/ready")
            self.assertEqual(ready.json(), {"status": "failed"})
            for response in (ready, client.post("/api/v1/tts/synthesize/stream", json={"text": "测试"})):
                self.assertEqual(response.status_code, 503)
                self.assertEqual(response.headers["retry-after"], "6")
            self.assertEqual(client.get("/health").status_code, 200)
        slot.assert_not_called()
        model.call.assert_not_called()

    def test_preload_failure_keeps_asr_available(self):
        model = Mock()
        model.health.return_value = WorkerHealth(state="ready", tts="failed")
        model.call.side_effect = WorkerUnavailable
        with (
            patch("app.main.worker", model),
            patch("app.main.TTS_PRELOAD", True),
            patch("app.main.COSYVOICE_AVAILABLE", True),
            TestClient(app) as client,
        ):
            self.assertEqual(client.get("/health").status_code, 200)
        model.start.assert_called_once()
        model.call.assert_called_once_with("warmup")
        model.close.assert_called_once()

    def test_speaker_list_does_not_open_model_or_inference_slot(self):
        reference = tts.SpeakerReference("测试音色", "中文", Path("test.wav"), "你好")
        with (
            patch("app.main.worker"),
            patch.multiple(tts_routes, COSYVOICE_AVAILABLE=True),
            patch.object(tts_routes, "speaker_references", return_value={"demo": reference}),
            patch.object(tts_routes, "worker") as model,
            patch.object(tts_routes, "inference_slot") as slot,
            TestClient(app) as client,
        ):
            response = client.get("/api/v1/tts/speakers")
            self.assertEqual(response.status_code, 200)
            self.assertEqual(
                response.json(),
                {"speakers": [{"id": "demo", "name": "测试音色", "language": "中文"}]},
            )
        model.call.assert_not_called()
        slot.assert_not_called()

    def test_tts_json_body_is_capped_before_parsing(self):
        with (
            patch("app.main.worker"),
            patch.object(request_limits, "MAX_TTS_BODY_BYTES", 64),
            patch.object(tts_routes, "worker") as model,
            TestClient(app) as client,
        ):
            headers = {"content-type": "application/json"}
            for route in ("/api/v1/tts/synthesize", "/api/v1/tts/synthesize/audio", "/api/v1/tts/synthesize/stream"):
                known_length = client.post(route, headers=headers, content=b"x" * 80)
                chunked = client.post(route, headers=headers, content=iter((b"x" * 40, b"x" * 40)))
                self.assertEqual(known_length.status_code, 413)
                self.assertEqual(chunked.status_code, 413)
                self.assertIn("x-request-id", chunked.headers)
        model.call.assert_not_called()

    def test_stream_format_and_errors_before_response_start(self):
        reference = tts.SpeakerReference("测试音色", "中文", Path("test.wav"), "你好")
        model = Mock()
        model.tts_retry_after.return_value = 0
        model.stream.return_value = ((24000, pcm) for pcm in (b"\x01\x00", b"\x02\x00"))
        route = "/api/v1/tts/synthesize/stream"
        with (
            patch("app.main.worker", model), patch.multiple(tts_routes, COSYVOICE_AVAILABLE=True, worker=model),
            patch.object(tts_routes, "speaker_references", return_value={"demo": reference}),
            TestClient(app) as client,
        ):
            documented = client.get("/openapi.json").json()["paths"][route]["post"]["responses"]["200"]
            self.assertIn("application/octet-stream", documented["content"])
            with self.assertLogs("uvicorn.error.service") as captured:
                response = client.post(route, json={"text": "你好"})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.headers["x-audio-format"], "s16le")
            self.assertEqual(response.headers["x-audio-sample-rate"], "24000")
            self.assertEqual(response.content, b"\x01\x00\x02\x00")
            self.assertTrue(any("stage=http " in line and "status=200" in line and "delivery=complete" in line
                                for line in captured.output))
            self.assertEqual(client.post(route, json={"text": "你好", "speed": 1.1}).status_code, 400)
            model.stream.side_effect = ModelFailure("TokenGenerationError")
            failed = client.post(route, json={"text": "你好"})
            self.assertEqual(failed.status_code, 500)
            self.assertEqual(failed.json(), {"detail": "语音合成失败"})
            model.stream.side_effect = WorkerTimeout
            self.assertEqual(client.post(route, json={"text": "你好"}).status_code, 504)

    def test_model_error_after_pcm_begins_aborts_the_http_stream(self):
        def chunks():
            yield 24000, b"\x01\x00"
            raise ModelFailure("TokenGenerationError")

        model = Mock()
        model.stream.return_value = chunks()
        messages = []

        async def exchange():
            async def send(message):
                messages.append(message)

            response = tts_routes.PCMResponse(tts_routes._stream_pcm("test", "demo"))
            with anyio.fail_after(2):
                await RequestTelemetry(response)({"type": "http", "method": "POST"}, anyio.sleep_forever, send)

        with (patch.object(tts_routes, "worker", model),
              self.assertLogs("uvicorn.error.service") as captured,
              self.assertRaisesRegex(tts_routes.StreamDeliveryError, "model_http_500")):
            anyio.run(exchange)
        self.assertEqual(messages[0]["status"], 200)
        self.assertEqual(messages[1]["body"], b"\x01\x00")
        self.assertTrue(messages[1]["more_body"])
        self.assertEqual(len(messages), 2)
        self.assertTrue(any("stage=tts_stream_delivery" in line and "outcome=model_http_500" in line
                            for line in captured.output))
        self.assertTrue(any("stage=http " in line and "status=200" in line and "delivery=incomplete" in line
                            for line in captured.output))
        with inference_slot():
            pass  # The TTS failure released the shared slot.

    def test_stream_closes_its_iterator_when_the_client_disconnects(self):
        released = Event()

        def chunks():
            with inference_slot():
                try:
                    while True:
                        yield 24000, b"\x01\x00"
                finally:
                    released.set()

        async def exchange():
            first = anyio.Event()

            async def receive():
                await first.wait()
                return {"type": "http.disconnect"}

            async def send(message):
                if message["type"] == "http.response.body":
                    first.set()
                    await anyio.sleep_forever()

            with anyio.fail_after(2):
                response = RequestTelemetry(tts_routes.PCMResponse(chunks()))
                await response({"type": "http", "method": "POST"}, receive, send)

        with self.assertLogs("uvicorn.error.service") as captured:
            anyio.run(exchange)
        self.assertTrue(released.is_set())
        self.assertTrue(any("stage=tts_stream_delivery" in line and "outcome=client_disconnect" in line
                            for line in captured.output))
        self.assertTrue(any("stage=http " in line and "status=200" in line and "delivery=client_disconnected" in line
                            for line in captured.output))

    def test_stream_disconnect_removes_its_waiter_before_model_admission(self):
        queue = InferenceQueue(max_waiters=1, wait_seconds=5)
        model = Mock()
        model.tts_retry_after.return_value = 0
        reference = tts.SpeakerReference("测试音色", "中文", Path("test.wav"), "你好")

        async def exchange():
            async def receive():
                while True:
                    with queue._ready:
                        if queue._waiting:
                            break
                    await anyio.sleep(0.01)
                return {"type": "http.disconnect"}

            async def send(_message):
                self.fail("The disconnected request sent a response")

            response = tts_routes.synthesize_stream(tts_routes.TTSRequest(text="你好"))
            with queue.slot(), anyio.fail_after(2):
                await response({"type": "http"}, receive, send)
                self.assertFalse(queue._waiting)

        with (
            patch.multiple(tts_routes, COSYVOICE_AVAILABLE=True, worker=model, inference_slot=queue.slot),
            patch.object(tts_routes, "speaker_references", return_value={"demo": reference}),
        ):
            anyio.run(exchange)
        model.stream.assert_not_called()

    def test_slow_stream_delivery_does_not_trigger_worker_recovery(self):
        runtime = InferenceWorker(startup_seconds=1, execution_seconds=0.3)
        runtime._health = WorkerHealth(state="ready")
        connection = Mock()
        connection.recv.side_effect = [
            ("chunk", (24000, b"\x01\x00"), "ready"),
            ("chunk", (24000, b"\x02\x00"), "ready"),
            ("ok", None, "ready"),
        ]
        runtime._connection = connection
        received = []

        async def exchange():
            async def send(message):
                if message["type"] == "http.response.body" and message.get("body"):
                    if not received:
                        await anyio.sleep(0.4)
                        self.assertEqual(connection.recv.call_count, 3)
                    received.append(message["body"])

            with anyio.fail_after(2):
                await tts_routes.PCMResponse(runtime.stream())({"type": "http"}, anyio.sleep_forever, send)

        with patch.object(runtime, "_schedule_recovery") as recovery:
            anyio.run(exchange)
            recovery.assert_not_called()
        self.assertEqual(received, [b"\x01\x00", b"\x02\x00"])
        self.assertEqual(runtime.health().state, "ready")
        self.assertEqual(runtime._tts_timeouts, 0)

    def test_stream_write_timeout_closes_only_the_client_stream(self):
        drained = Event()

        def chunks():
            yield 24000, b"\x01\x00"
            yield 24000, b"\x02\x00"
            drained.set()

        async def exchange():
            async def send(message):
                if message["type"] == "http.response.body":
                    await anyio.sleep_forever()

            with anyio.fail_after(2):
                await tts_routes.PCMResponse(chunks())({"type": "http"}, anyio.sleep_forever, send)

        with (
            patch.object(tts_routes, "STREAM_WRITE_SECONDS", 0.1),
            self.assertRaisesRegex(tts_routes.StreamDeliveryError, "client_timeout"),
        ):
            anyio.run(exchange)
        self.assertTrue(drained.is_set())

    def test_metadata_omits_wav_encoding(self):
        service = object.__new__(tts.TTSService)
        service.model = Mock(sample_rate=24000)
        noop = Mock()
        service.model.model = SimpleNamespace(lock=Lock(), llm_job=noop, token2wav=noop,
                                             flow=SimpleNamespace(inference=noop),
                                             hift=SimpleNamespace(inference=noop))
        service.model.inference_zero_shot.side_effect = lambda *_, **__: (
            item for item in [{"tts_speech": torch.zeros(1, 2)}]
        )
        with patch("torchaudio.save") as save:
            self.assertNotIn("audio", service.synthesize("test", include_audio=False))
            save.assert_not_called()
            self.assertIn("audio", service.synthesize("test"))
            save.assert_called_once()
