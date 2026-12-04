import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic
from unittest import TestCase, skipUnless
from unittest.mock import patch

from fastapi import HTTPException

from app.asr.jobs import ASRJobs
from app.asr.spool import Recording, UploadSpool


class AudioCleanupTests(TestCase):
    def test_contended_guard_bounds_startup_and_preserves_upload_capacity(self):
        with TemporaryDirectory() as root:
            peer = UploadSpool(root)
            jobs = ASRJobs(1, 2, 60, spool_root=root)
            with peer.guard, patch("app.asr.spool.STARTUP_LOCK_SECONDS", 0.05):
                with self.assertRaises(TimeoutError):
                    jobs.start()
            jobs.start()
            try:
                with peer.guard, patch("app.asr.spool.UPLOAD_LOCK_SECONDS", 0.1):
                    with self.assertRaises(HTTPException) as busy, jobs.reserve() as slot:
                        slot.stage()
                    self.assertEqual((busy.exception.status_code, busy.exception.headers), (503, {"Retry-After": "1"}))
                    def disconnected():
                        raise HTTPException(499, "disconnected")
                    with self.assertRaises(HTTPException) as canceled, jobs.decoder_input(disconnected):
                        self.fail("staged disconnected upload")
                    self.assertEqual(canceled.exception.status_code, 499)
                    self.assertEqual([p.name for p in Path(root).iterdir()], ["spool.lock"])
                with jobs.decoder_input() as path:
                    path.write_bytes(b"accepted")
                self.assertFalse(jobs._owned)
            finally:
                jobs.close()

    def test_rejected_partial_upload_preserves_error_and_disk_slot(self):
        with TemporaryDirectory() as root:
            jobs = ASRJobs(1, 2, 60, spool_root=root)
            jobs.start()
            try:
                original = Recording.cleanup
                unlock = Event()

                def cleanup(recording):
                    if not unlock.is_set():
                        raise PermissionError("held")
                    original(recording)

                with patch.object(Recording, "cleanup", cleanup):
                    with self.assertRaises(HTTPException) as rejected, jobs.reserve() as slot:
                        recording = slot.stage()
                        recording.path.write_bytes(b"partial")
                        raise HTTPException(413, "too large")
                    self.assertEqual(rejected.exception.status_code, 413)
                    self.assertTrue(recording.path.exists())
                    with jobs.reserve():
                        with self.assertRaises(HTTPException) as full, jobs.decoder_input():
                            self.fail("admitted a third recording")
                        self.assertEqual(full.exception.status_code, 503)
                    unlock.set()
                    with jobs._ready:
                        self.assertTrue(jobs._ready.wait_for(lambda: not jobs._owned, 3))
                    self.assertFalse(recording.path.exists())
            finally:
                jobs.close()

    def test_restart_during_blocking_delete_keeps_a_single_cleaner(self):
        with TemporaryDirectory() as root:
            jobs = ASRJobs(1, 2, 60, spool_root=root)
            cleaning, released = Event(), Event()
            calls = []

            class Directory:
                def cleanup(self):
                    calls.append(1)
                    cleaning.set()
                    released.wait(5)

            jobs.start()
            try:
                jobs.submit(Directory(), lambda job: {})
                self.assertTrue(cleaning.wait(2))
                cleaner = jobs._cleaner
                with patch("app.asr.jobs.CLEANUP_SHUTDOWN_SECONDS", 0.05):
                    jobs.close()
                self.assertTrue(cleaner.is_alive())
                jobs.start()
                self.assertIs(jobs._cleaner, cleaner)
                released.set()
                with jobs._ready:
                    self.assertTrue(jobs._ready.wait_for(lambda: not jobs._owned, 2))
                self.assertEqual(len(calls), 1)
            finally:
                released.set()
                jobs.close()

    def test_locked_recordings_hold_capacity_and_recover_without_losing_results(self):
        with TemporaryDirectory() as root:
            jobs = ASRJobs(1, 4, 60, spool_root=root)
            jobs.start()
            self.addCleanup(jobs.close)
            original = Recording.cleanup
            blocked = set()
            attempts = {}
            retried = Event()

            def cleanup(recording):
                if recording.path in blocked:
                    attempts[recording.path] = attempts.get(recording.path, 0) + 1
                    if attempts[recording.path] >= 3:
                        retried.set()
                    raise PermissionError("held")
                original(recording)

            with patch.object(Recording, "cleanup", cleanup):
                recording = jobs.spool.create()
                blocked.add(recording.path)
                identifier = jobs.submit(recording, lambda job: {"text": "ok"})
                self.assertTrue(retried.wait(2))
                self.assertEqual(jobs.get(identifier)["result"], {"text": "ok"})
                # One failing delete must allow an unrelated file to be removed.
                with jobs.decoder_input() as path:
                    path.write_bytes(b"temp")
                self.assertFalse(path.exists())
                with self.assertRaisesRegex(ValueError, "decode"):
                    with jobs.decoder_input() as path:
                        blocked.add(path)
                        raise ValueError("decode")
                for admission in (jobs.reserve, jobs.decoder_input):
                    with self.assertRaises(HTTPException) as full, admission():
                        self.fail("admitted an upload while storage was full")
                    self.assertEqual((full.exception.status_code, full.exception.headers), (503, {"Retry-After": "1"}))
                blocked.clear()
                with jobs._ready:
                    self.assertTrue(jobs._ready.wait_for(lambda: not jobs._owned, 3))
                with jobs.reserve():
                    self.assertEqual(jobs.get(identifier)["status"], "succeeded")
            jobs.close()

    def test_abrupt_process_exit_reclaims_only_abandoned_recordings(self):
        with TemporaryDirectory() as root:
            owner = ASRJobs(2, 2, 60, spool_root=root)
            owner.start()
            try:
                with owner.decoder_input() as live:
                    live.write_bytes(b"still decoding")
                    foreign = Path(root) / "keep.audio"
                    foreign.write_bytes(b"unrelated")
                    script = (
                        "from app.asr.spool import UploadSpool; import os, sys; "
                        "s = UploadSpool(sys.argv[1]); assert not s.recover(set()); "
                        "r = s.create(); r.path.write_bytes(b'partial'); "
                        "print(r.path.name, flush=True); os._exit(0)"
                    )
                    child = subprocess.run([sys.executable, "-c", script, root], check=True,
                                           capture_output=True, text=True, timeout=15)
                    abandoned = Path(root) / child.stdout.strip()
                    self.assertTrue(abandoned.is_file())
                    replacement = ASRJobs(2, 2, 60, spool_root=root)
                    replacement.start()
                    replacement.close()
                    self.assertFalse(abandoned.exists())
                    self.assertFalse(abandoned.with_suffix(".lock").exists())
                    self.assertEqual(live.read_bytes(), b"still decoding")
                    self.assertEqual(foreign.read_bytes(), b"unrelated")
            finally:
                owner.close()

    @skipUnless(os.name == "nt", "Windows denies unlink while a reader holds the recording")
    def test_real_file_lock_survives_close_and_is_retried_after_restart(self):
        with TemporaryDirectory() as root:
            owner = ASRJobs(1, 2, 60, spool_root=root)
            owner.start()
            with owner.decoder_input() as path:
                path.write_bytes(b"recording")
                reader = path.open("rb")
            try:
                started = monotonic()
                owner.close()
                self.assertLess(monotonic() - started, 2.5)
                self.assertTrue(path.exists())
                replacement = ASRJobs(1, 2, 60, spool_root=root)
                replacement.start()
                try:
                    with replacement._ready:
                        self.assertIn(path, replacement._owned)
                    reader.close()
                    with replacement._ready:
                        self.assertTrue(replacement._ready.wait_for(lambda: not replacement._owned, 3))
                    self.assertFalse(path.exists())
                    self.assertFalse(path.with_suffix(".lock").exists())
                finally:
                    replacement.close()
            finally:
                reader.close()
