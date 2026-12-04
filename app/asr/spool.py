"""Seekable ASR uploads with OS leases that survive thread handoff."""

import os
import re
import stat
from dataclasses import dataclass
from pathlib import Path
from tempfile import gettempdir
from uuid import uuid4

from filelock import FileLock, Timeout
from fastapi import HTTPException

STARTUP_LOCK_SECONDS = 10.0
UPLOAD_LOCK_SECONDS = 0.5


def default_spool():
    uid = f"-{os.getuid()}" if hasattr(os, "getuid") else ""
    return Path(os.getenv("ASR_JOB_SPOOL_DIR") or Path(gettempdir()) / f"asr-tts-jobs{uid}")


@dataclass
class Recording:
    path: Path
    lease: FileLock | None = None

    def cleanup(self):
        try:
            self.path.unlink(missing_ok=True)
        finally:
            if self.lease is not None:
                self.lease.release()
                self.lease = None
        self.path.with_suffix(".lock").unlink(missing_ok=True)


class UploadSpool:
    def __init__(self, root):
        self.root = Path(root).absolute()
        self.guard = FileLock(self.root / "spool.lock", preserve_lock_file=True)

    def recover(self, owned):
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        info = self.root.lstat()
        if (not stat.S_ISDIR(info.st_mode)
                or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
                or (hasattr(os, "getuid") and (info.st_uid != os.getuid() or info.st_mode & 0o077))):
            raise ValueError("ASR_JOB_SPOOL_DIR must be a private directory owned by the service")
        recovered = []
        # Serialize publication of a new lease with the startup scan. Once
        # published, only that recording's lease is held during upload/decode.
        with self.guard.acquire(timeout=STARTUP_LOCK_SECONDS), os.scandir(self.root) as entries:
            for entry in entries:
                if not re.fullmatch(r"[0-9a-f]{32}\.lock", entry.name) or not entry.is_file(follow_symlinks=False):
                    continue
                marker = Path(entry.path)
                path = marker.with_suffix(".audio")
                if path in owned:
                    continue
                lease = self._lease(marker)
                try:
                    lease.acquire(timeout=0)
                except Timeout:
                    continue
                lease.release()
                recovered.append(Recording(path))
        return recovered

    @staticmethod
    def _lease(path):
        return FileLock(path, thread_local=False, preserve_lock_file=True, fallback_to_soft=False)

    def create(self, check_waiting=None):
        path = self.root / f"{uuid4().hex}.audio"
        def check_cancel():
            # Propagate the request's disconnect or decode deadline during contention.
            check_waiting()
            return False

        try:
            with self.guard.acquire(timeout=UPLOAD_LOCK_SECONDS,
                                    cancel_check=check_cancel if check_waiting is not None else None):
                if check_waiting is not None:
                    check_waiting()
                lease = self._lease(path.with_suffix(".lock"))
                lease.acquire(timeout=0)
        except Timeout as exc:
            raise HTTPException(503, "录音暂存繁忙，请稍后重试", headers={"Retry-After": "1"}) from exc
        return Recording(path, lease)
