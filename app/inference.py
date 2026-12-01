from contextlib import contextmanager
from threading import BoundedSemaphore

from fastapi import HTTPException


_inference_slot = BoundedSemaphore(1)


@contextmanager
def inference_slot():
    """Keep both models on the same per-process inference budget."""
    if not _inference_slot.acquire(blocking=False):
        raise HTTPException(
            status_code=503,
            detail="推理服务繁忙，请稍后重试",
            headers={"Retry-After": "1"},
        )
    try:
        yield
    finally:
        _inference_slot.release()
