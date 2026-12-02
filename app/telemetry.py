import logging
import shutil
import subprocess
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from starlette.datastructures import MutableHeaders
from starlette.types import ASGIApp, Receive, Scope, Send

logger = logging.getLogger("uvicorn.error.service")
request_id = ContextVar("request_id", default="-")


def record_duration(stage: str, duration_ms: float, outcome: str = "ok") -> None:
    logger.info(
        "request_id=%s stage=%s duration_ms=%.1f outcome=%s",
        request_id.get(), stage, duration_ms, outcome,
    )


def record_stage(stage: str, started: float, outcome: str = "ok") -> None:
    record_duration(stage, (perf_counter() - started) * 1000, outcome)


def record_gpu_snapshot(identifier: str, operation: str, requested: float, trigger: str) -> None:
    command = shutil.which("nvidia-smi")
    if command is None:
        return
    try:
        completed = subprocess.run(
            [command, "--query-gpu=index,memory.used,memory.total,utilization.gpu", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True, timeout=2,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        logger.info("request_id=%s stage=gpu_snapshot operation=%s trigger=%s outcome=%s",
                    identifier, operation, trigger, type(exc).__name__)
        return
    for line in completed.stdout.splitlines():
        values = [value.strip() for value in line.split(",")]
        if len(values) == 4 and all(value.isdecimal() or value == "[N/A]" for value in values):
            logger.info(
                "request_id=%s stage=gpu_snapshot operation=%s trigger=%s delay_ms=%.1f gpu_index=%s "
                "memory_used_mib=%s memory_total_mib=%s utilization_pct=%s",
                identifier, operation, trigger, (perf_counter() - requested) * 1000, *values,
            )


@contextmanager
def measure_stage(stage: str):
    started = perf_counter()
    try:
        yield
    except Exception as exc:
        record_stage(stage, started, type(exc).__name__)
        raise
    else:
        record_stage(stage, started)


class RequestTelemetry:
    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        identifier = uuid4().hex
        token = request_id.set(identifier)
        started = perf_counter()
        status = None
        disconnected = False
        complete = False

        async def track_disconnect():
            nonlocal disconnected
            message = await receive()
            if message["type"] == "http.disconnect":
                disconnected = True
            return message

        async def add_request_id(message):
            nonlocal status, complete
            if message["type"] == "http.response.start":
                status = message["status"]
                MutableHeaders(scope=message)["X-Request-ID"] = identifier
            await send(message)
            if message["type"] == "http.response.body" and not message.get("more_body"):
                complete = not disconnected

        try:
            await self.app(scope, track_disconnect, add_request_id)
        finally:
            route = getattr(scope.get("route"), "path", "-")
            if status is None:
                status = 499 if disconnected else 500
            delivery = "complete" if complete else "client_disconnected" if disconnected else "incomplete"
            logger.info(
                "request_id=%s stage=http method=%s route=%s status=%s duration_ms=%.1f delivery=%s",
                identifier, scope["method"], route, status, (perf_counter() - started) * 1000, delivery,
            )
            request_id.reset(token)


class CosyVoiceTextFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        # The pinned upstream CLI logs its input and prompt through the root logger.
        return not (
            Path(record.pathname).name == "cosyvoice.py"
            and isinstance(record.msg, str)
            and record.msg.startswith("synthesis text ")
        )


cosyvoice_text_filter = CosyVoiceTextFilter()
