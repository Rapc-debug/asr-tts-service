import logging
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
        status = 500

        async def add_request_id(message):
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                MutableHeaders(scope=message)["X-Request-ID"] = identifier
            await send(message)

        try:
            await self.app(scope, receive, add_request_id)
        finally:
            route = getattr(scope.get("route"), "path", "-")
            logger.info(
                "request_id=%s stage=http method=%s route=%s status=%s duration_ms=%.1f",
                identifier, scope["method"], route, status, (perf_counter() - started) * 1000,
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
