"""Watch for client disconnects while a synchronous request is running."""

from threading import Event
from typing import Callable, TypeVar

from anyio import create_task_group
from fastapi import HTTPException, Request
from starlette.concurrency import run_in_threadpool


T = TypeVar("T")


def check_client(stop: Event | None):
    if stop is not None and stop.is_set():
        raise HTTPException(status_code=499, detail="客户端已断开")


async def run_until_disconnect(connection: Request, operation: Callable[..., T], *args, **kwargs) -> T:
    stop = Event()

    async def watch_disconnect():
        while (await connection.receive())["type"] != "http.disconnect":
            pass
        stop.set()

    error = None
    async with create_task_group() as group:
        group.start_soon(watch_disconnect)
        try:
            result = await run_in_threadpool(operation, *args, stop=stop, **kwargs)
        except Exception as exc:
            # Reraise outside the task group so FastAPI can handle HTTPException.
            error = exc
        finally:
            group.cancel_scope.cancel()
    check_client(stop)
    if error is not None:
        raise error
    return result
