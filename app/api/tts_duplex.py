"""Incremental LLM text in, PCM frames out, over one WebSocket."""

import json
from queue import Queue
from threading import Event
from time import perf_counter_ns
from typing import Literal
from uuid import uuid4

import anyio
from fastapi import APIRouter, HTTPException, WebSocket, WebSocketDisconnect
from starlette.concurrency import run_in_threadpool
from starlette.websockets import WebSocketState

from app.api import tts_routes as tts
from app.request_limits import MAX_TTS_BODY_BYTES
from app.telemetry import request_id
from app.tts.text import split_ready_text

router = APIRouter(prefix="/api/v1/tts", tags=["TTS"])
INPUT_IDLE_SECONDS = 15
START_CHARS = 4


def _fragment(frame):
    raw = frame.get("text")
    if raw is None:
        raise HTTPException(400, "请发送 JSON 文本帧")
    if len(raw) > MAX_TTS_BODY_BYTES or len(raw.encode("utf-8")) > MAX_TTS_BODY_BYTES:
        raise HTTPException(413, "文本帧过大")
    try:
        message = json.loads(raw)
    except (ValueError, RecursionError):
        raise HTTPException(400, "无效的 JSON 文本帧") from None
    if message == {"type": "end"}:
        return None
    if isinstance(message, dict) and message.get("type") == "text":
        delta = message.get("text")
        if isinstance(delta, str) and delta and not any(0xD800 <= ord(ch) <= 0xDFFF for ch in delta):
            return delta
    raise HTTPException(400, "需要非空 text 增量或 end 帧")


@router.websocket("/synthesize/duplex")
async def synthesize_duplex(socket: WebSocket, speaker: str | None = None, trace_chunks: bool = False,
                            prompt_mode: Literal["zero_shot", "cross_lingual"] = "zero_shot"):
    identifier = uuid4().hex
    token = request_id.set(identifier)
    stop = Event()
    # Every queued delta contains at least one character. One extra position is for EOF.
    updates = Queue(maxsize=tts.MAX_TEXT_LENGTH + 1)
    started = anyio.Event()
    initial = ""
    error = None
    peer_gone = False
    ended = False
    origin = perf_counter_ns()

    async def read_input():
        nonlocal initial, error, peer_gone, ended
        size = 0
        ready_chars = 0
        pending = ""
        try:
            while True:
                with anyio.fail_after(None if ended else INPUT_IDLE_SECONDS):
                    frame = await socket.receive()
                if frame["type"] == "websocket.disconnect":
                    peer_gone = True
                    return
                if ended:
                    raise HTTPException(400, "end 之后不能再发送输入")
                delta = _fragment(frame)
                if delta is None:
                    if not initial.strip():
                        raise HTTPException(400, "合成文本为空")
                    ended = True
                    updates.put_nowait(None)
                    started.set()
                    continue
                size += len(delta)
                if size > tts.MAX_TEXT_LENGTH:
                    raise HTTPException(413, f"每次合成最多 {tts.MAX_TEXT_LENGTH} 字符")
                if started.is_set():
                    updates.put_nowait(delta)
                    continue
                if not initial.strip():
                    initial += delta
                else:
                    updates.put_nowait(delta)
                ready, pending = split_ready_text(pending + delta)
                ready_chars += sum(not char.isspace() for part in ready for char in part)
                if ready_chars >= START_CHARS:
                    started.set()
        except TimeoutError:
            error = HTTPException(408, "等待下一段文本超时")
        except HTTPException as exc:
            error = exc
        finally:
            stop.set()
            group.cancel_scope.cancel()

    async def send_chunk(index, rate, data, generated=None):
        with anyio.fail_after(tts.STREAM_WRITE_SECONDS):
            if index == 0:
                await socket.send_json({"type": "audio", "format": "s16le", "sample_rate": rate, "channels": 1})
            await socket.send_bytes(data)
            if generated is not None:
                sent = perf_counter_ns()
                await socket.send_json({"type": "chunk_timing", "index": index,
                                        "generated_ms": (generated - origin) / 1e6,
                                        "sent_ms": (sent - origin) / 1e6})

    def open_stream():
        _, voice = tts._validate_request(tts.TTSRequest(text=initial, speaker=speaker))
        options = {"trace_chunks": True} if trace_chunks else {}
        if prompt_mode == "cross_lingual":
            options["cross_lingual"] = True
        return tts._stream_pcm(initial, voice, disconnected=stop, text_updates=updates, **options)

    try:
        with anyio.fail_after(tts.STREAM_WRITE_SECONDS):
            await socket.accept()
            await socket.send_json({"type": "ready", "request_id": identifier})
        async with anyio.create_task_group() as group:
            group.start_soon(read_input)
            try:
                await started.wait()
                chunks = await run_in_threadpool(open_stream)
                buffer = tts.PCMBuffer()
                group.start_soon(run_in_threadpool, buffer.produce, chunks)
                index = 0
                async with buffer.pending:
                    async for chunk in buffer.pending:
                        await send_chunk(index, *chunk)
                        index += 1
                if buffer.error is not None:
                    raise buffer.error
                if not ended or index == 0:
                    raise HTTPException(500, "语音合成未完整结束")
            except HTTPException as exc:
                if error is None:
                    error = exc
            except TimeoutError:
                error = HTTPException(408, "向客户端写入音频超时")
            except tts.StreamDeliveryError:
                error = HTTPException(429, "客户端接收音频过慢")
            except (WebSocketDisconnect, OSError):
                peer_gone = True
            except Exception as exc:
                tts.logger.error("request_id=%s stage=tts_duplex outcome=%s", identifier, type(exc).__name__)
                error = HTTPException(500, "语音合成失败")
            finally:
                stop.set()
                group.cancel_scope.cancel()
        if not peer_gone:
            with anyio.fail_after(tts.STREAM_WRITE_SECONDS):
                if error is None:
                    await socket.send_json({"type": "done"})
                    await socket.close()
                else:
                    message = {"type": "error", "status": error.status_code, "detail": error.detail}
                    if error.headers and "Retry-After" in error.headers:
                        message["retry_after_seconds"] = int(error.headers["Retry-After"])
                    await socket.send_json(message)
                    code = 1013 if error.status_code == 503 else 1011 if error.status_code >= 500 else 1008
                    await socket.close(code=code)
    except TimeoutError:
        if socket.application_state == WebSocketState.CONNECTED:
            with anyio.move_on_after(tts.STREAM_WRITE_SECONDS):
                try:
                    await socket.close(code=1013)
                except (WebSocketDisconnect, OSError):
                    pass
    except (WebSocketDisconnect, OSError):
        pass
    finally:
        stop.set()
        request_id.reset(token)
