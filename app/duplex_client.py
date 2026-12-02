"""Async client for one interruptible LLM-to-speech turn."""

import asyncio
import json
import math
from contextlib import AsyncExitStack

import websockets


async def speak(deltas, on_pcm, url="ws://127.0.0.1:8081/api/v1/tts/synthesize/duplex",
                *, start_buffer_ms=0, stop_playback=None, drain_playback=None, ready_timeout=10):
    """Feed text increments and deliver ordered PCM. Cancel the task on speech onset.

    on_pcm(data, rate) and drain_playback() are async. stop_playback() synchronously
    discards queued device audio, including when cancellation happens during drain.
    """
    if not math.isfinite(start_buffer_ms) or start_buffer_ms < 0:
        raise ValueError("start_buffer_ms must be finite and nonnegative")
    if not math.isfinite(ready_timeout) or ready_timeout <= 0:
        raise ValueError("ready_timeout must be finite and positive")

    async with AsyncExitStack() as stack:
        source = aiter(deltas)
        if hasattr(source, "aclose"):
            stack.push_async_callback(source.aclose)
        ws = await stack.enter_async_context(websockets.connect(url, max_queue=8, close_timeout=1))
        ready = json.loads(await asyncio.wait_for(ws.recv(), ready_timeout))
        if ready.get("type") != "ready":
            raise RuntimeError(ready)

        async def send_text():
            async for delta in source:
                if delta:
                    await ws.send(json.dumps({"type": "text", "text": delta}, ensure_ascii=False))
            await ws.send('{"type":"end"}')

        async def receive():
            rate = None
            first = True
            while True:
                frame = await ws.recv()
                if isinstance(frame, bytes):
                    if not rate or not frame or len(frame) % 2:
                        raise ValueError("Invalid PCM frame")
                    if first and start_buffer_ms:
                        await asyncio.sleep(start_buffer_ms / 1000)
                    first = False
                    await on_pcm(frame, rate)
                    continue
                event = json.loads(frame)
                if (event.get("type") == "audio" and event.get("format") == "s16le"
                        and event.get("channels") == 1 and isinstance(event.get("sample_rate"), int)
                        and event["sample_rate"] > 0):
                    rate = event["sample_rate"]
                elif event.get("type") == "done" and not first:
                    if drain_playback is not None:
                        await drain_playback()
                    return
                elif event.get("type") != "chunk_timing":
                    raise RuntimeError(event)

        sending = asyncio.create_task(send_text())
        receiving = asyncio.create_task(receive())
        try:
            done, _ = await asyncio.wait((sending, receiving), return_when=asyncio.FIRST_COMPLETED)
            if sending in done:
                sending.result()
            await asyncio.shield(receiving)
        except BaseException:
            receiving.cancel()
            if stop_playback is not None:
                stop_playback()
            raise
        finally:
            sending.cancel()
            receiving.cancel()
            # Notify the server even if the LLM iterator takes time to close.
            await asyncio.gather(ws.close(), sending, receiving, return_exceptions=True)
