"""Async client for one interruptible LLM-to-speech turn."""

import asyncio
import json
import math
from contextlib import AsyncExitStack

import websockets


async def speak(deltas, on_pcm, url="ws://127.0.0.1:8081/api/v1/tts/synthesize/duplex",
                *, start_buffer_ms=0, stop_playback=None, drain_playback=None, ready_timeout=10,
                audio_idle_timeout=150):
    """Feed text increments and deliver ordered PCM. Cancel the task on speech onset.

    on_pcm(data, rate) and drain_playback() are async. stop_playback() synchronously
    discards queued device audio, including when cancellation happens during drain.
    """
    if not math.isfinite(start_buffer_ms) or start_buffer_ms < 0:
        raise ValueError("start_buffer_ms must be finite and nonnegative")
    if not math.isfinite(ready_timeout) or ready_timeout <= 0:
        raise ValueError("ready_timeout must be finite and positive")
    if not math.isfinite(audio_idle_timeout) or audio_idle_timeout <= 0:
        raise ValueError("audio_idle_timeout must be finite and positive")

    async with AsyncExitStack() as stack:
        source = aiter(deltas)
        if hasattr(source, "aclose"):
            stack.push_async_callback(source.aclose)
        ws = await stack.enter_async_context(websockets.connect(url, max_queue=8, close_timeout=1))
        ready = json.loads(await asyncio.wait_for(ws.recv(), ready_timeout))
        if ready.get("type") != "ready":
            raise RuntimeError(ready)

        end_started = False

        async def send_text():
            nonlocal end_started
            async for delta in source:
                if delta:
                    await ws.send(json.dumps({"type": "text", "text": delta}, ensure_ascii=False))
            # The peer can acknowledge the frame before local send flow control returns.
            end_started = True
            await asyncio.wait_for(ws.send('{"type":"end"}'), audio_idle_timeout)

        rate = None

        async def next_audio():
            nonlocal rate
            while True:
                frame = await ws.recv()
                if isinstance(frame, bytes):
                    if not rate or not frame or len(frame) % 2:
                        raise ValueError("Invalid PCM frame")
                    return frame
                event = json.loads(frame)
                if (event.get("type") == "audio" and rate is None and event.get("format") == "s16le"
                        and type(event.get("channels")) is int and event["channels"] == 1
                        and type(event.get("sample_rate")) is int
                        and event["sample_rate"] > 0):
                    rate = event["sample_rate"]
                elif event.get("type") == "done":
                    if not end_started:
                        raise RuntimeError("Turn ended before all input was sent")
                    await sending
                    return None
                elif event.get("type") != "chunk_timing":
                    raise RuntimeError(event)

        async def read_with_deadline():
            if sending.done():
                sending.result()
                return await asyncio.wait_for(next_audio(), audio_idle_timeout)
            # end can be sent while a read is already pending.
            pending = asyncio.create_task(next_audio())
            try:
                await asyncio.wait((sending, pending), return_when=asyncio.FIRST_COMPLETED)
                if pending.done():
                    return pending.result()
                sending.result()
                return await asyncio.wait_for(pending, audio_idle_timeout)
            finally:
                if not pending.done():
                    pending.cancel()
                    await asyncio.gather(pending, return_exceptions=True)

        async def receive():
            first = True
            while (frame := await read_with_deadline()) is not None:
                if first and start_buffer_ms:
                    await asyncio.sleep(start_buffer_ms / 1000)
                first = False
                await on_pcm(frame, rate)
            if first:
                raise RuntimeError("Turn ended without PCM")
            if drain_playback is not None:
                await drain_playback()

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
