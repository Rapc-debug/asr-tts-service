"""Replay incremental text and measure underruns if playback starts on the first PCM frame."""

import argparse
import asyncio
import json
import math
import wave
from contextlib import AsyncExitStack
from pathlib import Path
from time import perf_counter
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import websockets


def playback_metrics(chunks, clock="arrival_ms"):
    if not chunks:
        raise ValueError("No audio received")
    play_until = chunks[0][clock]
    gaps = []
    for chunk in chunks:
        delay = max(0, chunk[clock] - play_until)
        if delay:
            gaps.append(delay)
        play_until = max(play_until, chunk[clock]) + chunk["audio_ms"]
    return {"first_ms": chunks[0][clock], "audio_ms": round(sum(c["audio_ms"] for c in chunks), 1),
            "stall_total_ms": round(sum(gaps), 1), "stall_max_ms": round(max(gaps, default=0), 1),
            "stalls": len(gaps)}


async def replay(url, text, *, fragment_chars=2, interval=0.12, pause=0, wav_path=None, trace_chunks=False,
                 pause_after_first=False, asr_wav=None):
    chunks = []
    pcm = bytearray()
    rate = None
    if trace_chunks:
        parts = urlsplit(url)
        query = dict(parse_qsl(parts.query), trace_chunks="true")
        url = urlunsplit(parts._replace(query=urlencode(query)))
    async with AsyncExitStack() as stack:
        if asr_wav:
            import httpx

            # Client setup can synchronously load TLS configuration. Keep it
            # outside the measured replay so it cannot delay text or PCM frames.
            client = await stack.enter_async_context(httpx.AsyncClient(timeout=150))
        ws = await stack.enter_async_context(websockets.connect(url))
        ready = json.loads(await ws.recv())
        if ready.get("type") != "ready":
            raise RuntimeError(ready)
        start = perf_counter()
        first_sent = asyncio.Event()

        async def feed():
            pieces = [text[i:i + fragment_chars] for i in range(0, len(text), fragment_chars)]
            pause_at = 1 if pause_after_first else len(pieces) // 2
            for index, piece in enumerate(pieces):
                if index:
                    await asyncio.sleep(interval + (pause if index == pause_at else 0))
                await ws.send(json.dumps({"type": "text", "text": piece}, ensure_ascii=False))
                if index == 0:
                    first_sent.set()
            await ws.send('{"type":"end"}')
            return round((perf_counter() - start) * 1000, 1)

        async def receive():
            nonlocal rate
            while True:
                frame = await ws.recv()
                if isinstance(frame, bytes):
                    arrival = round((perf_counter() - start) * 1000, 1)
                    if rate is None or not frame or len(frame) % 2:
                        raise ValueError("Invalid PCM frame")
                    chunks.append({"arrival_ms": arrival, "audio_ms": 500 * len(frame) / rate})
                    if wav_path:
                        pcm.extend(frame)
                else:
                    event = json.loads(frame)
                    if event.get("type") == "audio" and event.get("format") == "s16le" and event.get("channels") == 1:
                        rate = event["sample_rate"]
                    elif event.get("type") == "chunk_timing" and chunks and event["index"] == len(chunks) - 1:
                        chunks[-1].update(generated_ms=event["generated_ms"], sent_ms=event["sent_ms"],
                                          model_to_send_ms=round(event["sent_ms"] - event["generated_ms"], 2))
                    elif event.get("type") == "done":
                        if trace_chunks and not all("generated_ms" in chunk for chunk in chunks):
                            raise ValueError("Missing chunk timing")
                        return round((perf_counter() - start) * 1000, 1)
                    else:
                        raise RuntimeError(event)

        async def recognize():
            parts = urlsplit(url)
            suffix = "/api/v1/tts/synthesize/duplex"
            if not parts.path.endswith(suffix):
                raise ValueError("Cannot derive the ASR endpoint from this WebSocket URL")
            endpoint = urlunsplit(("https" if parts.scheme == "wss" else "http", parts.netloc,
                                   parts.path[:-len(suffix)] + "/api/v1/asr/recognize", "", ""))
            await first_sent.wait()
            await asyncio.sleep(0.4)
            with Path(asr_wav).open("rb") as audio:
                sent = perf_counter()
                response = await client.post(endpoint, files={"file": ("speech.wav", audio, "audio/wav")})
            return {"status": response.status_code, "request_id": response.headers.get("x-request-id"),
                    "started_ms": round((sent - start) * 1000, 1),
                    "elapsed_ms": round((perf_counter() - sent) * 1000, 1)}

        tasks = [asyncio.create_task(f()) for f in (feed, receive)]
        if asr_wav:
            tasks.append(asyncio.create_task(recognize()))
        try:
            input_end, done, *asr_results = await asyncio.gather(*tasks)
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    metrics = playback_metrics(chunks)
    if asr_results:
        metrics["concurrent_asr"] = asr_results[0]
    if trace_chunks:
        # Each stall estimate uses gaps within one clock domain, even if the
        # client is on another host. generated_ms and sent_ms share the server clock.
        metrics["worker_stall_total_ms"] = playback_metrics(chunks, "generated_ms")["stall_total_ms"]
        metrics["server_stall_total_ms"] = playback_metrics(chunks, "sent_ms")["stall_total_ms"]
        metrics["max_model_to_send_ms"] = max(c["model_to_send_ms"] for c in chunks)
    if wav_path:
        Path(wav_path).parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(wav_path), "wb") as out:
            out.setparams((1, 2, rate, 0, "NONE", "not compressed"))
            out.writeframes(pcm)
    return {**metrics, "request_id": ready["request_id"], "input_end_ms": input_end, "done_ms": done,
            "sample_rate": rate, "chunks": chunks}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text")
    parser.add_argument("--url", default="ws://127.0.0.1:8081/api/v1/tts/synthesize/duplex")
    parser.add_argument("--pause", type=float, default=0, help="Extra seconds at the midpoint or after the first fragment")
    parser.add_argument("--interval", type=float, default=0.12, help="Seconds between two-character fragments")
    parser.add_argument("--wav", type=Path)
    parser.add_argument("--trace-chunks", action="store_true", help="Include worker-ready and server-send timestamps")
    parser.add_argument("--pause-after-first", action="store_true", help="Apply --pause after the first two characters")
    parser.add_argument("--asr-wav", type=Path, help="Submit this recording on the same server during the replay")
    args = parser.parse_args()
    if not 0 < len(args.text) <= 1000 or not args.text.strip():
        parser.error("Provide 1 to 1000 characters of speech text")
    if not all(math.isfinite(delay) and delay >= 0 for delay in (args.pause, args.interval)):
        parser.error("Provide finite, nonnegative delays")
    print(json.dumps(asyncio.run(replay(args.url, args.text, pause=args.pause, interval=args.interval,
                                        wav_path=args.wav, trace_chunks=args.trace_chunks,
                                        pause_after_first=args.pause_after_first, asr_wav=args.asr_wav)), indent=2))
