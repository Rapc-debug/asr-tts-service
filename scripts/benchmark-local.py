"""Run a repeatable mixed ASR/TTS workload on a local GPU."""

import argparse
import io
import json
import logging
import math
import os
import socket
import sys
import wave
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
from pathlib import Path
from threading import Barrier, Thread
from time import monotonic, perf_counter, sleep
from urllib.parse import urlsplit

import uvicorn

ROOT = Path(__file__).resolve().parents[1]
ASR = "/api/v1/asr/recognize"
JOBS = "/api/v1/asr/jobs"
WAV = "/api/v1/tts/synthesize/audio"
STREAM = "/api/v1/tts/synthesize/stream"
BOUNDARY = "local-gpu-benchmark"
MULTIPART = f"multipart/form-data; boundary={BOUNDARY}"
TTS_BODY = json.dumps({"text": "这是本地混合负载验收测试。"}).encode()
STREAM_BODY = json.dumps({
    "text": "这是语音服务的流式合成验收。收到第一段音频后，客户端可以边接收后续内容边播放。"
}).encode()


class StageRecords(logging.Handler):
    def __init__(self):
        super().__init__()
        self.records = {}

    def emit(self, record):
        fields = dict(part.split("=", 1) for part in record.getMessage().split() if "=" in part)
        identifier, stage = fields.get("request_id"), fields.get("stage")
        if identifier and stage in {
            "queue", "asr_preprocess", "asr_decode", "asr_inference", "tts_inference", "tts_first_audio",
            "tts_model_ready", "tts_model_generate", "tts_wav_encode", "tts_ipc_overhead",
        }:
            self.records.setdefault(identifier, {})[stage] = {
                "duration_ms": float(fields["duration_ms"]), "outcome": fields["outcome"],
            }

    def get(self, identifier):
        with self.lock:
            return dict(self.records.get(identifier, {}))


def upload(data):
    return (
        f"--{BOUNDARY}\r\n"
        'Content-Disposition: form-data; name="file"; filename="benchmark.wav"\r\n'
        "Content-Type: audio/wav\r\n\r\n"
    ).encode() + data + f"\r\n--{BOUNDARY}--\r\n".encode()


def read_wav(path):
    with wave.open(str(path), "rb") as wav:
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (16000, 1, 2):
            raise ValueError(f"Expected 16 kHz mono PCM16 WAV: {path}")
        frames = wav.readframes(16000 * 295)
        if not frames:
            raise ValueError(f"Empty WAV: {path}")
        return frames


def pack_wav(frames):
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as output:
        output.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        output.writeframes(frames)
    return upload(buffer.getvalue())


def request(port, path, payload=None, mime=None, *, audio=False):
    client = HTTPConnection("127.0.0.1", port, timeout=150)
    started = perf_counter()
    try:
        client.request("GET" if payload is None else "POST", path, payload, {"Content-Type": mime} if mime else {})
        response = client.getresponse()
        first = response.read(1024) if audio and response.status == 200 else b""
        first_ms = (perf_counter() - started) * 1000 if first else None
        body = first + response.read()
        headers = {name.lower(): value for name, value in response.getheaders()}
        return response.status, headers, body, (perf_counter() - started) * 1000, first_ms
    finally:
        client.close()


def checked_json(response, expected=200):
    status, _, body, _, _ = response
    if status != expected:
        raise RuntimeError(f"Expected HTTP {expected}, received {status}: {body[:400]!r}")
    return json.loads(body)


def check_wav(body):
    with wave.open(io.BytesIO(body), "rb") as wav:
        if wav.getnframes() == 0 or wav.getframerate() != 24000:
            raise RuntimeError("TTS returned empty audio or an unexpected sample rate")


def wait_for_job(port, submitted):
    deadline = monotonic() + 150
    job_id = checked_json(submitted, 202)["job_id"]
    job_path = urlsplit(submitted[1]["location"]).path
    if job_path != f"{JOBS}/{job_id}":
        raise RuntimeError("ASR job returned an invalid status URL")
    while True:
        state = checked_json(request(port, job_path))
        if state["status"] == "succeeded" and state["result"]["text"]:
            return
        if state["status"] not in ("queued", "running") or monotonic() >= deadline:
            raise RuntimeError(f"ASR job did not finish successfully: {state['status']}, {state['error']}")
        sleep(0.3)


def mixed_round(port, stages, workload):
    barrier = Barrier(len(workload))

    def exercise(item):
        label, path, payload, mime = item
        barrier.wait(timeout=10)
        started = perf_counter()
        response = request(port, path, payload, mime, audio=path == WAV)
        status, headers, body, elapsed, first = response
        accepted_job = path == JOBS and status == 202
        submit_ms = None
        if accepted_job:
            wait_for_job(port, response)
            submit_ms = round(elapsed, 1)
            elapsed = (perf_counter() - started) * 1000
        if status == 200:
            if path == WAV:
                check_wav(body)
            elif not json.loads(body)["text"]:
                raise RuntimeError(f"Empty transcript for {label}")
        identifier = headers.get("x-request-id")
        measurements = stages.get(identifier)
        outcome = "job_succeeded" if accepted_job else str(status)
        if status == 503:
            for stage in ("asr_preprocess", "queue"):
                if stage in measurements and measurements[stage]["outcome"] in ("full", "timeout"):
                    outcome = f"{stage}_{measurements[stage]['outcome']}"
                    break
        return {"route": label, "status": status, "outcome": outcome, "ms": round(elapsed, 1), "submit_ms": submit_ms,
                "first_audio_ms": first, "request_id": identifier, "stages": measurements}

    with ThreadPoolExecutor(max_workers=len(workload)) as pool:
        return list(pool.map(exercise, workload))


def extended_checks(port, long_audio):
    job_started = monotonic()
    submitted = request(port, JOBS, long_audio, MULTIPART)
    wait_for_job(port, submitted)
    job_result_ms = (monotonic() - job_started) * 1000
    stream = request(port, STREAM, STREAM_BODY, "application/json", audio=True)
    status, headers, pcm, elapsed, first = stream
    if (status != 200 or first is None or len(pcm) % 2 or len(pcm) <= 1024
            or headers.get("x-audio-format") != "s16le" or headers.get("x-audio-channels") != "1"
            or headers.get("x-audio-sample-rate") != "24000"):
        raise RuntimeError(f"Unexpected streaming TTS response: status={status}, bytes={len(pcm)}")
    wav = request(port, WAV, STREAM_BODY, "application/json", audio=True)
    if wav[0] != 200:
        raise RuntimeError(f"WAV comparison failed with HTTP {wav[0]}")
    check_wav(wav[2])
    return {
        "asr_job_submit_ms": round(submitted[3], 1),
        "asr_job_result_ms": round(job_result_ms, 1),
        "tts_stream_first_audio_ms": round(first, 1), "tts_stream_total_ms": round(elapsed, 1),
        "tts_stream_sample_rate": int(headers["x-audio-sample-rate"]), "tts_stream_bytes": len(pcm),
        "tts_wav_first_audio_ms": round(wav[4], 1),
    }


def p95(values):
    return round(sorted(values)[math.ceil(len(values) * 0.95) - 1], 1) if values else None


def summarize(results):
    routes = {}
    for label in ("short_asr", "medium_asr", "long_asr", "tts"):
        entries = [entry for entry in results if entry["route"] == label]
        routes[label] = {
            "outcomes": Counter(entry["outcome"] for entry in entries),
            "p95_success_ms": p95([entry["ms"] for entry in entries if entry["status"] in (200, 202)]),
        }
    return {"requests": len(results), "statuses": Counter(entry["status"] for entry in results), "routes": routes}


def run(args, port, stages):
    frames = read_wav(args.wav)
    short_frames = read_wav(args.short_wav) if args.short_wav else frames
    short = pack_wav(short_frames[:16000 * 2 * 7])
    medium = pack_wav(frames)
    long = pack_wav((frames * 4)[:16000 * 2 * 295])
    health = checked_json(request(port, "/health"))
    if not health["cuda_available"]:
        raise RuntimeError("This benchmark requires a CUDA-capable local environment")
    checked_json(request(port, "/api/v1/tts/ready"))
    solo = request(port, ASR, long, MULTIPART)
    if not checked_json(solo)["text"]:
        raise RuntimeError("The standalone long audio contains no recognized speech")
    wav = request(port, WAV, TTS_BODY, "application/json", audio=True)
    if wav[0] != 200:
        raise RuntimeError(f"TTS smoke request returned HTTP {wav[0]}")
    check_wav(wav[2])
    modes = ("sync", "async") if args.medium_mode == "compare" else (args.medium_mode,)
    profiles = [(mode, mode, None) for mode in modes]
    if args.compare_short_asr:
        from app.inference import _inference_queue

        configured_burst = _inference_queue.short_asr_burst
        if configured_burst == 0:
            raise ValueError("Short ASR comparison requires a positive INFERENCE_SHORT_ASR_BURST")
        profiles = [("alternating", args.medium_mode, 0), ("short_asr_first", args.medium_mode, configured_burst)]
    by_profile = {name: [] for name, _, _ in profiles}
    results = []
    for index in range(args.rounds):
        for name, mode, short_burst in (profiles if index % 2 == 0 else reversed(profiles)):
            if short_burst is not None:
                _inference_queue.short_asr_burst = short_burst
            workload = [
                ("short_asr", ASR, short, MULTIPART), ("long_asr", JOBS if args.async_long else ASR, long, MULTIPART),
                ("tts", WAV, TTS_BODY, "application/json"), ("short_asr", ASR, short, MULTIPART),
                ("medium_asr", JOBS if mode == "async" else ASR, medium, MULTIPART),
                ("tts", WAV, TTS_BODY, "application/json"),
            ]
            batch = mixed_round(port, stages, workload)
            for entry in batch:
                entry.update(round=index + 1, medium_mode=mode, profile=name)
            results.extend(batch)
            by_profile[name].extend(batch)
    if args.compare_short_asr:
        _inference_queue.short_asr_burst = configured_burst
    report = {
        **summarize(results),
        "standalone_long_asr_ms": round(solo[3], 1), "standalone_tts_ms": round(wav[3], 1),
        "results": results,
    }
    if args.medium_mode == "compare":
        report["medium_profiles"] = {name: summarize(entries) for name, entries in by_profile.items()}
    if args.compare_short_asr:
        report["short_asr_profiles"] = {name: summarize(entries) for name, entries in by_profile.items()}
    if args.extended:
        report["extended"] = extended_checks(port, long)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path, help="16 kHz mono PCM16 WAV with speech")
    parser.add_argument("--short-wav", type=Path, help="Optional short speech WAV of the same format")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--app-dir", type=Path, default=ROOT, help="Source root for an alternate revision")
    parser.add_argument("--extended", action="store_true", help="Also verify ASR jobs and streaming TTS")
    parser.add_argument("--async-long", action="store_true", help="Submit the long ASR request in each round as a job")
    parser.add_argument("--medium-mode", choices=("sync", "async", "compare"), default="sync",
                        help="Route medium ASR synchronously, via jobs, or compare the two in alternating rounds")
    parser.add_argument("--compare-short-asr", action="store_true",
                        help="Compare normal alternation and short ASR priority on one warm server")
    parser.add_argument("--report", type=Path, help="Save results as JSON")
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    if args.compare_short_asr and args.medium_mode == "compare":
        parser.error("Compare one variable at a time by choosing sync or async for --medium-mode")
    sys.path.insert(0, str(args.app_dir.resolve()))
    os.environ["TTS_PRELOAD"] = "1"
    os.environ.setdefault("MODELSCOPE_CACHE", str(ROOT / "venv" / "modelscope-cache"))
    os.environ["PATH"] = str(ROOT / "venv" / "bin") + os.pathsep + os.environ["PATH"]
    for variable, directory in {
        "ASR_MODEL_PATH": "speech_paraformer-large-vad-punc_asr_nat-zh-cn-16k-common-vocab8404-pytorch",
        "VAD_MODEL_PATH": "speech_fsmn_vad_zh-cn-16k-common-pytorch",
        "PUNC_MODEL_PATH": "punc_ct-transformer_cn-en-common-vocab471067-large",
        "SPK_MODEL_PATH": "speech_campplus_sv_zh-cn_16k-common",
        "TTS_MODEL_PATH": "CosyVoice2-0.5B",
    }.items():
        os.environ.setdefault(variable, str(ROOT / "models" / directory))

    server = uvicorn.Server(uvicorn.Config("app.main:app", access_log=False))
    stages = StageRecords()
    logger = logging.getLogger("uvicorn.error.service")
    logger.addHandler(stages)
    with socket.create_server(("127.0.0.1", 0)) as listener:
        port = listener.getsockname()[1]
        thread = Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        thread.start()
        try:
            deadline = monotonic() + 320
            while thread.is_alive() and not server.started and monotonic() < deadline:
                sleep(0.2)
            if not server.started:
                raise RuntimeError("The API did not become ready")
            report = run(args, port, stages)
            encoded = json.dumps(report, indent=2)
            if args.report:
                args.report.parent.mkdir(parents=True, exist_ok=True)
                args.report.write_text(encoded + "\n", encoding="utf-8")
            print(encoded, flush=True)
            if any(entry["status"] not in (200, 202, 503) for entry in report["results"]):
                raise RuntimeError("The mixed load returned an unexpected HTTP status")
        finally:
            server.should_exit = True
            thread.join(35)
            logger.removeHandler(stages)


if __name__ == "__main__":
    main()
