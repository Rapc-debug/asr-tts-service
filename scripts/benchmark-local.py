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
TTS_TEXT = "这是本地混合负载验收测试。"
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


class JobIncomplete(RuntimeError):
    def __init__(self, state):
        super().__init__(f"ASR job did not finish successfully: {state['status']}, {state['error']}")
        self.outcome = "job_poll_timeout" if state["status"] in ("queued", "running") else "job_failed"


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
    wait_seconds = float(os.getenv("ASR_JOB_WAIT_SECONDS", "300"))
    execution_seconds = float(os.getenv("INFERENCE_EXECUTION_SECONDS", "120"))
    deadline = monotonic() + wait_seconds + execution_seconds + 10
    job_id = checked_json(submitted, 202)["job_id"]
    job_path = urlsplit(submitted[1]["location"]).path
    if job_path != f"{JOBS}/{job_id}":
        raise RuntimeError("ASR job returned an invalid status URL")
    while True:
        state = checked_json(request(port, job_path))
        if state["status"] == "succeeded" and state["result"]["text"]:
            return
        if state["status"] not in ("queued", "running") or monotonic() >= deadline:
            raise JobIncomplete(state)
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
        outcome = str(status)
        submit_ms = None
        if accepted_job:
            submit_ms = round(elapsed, 1)
            try:
                wait_for_job(port, response)
            except JobIncomplete as exc:
                outcome = exc.outcome
            else:
                outcome = "job_succeeded"
            elapsed = (perf_counter() - started) * 1000
        if status == 200:
            if path == WAV:
                check_wav(body)
            elif not json.loads(body)["text"]:
                raise RuntimeError(f"Empty transcript for {label}")
        identifier = headers.get("x-request-id")
        measurements = stages.get(identifier)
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
            "p95_success_ms": p95([entry["ms"] for entry in entries if entry["outcome"] in ("200", "job_succeeded")]),
        }
    return {
        "requests": len(results),
        "completed": sum(entry["outcome"] in ("200", "job_succeeded") for entry in results),
        "statuses": Counter(entry["status"] for entry in results),
        "routes": routes,
    }


def run(args, port, stages):
    frames = read_wav(args.wav)
    short_frames = read_wav(args.short_wav) if args.short_wav else frames
    short = pack_wav(short_frames[:16000 * 2 * 7])
    medium = pack_wav(frames)
    long = pack_wav((frames * 4)[:16000 * 2 * 295])
    tts_body = json.dumps({"text": args.tts_text}).encode()
    health = checked_json(request(port, "/health"))
    if not health["cuda_available"]:
        raise RuntimeError("This benchmark requires a CUDA-capable local environment")
    checked_json(request(port, "/api/v1/tts/ready"))
    solo = request(port, ASR, long, MULTIPART)
    if not checked_json(solo)["text"]:
        raise RuntimeError("The standalone long audio contains no recognized speech")
    wav = request(port, WAV, tts_body, "application/json", audio=True)
    if wav[0] != 200:
        raise RuntimeError(f"TTS smoke request returned HTTP {wav[0]}")
    check_wav(wav[2])
    modes = ("sync", "async") if args.medium_mode == "compare" else (args.medium_mode,)
    profiles = [(mode, mode, {}) for mode in modes]
    queue = None
    if args.compare_short_asr or args.compare_wait_seconds:
        from app.inference import _inference_queue

        queue = _inference_queue
    if args.compare_short_asr:
        configured_burst = queue.short_asr_burst
        if configured_burst == 0:
            raise ValueError("Short ASR comparison requires a positive INFERENCE_SHORT_ASR_BURST")
        profiles = [
            ("alternating", args.medium_mode, {"short_asr_burst": 0}),
            ("short_asr_first", args.medium_mode, {"short_asr_burst": configured_burst}),
        ]
    elif args.compare_wait_seconds:
        profiles = [
            (f"wait_{seconds!r}s", args.medium_mode, {"wait_seconds": seconds})
            for seconds in args.compare_wait_seconds
        ]
    original = {key: getattr(queue, key) for key in profiles[0][2]}
    by_profile = {name: [] for name, _, _ in profiles}
    results = []
    try:
        for index in range(args.rounds):
            for name, mode, settings in (profiles if index % 2 == 0 else reversed(profiles)):
                for key, value in settings.items():
                    setattr(queue, key, value)
                workload = [
                    ("short_asr", ASR, short, MULTIPART),
                    ("long_asr", JOBS if args.async_long else ASR, long, MULTIPART),
                    ("tts", WAV, tts_body, "application/json"),
                    ("short_asr", ASR, short, MULTIPART),
                    ("medium_asr", JOBS if mode == "async" else ASR, medium, MULTIPART),
                    ("tts", WAV, tts_body, "application/json"),
                ]
                batch = mixed_round(port, stages, workload)
                for entry in batch:
                    entry.update(round=index + 1, medium_mode=mode, profile=name)
                results.extend(batch)
                by_profile[name].extend(batch)
    finally:
        for key, value in original.items():
            setattr(queue, key, value)
    report = {
        **summarize(results),
        "asr_device_override": os.getenv("ASR_DEVICE"),
        "tts_text_chars": len(args.tts_text),
        "standalone_long_asr_ms": round(solo[3], 1), "standalone_tts_ms": round(wav[3], 1),
        "results": results,
    }
    if args.medium_mode == "compare":
        report["medium_profiles"] = {name: summarize(entries) for name, entries in by_profile.items()}
    if args.compare_short_asr:
        report["short_asr_profiles"] = {name: summarize(entries) for name, entries in by_profile.items()}
    if args.compare_wait_seconds:
        report["wait_profiles"] = {
            name: {"wait_seconds": settings["wait_seconds"], **summarize(by_profile[name])}
            for name, _, settings in profiles
        }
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
    parser.add_argument("--compare-wait-seconds", type=float, nargs=2, metavar=("FIRST", "SECOND"),
                        help="Compare two foreground queue budgets on one warm server")
    parser.add_argument("--tts-text", default=TTS_TEXT, help="Speech to synthesize in the mixed workload")
    parser.add_argument("--report", type=Path, help="Save results as JSON")
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    if sum((args.medium_mode == "compare", args.compare_short_asr, bool(args.compare_wait_seconds))) > 1:
        parser.error("Compare one variable at a time")
    if args.compare_wait_seconds and (len(set(args.compare_wait_seconds)) != 2 or any(
        not math.isfinite(seconds) or seconds <= 0 for seconds in args.compare_wait_seconds
    )):
        parser.error("--compare-wait-seconds requires two distinct, finite positive budgets")
    args.tts_text = args.tts_text.strip()
    if not 1 <= len(args.tts_text) <= 1000:
        parser.error("--tts-text requires 1 to 1000 characters")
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
            if any(entry["status"] not in (200, 202, 503) or entry["outcome"] in ("job_failed", "job_poll_timeout")
                   for entry in report["results"]):
                raise RuntimeError("The mixed load returned an unexpected HTTP status or an incomplete ASR job")
        finally:
            server.should_exit = True
            thread.join(35)
            logger.removeHandler(stages)


if __name__ == "__main__":
    main()
