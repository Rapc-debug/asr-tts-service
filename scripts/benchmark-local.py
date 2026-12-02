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
from array import array
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from http.client import HTTPConnection, IncompleteRead
from pathlib import Path
from statistics import median
from threading import Barrier, Condition, Thread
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
STREAM_TEXT = "这是语音服务的流式合成验收。收到第一段音频后，客户端可以边接收后续内容边播放。"
LONG_WAV_TEXT = (
    "您可以在订单详情中查看本次预约的最新进度，请保留确认信息。"
    "工作人员完成资料核对后会同步处理结果，您也可以在历史记录中下载电子凭证。"
)


class StageRecords(logging.Handler):
    def __init__(self):
        super().__init__()
        self.records = {}
        self.wav_segments = Counter()
        self.first_flow_starts = {}
        self.started = Condition(self.lock)

    def emit(self, record):
        fields = dict(part.split("=", 1) for part in record.getMessage().split() if "=" in part)
        identifier, stage = fields.get("request_id"), fields.get("stage")
        if identifier and stage == "tts_progress":
            if (fields.get("operation"), fields.get("phase"), fields.get("event")) == ("tts", "tts_tokens", "started"):
                with self.started:
                    self.wav_segments[identifier] += 1
                    self.started.notify_all()
            elif fields.get("operation") == "tts_stream" and fields.get("phase") == "tts_flow":
                elapsed = float(fields["elapsed_ms"])
                if fields["event"] == "started":
                    self.first_flow_starts.setdefault(identifier, elapsed)
                elif fields["event"] == "finished" and identifier in self.first_flow_starts:
                    self.records.setdefault(identifier, {}).setdefault("tts_first_flow", {
                        "duration_ms": round(elapsed - self.first_flow_starts[identifier], 1), "outcome": "ok",
                    })
        if identifier and stage in {
            "queue", "queue_resume", "asr_preprocess", "asr_decode", "asr_inference", "tts_inference", "tts_first_audio",
            "tts_model_ready", "tts_model_generate", "tts_wav_encode", "tts_ipc_overhead",
        }:
            measurements = self.records.setdefault(identifier, {})
            duration = float(fields["duration_ms"])
            outcome = {"duration_ms": duration, "outcome": fields["outcome"]}
            if stage == "queue_resume":
                prior = measurements.get(stage, {})
                outcome.update(
                    count=prior.get("count", 0) + 1,
                    duration_ms=round(prior.get("duration_ms", 0) + duration, 1),
                )
            measurements[stage] = outcome

    def get(self, identifier):
        with self.lock:
            return dict(self.records.get(identifier, {}))

    def wav_ids(self):
        with self.lock:
            return set(self.wav_segments)

    def wait_for_wav(self, seen):
        with self.started:
            if not self.started.wait_for(lambda: self.wav_segments.keys() - seen, timeout=30):
                raise RuntimeError("The WAV request did not reach token generation")
            return next(iter(self.wav_segments.keys() - seen))

    def count_wav_segments(self, identifier):
        with self.lock:
            return self.wav_segments[identifier]


class JobIncomplete(RuntimeError):
    def __init__(self, state):
        super().__init__(f"ASR job did not finish successfully: {state['status']}, {state['error']}")
        self.outcome = "job_poll_timeout" if state["status"] in ("queued", "running") else "job_failed"


class IncompleteResponse(RuntimeError):
    def __init__(self, status, headers, elapsed, first_audio):
        super().__init__(f"HTTP {status} response ended before the full body was received")
        self.response = (status, headers, b"", elapsed, first_audio)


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


def wav_bytes(frames, sample_rate):
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as output:
        output.setparams((1, 2, sample_rate, 0, "NONE", "not compressed"))
        output.writeframes(frames)
    return buffer.getvalue()


def pack_wav(frames):
    return upload(wav_bytes(frames, 16000))


def request(port, path, payload=None, mime=None, *, audio=False):
    client = HTTPConnection("127.0.0.1", port, timeout=150)
    started = perf_counter()
    try:
        client.request("GET" if payload is None else "POST", path, payload, {"Content-Type": mime} if mime else {})
        response = client.getresponse()
        headers = {name.lower(): value for name, value in response.getheaders()}
        first_ms = None
        try:
            first = response.read1(1024) if audio and response.status == 200 else b""
            first_ms = (perf_counter() - started) * 1000 if first else None
            body = first + response.read()
        except (IncompleteRead, ConnectionError, TimeoutError) as exc:
            raise IncompleteResponse(response.status, headers, (perf_counter() - started) * 1000, first_ms) from exc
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
        frames = wav.getnframes()
        if not frames or wav.getparams()[:3] != (1, 2, 24000) or len(wav.readframes(frames)) != frames * 2:
            raise RuntimeError("TTS did not return a complete 24 kHz mono PCM16 WAV")


def check_stream(response):
    status, headers, pcm, _, first = response
    if (status != 200 or first is None or not pcm or len(pcm) % 2
            or headers.get("x-audio-format") != "s16le" or headers.get("x-audio-channels") != "1"
            or headers.get("x-audio-sample-rate") != "24000"):
        raise RuntimeError(f"Unexpected streaming TTS response: status={status}, bytes={len(pcm)}")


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


def exercise_request(port, stages, item, *, listening_file=None):
    label, path, payload, mime = item
    started = perf_counter()
    try:
        response = request(port, path, payload, mime, audio=path in (WAV, STREAM))
    except IncompleteResponse as exc:
        response = exc.response
        outcome = "incomplete_response"
    else:
        outcome = str(response[0])
    status, headers, body, elapsed, first = response
    submit_ms = None
    audio = {}
    if path == JOBS and outcome == "202":
        submit_ms = round(elapsed, 1)
        try:
            wait_for_job(port, response)
        except JobIncomplete as exc:
            outcome = exc.outcome
        except IncompleteResponse:
            outcome = "incomplete_response"
        else:
            outcome = "job_succeeded"
        elapsed = (perf_counter() - started) * 1000
    if outcome == "200":
        if path == WAV:
            check_wav(body)
        elif path == STREAM:
            check_stream(response)
            if listening_file is not None:
                samples = array("h")
                samples.frombytes(body)
                if sys.byteorder != "little":
                    samples.byteswap()
                listening_file.write_bytes(wav_bytes(body, 24000))
                audio = {"file": listening_file.name, "audio_ms": round(len(samples) / 24, 1),
                         "clipped_frames": samples.count(-32768) + samples.count(32767)}
        elif not json.loads(body)["text"]:
            raise RuntimeError(f"Empty transcript for {label}")
    identifier = headers.get("x-request-id")
    measurements = stages.get(identifier)
    if outcome == "503":
        for stage in ("asr_preprocess", "queue"):
            if stage in measurements and measurements[stage]["outcome"] in ("full", "timeout"):
                outcome = f"{stage}_{measurements[stage]['outcome']}"
                break
    return {"route": label, "status": status, "outcome": outcome, "ms": round(elapsed, 1), "submit_ms": submit_ms,
            "first_audio_ms": round(first, 1) if first is not None else None,
            "request_id": identifier, "stages": measurements, **audio}


def mixed_round(port, stages, workload):
    barrier = Barrier(len(workload))

    def exercise(item):
        barrier.wait(timeout=10)
        return exercise_request(port, stages, item)

    with ThreadPoolExecutor(max_workers=len(workload)) as pool:
        return list(pool.map(exercise, workload))


def extended_checks(port, long_audio):
    job_started = monotonic()
    submitted = request(port, JOBS, long_audio, MULTIPART)
    wait_for_job(port, submitted)
    job_result_ms = (monotonic() - job_started) * 1000
    payload = json.dumps({"text": STREAM_TEXT}).encode()
    stream = request(port, STREAM, payload, "application/json", audio=True)
    check_stream(stream)
    _, headers, pcm, elapsed, first = stream
    wav = request(port, WAV, payload, "application/json", audio=True)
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


def summarize(results, labels=("short_asr", "medium_asr", "long_asr", "tts")):
    routes = {}
    for label in labels:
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


def require_gpu(port):
    health = checked_json(request(port, "/health"))
    if not health["cuda_available"]:
        raise RuntimeError("This benchmark requires a CUDA-capable local environment")
    checked_json(request(port, "/api/v1/tts/ready"))


def comparison_report(name, args, profiles, results):
    summary = {}
    for profile, settings in profiles.items():
        rows = [row for row in results if row["profile"] == profile]
        report = summarize(rows, dict.fromkeys(row["route"] for row in rows))
        for label, group in report["routes"].items():
            entries = [row for row in rows if row["route"] == label and row["outcome"] in ("200", "job_succeeded")]
            first = [row["first_audio_ms"] for row in entries if row["first_audio_ms"] is not None]
            if first:
                group["p50_first_audio_ms"] = round(median(first), 1)
                group["p95_first_audio_ms"] = p95(first)
            flow = [row["stages"]["tts_first_flow"]["duration_ms"] for row in entries
                    if "tts_first_flow" in row["stages"]]
            if flow:
                group["p50_first_flow_ms"] = round(median(flow), 1)
        summary[profile] = {**settings, **report}
    return {"comparison": name, "tts_text_chars": len(args.tts_text), "profiles": summary, "results": results}


def compare_wav_segmentation(args, port, stages):
    from app.api import tts_routes

    original = tts_routes.TTS_WAV_SEGMENTED
    settings = {"original": {"segmented": False}, "segmented": {"segmented": True}}
    outcomes = []
    full_frames = read_wav(args.wav)
    short_frames = read_wav(args.short_wav) if args.short_wav else full_frames
    wav_request = ("wav", WAV, json.dumps({"text": args.tts_text}).encode(), "application/json")
    short_request = ("short_asr", ASR, pack_wav(short_frames[:16000 * 2 * 7]), MULTIPART)
    job_request = ("asr_job", JOBS, pack_wav(full_frames), MULTIPART)
    try:
        with ThreadPoolExecutor(max_workers=3) as pool:
            for index in range(args.rounds):
                names = tuple(settings) if index % 2 == 0 else tuple(reversed(settings))
                for name in names:
                    tts_routes.TTS_WAV_SEGMENTED = settings[name]["segmented"]
                    seen = stages.wav_ids()
                    wav = pool.submit(exercise_request, port, stages, wav_request)
                    identifier = stages.wait_for_wav(seen)
                    short = pool.submit(exercise_request, port, stages, short_request)
                    background = pool.submit(exercise_request, port, stages, job_request)
                    wav_result = wav.result()
                    if wav_result["request_id"] != identifier:
                        raise RuntimeError("The WAV comparison did not receive the expected complete response")
                    wav_result["segments"] = stages.count_wav_segments(identifier)
                    if wav_result["outcome"] == "200" and settings[name]["segmented"] and wav_result["segments"] < 2:
                        raise RuntimeError("The selected text did not split; supply a longer text with punctuation")
                    for row in (wav_result, short.result(), background.result()):
                        row.update(profile=name, round=index + 1)
                        outcomes.append(row)
    finally:
        tts_routes.TTS_WAV_SEGMENTED = original
    return comparison_report("wav_segmentation", args, settings, outcomes)


def compare_flow_steps(args):
    variable = "TTS_STREAM_FLOW_STEPS"
    original = os.environ.get(variable)
    settings = {f"flow_{steps}": {"flow_steps": steps} for steps in args.compare_stream_flow_steps}
    prompts = args.tts_prompts or [args.tts_text]
    inputs = [("tts_stream", STREAM, json.dumps({"text": text}).encode(), "application/json") for text in prompts]
    listening = args.listening_dir
    if listening is not None:
        listening.mkdir(parents=True, exist_ok=True)
        if any(listening.iterdir()):
            raise ValueError("Use an empty listening directory for each comparison")
    outcomes = []
    try:
        for variant, (name, profile) in enumerate(settings.items()):
            profile_rows = []
            os.environ[variable] = str(profile["flow_steps"])
            with benchmark_server() as (port, stages):
                require_gpu(port)
                check_stream(request(port, STREAM, inputs[0][2], inputs[0][3], audio=True))
                for index in range(args.rounds):
                    for sample, item in enumerate(inputs, 1):
                        filename = None
                        if listening is not None:
                            label = "AB"[(sample + variant + index) % 2]
                            filename = listening / f"{sample:02d}-{index + 1:02d}-{label}.wav"
                        row = exercise_request(port, stages, item, listening_file=filename)
                        row.update(profile=name, round=index + 1, sample=sample)
                        profile_rows.append(row)
                if listening is not None:
                    for row in profile_rows:
                        if "file" not in row:
                            continue
                        wav = (listening / row["file"]).read_bytes()
                        try:
                            recognition = request(port, ASR, upload(wav), MULTIPART)
                        except IncompleteResponse as exc:
                            row.update(asr_status=exc.response[0], transcript="", asr_outcome="incomplete_response")
                        else:
                            row["asr_status"] = recognition[0]
                            row["transcript"] = checked_json(recognition).get("text", "") if recognition[0] == 200 else ""
            outcomes.extend(profile_rows)
    finally:
        if original is None:
            os.environ.pop(variable, None)
        else:
            os.environ[variable] = original
    report = comparison_report("stream_flow_steps", args, settings, outcomes)
    report["prompt_lengths"] = list(map(len, prompts))
    if listening is not None:
        manifest = [{"sample": sample, "text": text, "pairs": []} for sample, text in enumerate(prompts, 1)]
        key = []
        files = {row["file"] for row in outcomes if "file" in row}
        for item in manifest:
            for index in range(1, args.rounds + 1):
                pair = [f"{item['sample']:02d}-{index:02d}-{label}.wav" for label in "AB"]
                if files.issuperset(pair):
                    item["pairs"].append(pair)
        for row in outcomes:
            if "file" in row:
                key.append({"file": row["file"], "steps": settings[row["profile"]]["flow_steps"],
                            "asr_status": row["asr_status"], "transcript": row["transcript"]})
        (listening / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        (listening / "answer-key.json").write_text(json.dumps(key, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def run(args, port, stages):
    require_gpu(port)
    if args.compare_wav_segmentation:
        return compare_wav_segmentation(args, port, stages)
    frames = read_wav(args.wav)
    short_frames = read_wav(args.short_wav) if args.short_wav else frames
    short = pack_wav(short_frames[:16000 * 2 * 7])
    medium = pack_wav(frames)
    long = pack_wav((frames * 4)[:16000 * 2 * 295])
    tts_body = json.dumps({"text": args.tts_text}).encode()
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
        try:
            report["extended"] = extended_checks(port, long)
        except IncompleteResponse as exc:
            status, headers, _, elapsed, _ = exc.response
            report["extended"] = {"status": status, "outcome": "incomplete_response",
                                  "request_id": headers.get("x-request-id"), "ms": round(elapsed, 1)}
    return report


@contextmanager
def benchmark_server():
    server = uvicorn.Server(uvicorn.Config("app.main:app", access_log=False))
    stages = StageRecords()
    logger = logging.getLogger("uvicorn.error.service")
    with socket.create_server(("127.0.0.1", 0)) as listener:
        port = listener.getsockname()[1]
        thread = Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        logger.addHandler(stages)
        thread.start()
        try:
            deadline = monotonic() + 320
            while thread.is_alive() and not server.started and monotonic() < deadline:
                sleep(0.2)
            if not server.started:
                raise RuntimeError("The API did not become ready")
            yield port, stages
        finally:
            server.should_exit = True
            thread.join(35)
            logger.removeHandler(stages)
            if thread.is_alive():
                raise RuntimeError("The benchmark server did not shut down")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path, nargs="?", help="16 kHz mono PCM16 WAV with speech")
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
    parser.add_argument("--compare-wav-segmentation", action="store_true",
                        help="Compare WAV synthesis with concurrent ASR, before and after segment checkpoints")
    parser.add_argument("--compare-stream-flow-steps", type=int, nargs=2, metavar=("FIRST", "SECOND"),
                        choices=range(6, 11), help="Compare two acoustic step counts on separately warmed servers")
    text_options = parser.add_mutually_exclusive_group()
    text_options.add_argument("--tts-text", help="Speech to synthesize in the selected workload")
    text_options.add_argument("--tts-text-file", type=Path, help="UTF-8 input with one flow-comparison prompt per line")
    parser.add_argument("--listening-dir", type=Path, help="Save blinded A/B WAV files and ASR transcripts for a flow comparison")
    parser.add_argument("--report", type=Path, help="Save results as JSON")
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    if sum((args.medium_mode == "compare", args.compare_short_asr, bool(args.compare_wait_seconds),
            args.compare_wav_segmentation, bool(args.compare_stream_flow_steps))) > 1:
        parser.error("Compare one variable at a time")
    if args.wav is None and not args.compare_stream_flow_steps:
        parser.error("Supply a WAV input for the selected workload")
    if args.compare_stream_flow_steps and len(set(args.compare_stream_flow_steps)) != 2:
        parser.error("--compare-stream-flow-steps requires two distinct step counts")
    if (args.tts_text_file or args.listening_dir) and not args.compare_stream_flow_steps:
        parser.error("--tts-text-file and --listening-dir require --compare-stream-flow-steps")
    if args.compare_wait_seconds and (len(set(args.compare_wait_seconds)) != 2 or any(
        not math.isfinite(seconds) or seconds <= 0 for seconds in args.compare_wait_seconds
    )):
        parser.error("--compare-wait-seconds requires two distinct, finite positive budgets")
    args.tts_prompts = []
    if args.tts_text_file is not None:
        try:
            args.tts_prompts = [line.strip() for line in args.tts_text_file.read_text(encoding="utf-8-sig").splitlines()
                                if line.strip()]
        except (OSError, UnicodeError) as exc:
            parser.error(str(exc))
        if not args.tts_prompts or any(len(text) > 1000 for text in args.tts_prompts):
            parser.error("--tts-text-file requires at least one non-empty line of at most 1000 characters")
        args.tts_text = args.tts_prompts[0]
    if args.tts_text is None:
        if args.compare_wav_segmentation:
            args.tts_text = LONG_WAV_TEXT
        else:
            args.tts_text = STREAM_TEXT if args.compare_stream_flow_steps else TTS_TEXT
    args.tts_text = args.tts_text.strip()
    if not 1 <= len(args.tts_text) <= 1000:
        parser.error("--tts-text requires 1 to 1000 characters")
    if args.compare_wav_segmentation and len(args.tts_text) < 48:
        parser.error("--compare-wav-segmentation requires text with at least 48 characters and punctuation")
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

    if args.compare_stream_flow_steps:
        report = compare_flow_steps(args)
    else:
        with benchmark_server() as (port, stages):
            report = run(args, port, stages)
    encoded = json.dumps(report, indent=2)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(encoded + "\n", encoding="utf-8")
    print(encoded, flush=True)
    failed = {"incomplete_response", "job_failed", "job_poll_timeout"}
    if (report.get("extended", {}).get("outcome") in failed or any(
        entry["status"] not in (200, 202, 503) or entry["outcome"] in failed or entry.get("asr_outcome") in failed
        or (args.compare_stream_flow_steps and entry["outcome"] != "200")
        or (args.compare_wav_segmentation and entry["route"] == "wav" and entry["outcome"] != "200")
        for entry in report["results"]
    )):
        raise RuntimeError("The benchmark recorded an unsuccessful request; see the JSON report")


if __name__ == "__main__":
    main()
