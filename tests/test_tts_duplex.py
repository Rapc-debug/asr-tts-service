from threading import Event
from unittest import TestCase
from unittest.mock import patch

import anyio
from fastapi import FastAPI, HTTPException, WebSocket
from fastapi.testclient import TestClient

from app.api import tts_duplex, tts_routes


class DuplexTests(TestCase):
    def test_stalled_handshake_and_ready_write_exit_before_opening_stream(self):
        async def exercise(stalled):
            sent = []
            async def receive():
                return {"type": "websocket.connect"}
            async def send(frame):
                sent.append(frame["type"])
                if frame["type"] in (stalled, "websocket.close"):
                    await anyio.sleep_forever()
            ws = WebSocket({"type": "websocket"}, receive, send)
            with anyio.fail_after(1):
                await tts_duplex.synthesize_duplex(ws)
            self.assertIn(stalled, sent)
            self.assertIn("websocket.close", sent)
        with (patch.object(tts_routes, "STREAM_WRITE_SECONDS", 0.02), patch.object(tts_routes, "_stream_pcm") as stream):
            for stalled in ("websocket.accept", "websocket.send"):
                anyio.run(exercise, stalled)
            stream.assert_not_called()

    def setUp(self):
        app = FastAPI()
        app.include_router(tts_duplex.router)
        self.client = TestClient(app)
        self.url = "/api/v1/tts/synthesize/duplex"

    def test_audio_arrives_before_more_text_and_eof(self):
        fragments = []

        def stream(first, speaker, *, disconnected, text_updates):
            fragments.append(first)
            yield 24000, b"ab"
            fragments.append(text_updates.get(timeout=2))
            self.assertIsNone(text_updates.get(timeout=2))
            yield 24000, b"cd"

        with (patch.object(tts_routes, "_validate_request", return_value=("Hello", "demo")),
              patch.object(tts_routes, "_stream_pcm", stream), self.client.websocket_connect(self.url) as ws):
            self.assertEqual(ws.receive_json()["type"], "ready")
            ws.send_json({"type": "text", "text": "Hello"})
            self.assertEqual(ws.receive_json()["sample_rate"], 24000)
            self.assertEqual(ws.receive_bytes(), b"ab")
            ws.send_json({"type": "text", "text": " world!"})
            ws.send_json({"type": "end"})
            self.assertEqual(ws.receive_bytes(), b"cd")
            self.assertEqual(ws.receive_json(), {"type": "done"})
        self.assertEqual(fragments, ["Hello", " world!"])

    def test_rejects_invalid_input_and_limits_total_chars(self):
        for frame, status in (({"type": "end"}, 400), ({"type": "text", "text": 1}, 400),
                              ({"type": "text", "text": "a" * 1001}, 413)):
            with self.subTest(frame=str(frame)[:32]), self.client.websocket_connect(self.url) as ws:
                ws.receive_json()
                ws.send_json(frame)
                self.assertEqual(ws.receive_json()["status"], status)

    def test_small_prefix_waits_without_acquiring_gpu_and_end_flushes_it(self):
        entered = Event()
        def stream(first, speaker, *, disconnected, text_updates):
            entered.set()
            self.assertEqual(first, " 你")
            self.assertEqual(text_updates.get_nowait(), "好")
            self.assertIsNone(text_updates.get_nowait())
            yield 24000, b"ab"
        with (patch.object(tts_routes, "_validate_request", return_value=("你好", "demo")),
              patch.object(tts_routes, "_stream_pcm", stream), self.client.websocket_connect(self.url) as ws):
            ws.receive_json()
            ws.send_json({"type": "text", "text": " 你"})
            ws.send_json({"type": "text", "text": "好"})
            self.assertFalse(entered.wait(0.1))
            ws.send_json({"type": "end"})
            self.assertEqual(ws.receive_json()["type"], "audio")
            self.assertEqual(ws.receive_bytes(), b"ab")
            self.assertEqual(ws.receive_json()["type"], "done")

    def test_disconnect_during_prefix_does_not_dispatch_model(self):
        with (patch.object(tts_routes, "_stream_pcm") as stream, self.client.websocket_connect(self.url) as ws):
            ws.receive_json()
            ws.send_json({"type": "text", "text": "嗯"})
        stream.assert_not_called()

    def test_admission_counts_only_text_that_can_already_reach_the_model(self):
        for prefix, suffix in (("验证码00", "1234。"), ("您好工单号A", "X-007。"), ("<|brea", "th|>您好")):
            entered = Event()
            def stream(first, speaker, *, disconnected, text_updates):
                entered.set()
                self.assertEqual(first, prefix)
                self.assertEqual(text_updates.get(timeout=2), suffix)
                yield 24000, b"ab"
            with (self.subTest(prefix=prefix), patch.object(tts_routes, "_validate_request", return_value=(prefix, "demo")),
                  patch.object(tts_routes, "_stream_pcm", stream), self.client.websocket_connect(self.url) as ws):
                ws.receive_json()
                ws.send_json({"type": "text", "text": prefix})
                self.assertFalse(entered.wait(0.1))
                ws.send_json({"type": "text", "text": suffix})
                self.assertEqual(ws.receive_json()["type"], "audio")
                self.assertEqual(ws.receive_bytes(), b"ab")

    def test_end_flushes_an_identifier_and_surfaces_cooldown_retry_time(self):
        with (patch.object(tts_routes, "_validate_request", side_effect=tts_routes._cooldown_response(47)),
              self.client.websocket_connect(self.url) as ws):
            ws.receive_json()
            ws.send_json({"type": "text", "text": "编号007"})
            ws.send_json({"type": "end"})
            error = ws.receive_json()
            self.assertEqual((error["type"], error["status"], error["retry_after_seconds"]), ("error", 503, 47))
            self.assertEqual(ws.receive()["code"], 1013)

    def test_trace_pairs_each_pcm_with_its_worker_and_send_timestamps(self):
        from time import perf_counter_ns

        def stream(first, speaker, *, disconnected, text_updates, trace_chunks):
            self.assertTrue(trace_chunks)
            for data in (b"ab", b"cd"):
                yield 24000, data, perf_counter_ns()
        with (patch.object(tts_routes, "_validate_request", return_value=("hello", "demo")),
              patch.object(tts_routes, "_stream_pcm", stream), self.client.websocket_connect(self.url + "?trace_chunks=true") as ws):
            ws.receive_json()
            ws.send_json({"type": "text", "text": "hello"})
            ws.send_json({"type": "end"})
            ws.receive_json()
            for index, data in enumerate((b"ab", b"cd")):
                self.assertEqual(ws.receive_bytes(), data)
                timing = ws.receive_json()
                self.assertEqual((timing["type"], timing["index"]), ("chunk_timing", index))
                self.assertGreaterEqual(timing["sent_ms"], timing["generated_ms"])
            self.assertEqual(ws.receive_json()["type"], "done")

    def test_cross_lingual_is_enabled_only_on_the_request_that_selects_it(self):
        modes = []
        def stream(**kwargs):
            modes.append(kwargs.get("cross_lingual", False))
            yield 24000, b"ab"
        with (patch.object(tts_routes, "_validate_request", return_value=("您好", "demo")),
              patch.object(tts_routes.worker, "stream", side_effect=stream)):
            for query in ("?prompt_mode=cross_lingual", ""):
                with self.client.websocket_connect(self.url + query) as ws:
                    ws.receive_json()
                    ws.send_json({"type": "text", "text": "您好"})
                    ws.send_json({"type": "end"})
                    self.assertEqual(ws.receive_json()["type"], "audio")
                    self.assertEqual(ws.receive_bytes(), b"ab")
                    self.assertEqual(ws.receive_json()["type"], "done")
        self.assertEqual(modes, [True, False])

    def test_disconnect_cancels_synthesis_waiting_for_input(self):
        stopped = Event()

        def stream(first, speaker, *, disconnected, text_updates):
            yield 24000, b"ab"
            if disconnected.wait(2):
                stopped.set()

        with (patch.object(tts_routes, "_validate_request", return_value=("hello", "demo")),
              patch.object(tts_routes, "_stream_pcm", stream), self.client.websocket_connect(self.url) as ws):
            ws.receive_json()
            ws.send_json({"type": "text", "text": "hello"})
            ws.receive_json()
            ws.receive_bytes()
        self.assertTrue(stopped.wait(2))

    def test_total_limit_and_idle_timeout_stop_active_session(self):
        def stream(first, speaker, *, disconnected, text_updates):
            yield 24000, b"ab"
            self.assertTrue(disconnected.wait(2))

        for overflow, status in ((True, 413), (False, 408)):
            with (self.subTest(status=status), patch.object(tts_duplex, "INPUT_IDLE_SECONDS", 1),
                  patch.object(tts_routes, "_validate_request", return_value=("hello", "demo")),
                  patch.object(tts_routes, "_stream_pcm", stream), self.client.websocket_connect(self.url) as ws):
                ws.receive_json()
                ws.send_json({"type": "text", "text": "hello"})
                ws.receive_json()
                ws.receive_bytes()
                if overflow:
                    ws.send_json({"type": "text", "text": "a" * 996})
                self.assertEqual(ws.receive_json()["status"], status)

    def test_error_after_audio_does_not_send_done(self):
        def stream(*args, **kwargs):
            yield 24000, b"ab"
            raise HTTPException(504, "语音合成超时")

        with (patch.object(tts_routes, "_validate_request", return_value=("hello", "demo")),
              patch.object(tts_routes, "_stream_pcm", stream), self.client.websocket_connect(self.url) as ws):
            ws.receive_json()
            ws.send_json({"type": "text", "text": "hello"})
            ws.receive_json()
            ws.receive_bytes()
            self.assertEqual(ws.receive_json()["status"], 504)
            self.assertEqual(ws.receive()["type"], "websocket.close")

    def test_model_finishing_before_end_rejects_partial_turn(self):
        def partial_stream(*args, **kwargs):
            yield 24000, b"ab"
        with (patch.object(tts_routes, "_validate_request", return_value=("hello", "demo")),
              patch.object(tts_routes, "_stream_pcm", partial_stream),
              self.client.websocket_connect(self.url) as ws):
            ws.receive_json()
            ws.send_json({"type": "text", "text": "hello"})
            ws.receive_json()
            self.assertEqual(ws.receive_bytes(), b"ab")
            self.assertEqual(ws.receive_json()["status"], 500)
            self.assertEqual(ws.receive()["code"], 1011)
