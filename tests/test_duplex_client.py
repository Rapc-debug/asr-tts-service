import asyncio
import json
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, Mock, patch

from app.duplex_client import speak


async def deltas():
    yield "您好"
    yield ""
    yield "！"


class DuplexClientTests(IsolatedAsyncioTestCase):
    def connection(self, frames):
        stream = AsyncMock()
        async def recv():
            if frames:
                return frames.pop(0)
            await asyncio.Future()
        stream.recv.side_effect = recv
        context = AsyncMock()
        context.__aenter__.return_value = stream
        connector = patch("app.duplex_client.websockets.connect", return_value=context)
        connector.start()
        self.addCleanup(connector.stop)
        return stream

    def frames(self):
        return ['{"type":"ready"}', '{"type":"audio","sample_rate":24000,"format":"s16le","channels":1}', b"ab"]

    async def test_audio_idle_after_end_interrupts_pending_receive(self):
        played = asyncio.Event()
        async def upstream():
            yield "您好"
            await played.wait()
            await asyncio.sleep(0.08)
        async def play(data, rate):
            played.set()
        stream = self.connection(self.frames())
        stop = Mock()
        with self.assertRaises(asyncio.TimeoutError):
            await speak(upstream(), play, audio_idle_timeout=0.03, stop_playback=stop)
        self.assertEqual(json.loads(stream.send.await_args.args[0]), {"type": "end"})
        stop.assert_called_once()
        stream.close.assert_awaited()

    async def test_idle_clock_ignores_timing_frames_before_first_pcm(self):
        stream = self.connection([])
        ready = True
        async def recv():
            nonlocal ready
            if ready:
                ready = False
                return '{"type":"ready"}'
            await asyncio.sleep(0.01)
            return '{"type":"chunk_timing"}'
        stream.recv.side_effect = recv
        turn = asyncio.create_task(speak(deltas(), AsyncMock(), audio_idle_timeout=0.04))
        try:
            done, _ = await asyncio.wait([turn], timeout=1)
            self.assertIn(turn, done)
            with self.assertRaises(asyncio.TimeoutError):
                turn.result()
        finally:
            turn.cancel()
            await asyncio.gather(turn, return_exceptions=True)

    async def test_each_pcm_renews_timeout_and_playback_is_outside_budget(self):
        frames = self.frames() + [b"cd"] * 5 + ['{"type":"done"}']
        stream = self.connection([])
        async def recv():
            await asyncio.sleep(0.025)
            return frames.pop(0)
        stream.recv.side_effect = recv
        async def play(data, rate):
            await asyncio.sleep(0.11)
        await speak(deltas(), play, audio_idle_timeout=0.1)
        self.assertFalse(frames)

    async def test_missing_ready_times_out_and_closes_upstream_without_sending(self):
        stream = self.connection([])
        closed = asyncio.Event()
        async def upstream():
            try:
                yield "first"
                yield "second"
            finally:
                closed.set()
        source = upstream()
        await anext(source)
        with self.assertRaises(asyncio.TimeoutError):
            await speak(source, AsyncMock(), ready_timeout=0.02)
        self.assertTrue(closed.is_set())
        stream.send.assert_not_awaited()

    async def test_buffer_delays_only_start_and_preserves_frames(self):
        stream = self.connection(self.frames() + [b"cd", '{"type":"done"}'])
        received = []
        drain = AsyncMock()
        stop = Mock()
        async def play(data, rate):
            received.append((data, rate))
        with patch("app.duplex_client.asyncio.sleep", new_callable=AsyncMock) as wait:
            await speak(deltas(), play, start_buffer_ms=150, drain_playback=drain, stop_playback=stop)
        wait.assert_awaited_once_with(0.15)
        self.assertEqual(received, [(b"ab", 24000), (b"cd", 24000)])
        self.assertEqual([json.loads(call.args[0]) for call in stream.send.await_args_list],
                         [{"type":"text", "text":"您好"}, {"type":"text", "text":"！"}, {"type":"end"}])
        drain.assert_awaited_once()
        stop.assert_not_called()

    async def test_done_before_end_closes_source_and_discards_partial_playback(self):
        self.connection(self.frames()+['{"type":"done"}'])
        sender_closed = asyncio.Event()
        async def waiting_text():
            try:
                yield "hello"
                await asyncio.Future()
            finally:
                sender_closed.set()
        stop, drain = Mock(), AsyncMock()
        with self.assertRaisesRegex(RuntimeError, "before all input"):
            await asyncio.wait_for(speak(waiting_text(), AsyncMock(), drain_playback=drain, stop_playback=stop), 1)
        self.assertTrue(sender_closed.is_set())
        drain.assert_not_awaited()
        stop.assert_called_once()

    async def test_malformed_audio_never_completes_playback(self):
        ready, header, pcm = self.frames()
        done = '{"type":"done"}'
        for frames in ([done], [pcm], [header, b"\0"], [header, pcm, header],
                       [header.replace("24000", "true"), pcm], [header.replace('"channels":1', '"channels":true'), pcm]):
            with self.subTest(frames=frames):
                self.connection([ready, *frames, done])
                drain, stop = AsyncMock(), Mock()
                with self.assertRaises((ValueError, RuntimeError)):
                    await asyncio.wait_for(speak(deltas(), AsyncMock(), drain_playback=drain, stop_playback=stop), 1)
                drain.assert_not_awaited()
                stop.assert_called_once()

    async def test_done_during_end_send_waits_for_local_completion(self):
        stream = self.connection(self.frames() + ['{"type":"done"}'])
        sending_end, release = asyncio.Event(), asyncio.Event()
        async def send(frame):
            if json.loads(frame)["type"] == "end":
                sending_end.set()
                await release.wait()
        stream.send.side_effect = send
        async def play(data, rate):
            await sending_end.wait()
        drain = AsyncMock()
        turn = asyncio.create_task(speak(deltas(), play, drain_playback=drain))
        await asyncio.wait_for(sending_end.wait(), 1)
        drain.assert_not_awaited()
        release.set()
        await asyncio.wait_for(turn, 1)
        drain.assert_awaited_once()

    async def test_cancel_flushes_device_during_drain(self):
        self.connection(self.frames()+['{"type":"done"}'])
        draining = asyncio.Event()
        async def drain():
            draining.set()
            await asyncio.Future()
        stop = Mock()
        turn = asyncio.create_task(speak(deltas(), AsyncMock(), drain_playback=drain, stop_playback=stop))
        await asyncio.wait_for(draining.wait(), 1)
        turn.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await asyncio.wait_for(turn, 1)
        stop.assert_called_once()

    async def test_sender_failure_aborts_a_waiting_receiver(self):
        self.connection(['{"type":"ready"}'])
        async def broken():
            yield "hello"
            raise ValueError("LLM failed")
        stop = Mock()
        with self.assertRaisesRegex(ValueError, "LLM failed"):
            await asyncio.wait_for(speak(broken(), AsyncMock(), stop_playback=stop), 1)
        stop.assert_called_once()

    async def test_cancel_during_start_buffer_discards_first_frame(self):
        self.connection(self.frames())
        buffering = asyncio.Event()
        async def delay(seconds):
            buffering.set()
            await asyncio.Future()
        play, stop = AsyncMock(), Mock()
        with patch("app.duplex_client.asyncio.sleep", delay):
            turn = asyncio.create_task(speak(deltas(), play, start_buffer_ms=220, stop_playback=stop))
            await asyncio.wait_for(buffering.wait(), 1)
            turn.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await asyncio.wait_for(turn, 1)
        play.assert_not_awaited()
        stop.assert_called_once()
