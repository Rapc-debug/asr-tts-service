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

    async def test_cancel_flushes_device_and_closes_text_sender_during_drain(self):
        self.connection(self.frames()+['{"type":"done"}'])
        draining, sender_closed = asyncio.Event(), asyncio.Event()
        async def waiting_text():
            try:
                yield "hello"
                await asyncio.Future()
            finally:
                sender_closed.set()
        async def drain():
            draining.set()
            await asyncio.Future()
        stop = Mock()
        turn = asyncio.create_task(speak(waiting_text(), AsyncMock(), drain_playback=drain, stop_playback=stop))
        await asyncio.wait_for(draining.wait(), 1)
        turn.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await asyncio.wait_for(turn, 1)
        self.assertTrue(sender_closed.is_set())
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
