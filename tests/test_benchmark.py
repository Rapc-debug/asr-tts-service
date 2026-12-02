import tempfile
from http.client import IncompleteRead
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from unittest import TestCase
from unittest.mock import Mock, patch


spec = spec_from_file_location("benchmark_local", Path(__file__).resolve().parents[1] / "scripts/benchmark-local.py")
benchmark = module_from_spec(spec)
spec.loader.exec_module(benchmark)


class BenchmarkTests(TestCase):
    def test_duplex_playback_uses_accumulated_audio_before_counting_an_underrun(self):
        spec = spec_from_file_location("benchmark_duplex", Path(benchmark.__file__).with_name("benchmark-duplex.py"))
        duplex = module_from_spec(spec)
        spec.loader.exec_module(duplex)
        chunks = [{"arrival_ms": at, "audio_ms": duration} for at, duration in
                  ((500, 300), (600, 300), (1050, 100), (1300, 200), (1600, 100))]
        self.assertEqual(duplex.playback_metrics(chunks),
                         {"first_ms": 500, "audio_ms": 1000, "stalls": 2,
                          "stall_total_ms": 200, "stall_max_ms": 100})

    def test_truncated_stream_is_recorded_but_not_counted_or_exported_as_complete(self):
        response = Mock(status=200)
        response.getheaders.return_value = [("X-Request-ID", "sample-request")]
        response.read1.return_value = b"\x01\x00"
        response.read.side_effect = IncompleteRead(b"")
        client = Mock()
        client.getresponse.return_value = response

        label = "tts_stream"
        item = (label, benchmark.STREAM, b"{}", "application/json")
        with tempfile.TemporaryDirectory() as directory, patch.object(benchmark, "HTTPConnection", return_value=client):
            audio = Path(directory) / "sample.wav"
            row = benchmark.exercise_request(8000, benchmark.StageRecords(), item, listening_file=audio)
            self.assertFalse(audio.exists())

        self.assertEqual((row["status"], row["outcome"], row["request_id"]), (200, "incomplete_response", "sample-request"))
        self.assertIsNotNone(row["first_audio_ms"])
        summary = benchmark.summarize([row], [label])
        self.assertEqual(summary["completed"], 0)
        self.assertIsNone(summary["routes"][label]["p95_success_ms"])
        client.close.assert_called_once_with()
