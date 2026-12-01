import logging
from unittest import TestCase
from unittest.mock import patch

from app.telemetry import cosyvoice_text_filter
from app.tts import service as tts


class TTSRuntimeTests(TestCase):
    def test_preload_finishes_warmup_before_marking_ready(self):
        with (
            patch.multiple(tts, COSYVOICE_AVAILABLE=True, _tts_service=None, _status="cold", _retry_at=0),
            patch.object(tts, "TTSService") as build,
        ):
            model = build.return_value
            model.warm_up.side_effect = lambda: self.assertEqual(tts.tts_status(), "loading")
            self.assertIs(tts.get_tts_service(warm_up=True), model)
            model.warm_up.assert_called_once()
            self.assertEqual(tts.tts_status(), "ready")
            self.assertIs(tts.get_tts_service(), model)
            build.assert_called_once()

    def test_failed_initialization_has_a_retry_cooldown(self):
        with (
            patch.multiple(tts, COSYVOICE_AVAILABLE=True, _tts_service=None, _status="cold", _retry_at=0),
            patch.object(tts, "TTSService", side_effect=RuntimeError("load failed")) as build,
            patch.object(tts, "monotonic", return_value=10),
        ):
            with self.assertRaises(tts.TTSUnavailable):
                tts.get_tts_service()
            self.assertEqual(tts.tts_status(), "failed")
            with self.assertRaises(tts.TTSUnavailable):
                tts.get_tts_service()
            build.assert_called_once()

    def test_cosyvoice_logs_keep_metrics_and_drop_input_text(self):
        def record(message):
            return logging.LogRecord("root", logging.INFO, "cosyvoice.py", 98, message, (), None)

        self.assertFalse(cosyvoice_text_filter.filter(record("synthesis text private message")))
        self.assertTrue(cosyvoice_text_filter.filter(record("yield speech len 3.0, rtf 1.1")))
