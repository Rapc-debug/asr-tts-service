from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import torch
from fastapi.testclient import TestClient

from app import request_limits
from app.api import asr_routes, tts_routes
from app.asr import service as asr
from app.main import app
from app.tts import service as tts
from app.worker import WorkerHealth, WorkerTimeout, WorkerUnavailable


class ASRTests(TestCase):
    def test_mode_and_timestamp_arguments(self):
        with TemporaryDirectory() as directory:
            with (
                patch.multiple(
                    asr,
                    ASR_MODEL_PATH=directory,
                    VAD_MODEL_PATH=directory,
                    PUNC_MODEL_PATH=directory,
                    SPK_MODEL_PATH=directory,
                ),
                patch.object(asr, "AutoModel") as builder,
            ):
                model = builder.return_value
                model.generate.return_value = [{"text": "全文"}]
                transcription = asr.ASRService(device="cpu", diarization=False)
                self.assertIsNone(builder.call_args.kwargs["spk_model"])
                self.assertEqual(transcription.recognize("test.wav"), {"text": "全文", "sentences": []})
                self.assertTrue(model.generate.call_args.kwargs["sentence_timestamp"])
                self.assertTrue(model.generate.call_args.kwargs["output_timestamp"])

                model.generate.return_value = [
                    {"sentence_info": [{"text": "你好", "start": 0, "end": 100, "spk": 0}]},
                ]
                diarization = asr.ASRService(device="cpu", diarization=True)
                self.assertEqual(builder.call_args.kwargs["spk_model"], directory)
                result = diarization.recognize("test.wav", speaker_count=2)
                self.assertEqual(result["sentences"][0]["spk"], 0)
                self.assertEqual(result["diarization"], {
                    "requested_speakers": 2, "observed_speakers": 1, "status": "count_mismatch",
                })
                self.assertEqual(model.generate.call_args.kwargs["preset_spk_num"], 2)
                diarization.recognize("test.wav")
                self.assertIsNone(model.generate.call_args.kwargs["preset_spk_num"])

    def test_upload_path_and_limits(self):
        model = Mock()
        model.health.return_value = WorkerHealth(state="ready")
        model.call.return_value = {"text": "转写", "sentences": []}
        with (
            patch("app.main.worker", model),
            patch.object(asr_routes, "worker", model),
            patch.object(asr_routes.subprocess, "run", return_value=SimpleNamespace(stdout=b"\x01\x00")),
            TestClient(app) as client,
        ):
            with self.assertLogs("uvicorn.error.service") as captured:
                response = client.post("/api/v1/asr/recognize", files={"file": ("test.wav", b"test")})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["text"], "转写")
            self.assertNotIn("diarization", response.json())
            identifier = response.headers["x-request-id"]
            for stage in ("queue", "asr_decode", "asr_inference", "http"):
                self.assertTrue(any(f"request_id={identifier} stage={stage} " in line for line in captured.output))

            files = {"file": ("test.wav", b"test")}
            self.assertEqual(client.post("/api/v1/asr/recognize?speaker_count=0", files=files).status_code, 422)
            self.assertEqual(client.post("/api/v1/asr/recognize?speaker_count=2", files=files).status_code, 400)
            model.health.return_value = WorkerHealth(state="ready", diarization=True)
            self.assertEqual(client.post("/api/v1/asr/recognize?speaker_count=2", files=files).status_code, 200)
            self.assertEqual(model.call.call_args.kwargs["speaker_count"], 2)

            outside = Path(__file__).resolve()
            response = client.post("/api/v1/asr/recognize/path", params={"audio_path": str(outside)})
            self.assertEqual(response.status_code, 403)

            with patch.object(request_limits, "MAX_UPLOAD_BODY_BYTES", 200):
                response = client.post("/api/v1/asr/recognize", files={"file": ("test.wav", bytes(500))})
                self.assertEqual(response.status_code, 413)

            model.call.side_effect = WorkerTimeout
            self.assertEqual(client.post("/api/v1/asr/recognize", files=files).status_code, 504)
            model.health.return_value = WorkerHealth(state="recovering", recovery_attempt=2)
            self.assertEqual(client.get("/health").status_code, 503)
            self.assertEqual(client.get("/health").json()["recovery_attempt"], 2)
            self.assertEqual(client.get("/live").status_code, 200)
            self.assertEqual(client.get("/api/v1/asr/health").status_code, 503)
            self.assertEqual(client.post("/api/v1/asr/recognize", files=files).status_code, 503)
            model.health.return_value = WorkerHealth(state="failed", recovery_attempt=3)
            live = client.get("/live")
            self.assertEqual(live.status_code, 503)
            self.assertEqual(live.json()["status"], "restart_required")


class TTSTests(TestCase):
    def test_readiness_reports_state_without_loading_model(self):
        model = Mock()
        model.health.return_value = WorkerHealth(state="ready", tts="cold")
        model.tts_retry_after.return_value = 0
        with (
            patch("app.main.worker", model),
            patch.object(tts_routes, "COSYVOICE_AVAILABLE", True),
            patch.object(tts_routes, "worker", model),
            patch.object(tts_routes, "inference_slot") as slot,
            TestClient(app) as client,
        ):
            response = client.get("/api/v1/tts/ready")
            self.assertEqual(response.status_code, 503)
            self.assertEqual(response.json(), {"status": "cold"})
            model.health.return_value = WorkerHealth(state="ready", tts="ready")
            self.assertEqual(client.get("/api/v1/tts/ready").status_code, 200)
        model.call.assert_not_called()
        slot.assert_not_called()

    def test_cooldown_rejects_tts_without_entering_queue(self):
        model = Mock()
        model.health.return_value = WorkerHealth(state="ready")
        model.tts_retry_after.return_value = 40
        with (
            patch("app.main.worker", model),
            patch.object(tts_routes, "COSYVOICE_AVAILABLE", True),
            patch.object(tts_routes, "worker", model),
            patch.object(tts_routes, "inference_slot") as slot,
            TestClient(app) as client,
        ):
            self.assertEqual(client.get("/health").status_code, 200)
            ready = client.get("/api/v1/tts/ready")
            self.assertEqual(ready.json(), {"status": "cooldown"})
            for response in (
                ready,
                client.post("/api/v1/tts/synthesize", json={"text": "测试"}),
                client.post("/api/v1/tts/synthesize/audio", json={"text": "测试"}),
            ):
                self.assertEqual(response.status_code, 503)
                self.assertEqual(response.headers["retry-after"], "40")
        slot.assert_not_called()
        model.call.assert_not_called()

    def test_preload_failure_keeps_asr_available(self):
        model = Mock()
        model.health.return_value = WorkerHealth(state="ready", tts="failed")
        model.call.side_effect = WorkerUnavailable
        with (
            patch("app.main.worker", model),
            patch("app.main.TTS_PRELOAD", True),
            patch("app.main.COSYVOICE_AVAILABLE", True),
            TestClient(app) as client,
        ):
            self.assertEqual(client.get("/health").status_code, 200)
        model.start.assert_called_once()
        model.call.assert_called_once_with("warmup")
        model.close.assert_called_once()

    def test_speaker_list_does_not_open_model_or_inference_slot(self):
        reference = tts.SpeakerReference("测试音色", "中文", Path("test.wav"), "你好")
        with (
            patch("app.main.worker"),
            patch.multiple(tts_routes, COSYVOICE_AVAILABLE=True),
            patch.object(tts_routes, "speaker_references", return_value={"demo": reference}),
            patch.object(tts_routes, "worker") as model,
            patch.object(tts_routes, "inference_slot") as slot,
            TestClient(app) as client,
        ):
            response = client.get("/api/v1/tts/speakers")
            self.assertEqual(response.status_code, 200)
            self.assertEqual(
                response.json(),
                {"speakers": [{"id": "demo", "name": "测试音色", "language": "中文"}]},
            )
        model.call.assert_not_called()
        slot.assert_not_called()

    def test_tts_json_body_is_capped_before_parsing(self):
        with (
            patch("app.main.worker"),
            patch.object(request_limits, "MAX_TTS_BODY_BYTES", 64),
            patch.object(tts_routes, "worker") as model,
            TestClient(app) as client,
        ):
            headers = {"content-type": "application/json"}
            for route in ("/api/v1/tts/synthesize", "/api/v1/tts/synthesize/audio"):
                known_length = client.post(route, headers=headers, content=b"x" * 80)
                chunked = client.post(route, headers=headers, content=iter((b"x" * 40, b"x" * 40)))
                self.assertEqual(known_length.status_code, 413)
                self.assertEqual(chunked.status_code, 413)
                self.assertIn("x-request-id", chunked.headers)
        model.call.assert_not_called()

    def test_metadata_omits_wav_encoding(self):
        service = object.__new__(tts.TTSService)
        service.model = Mock(sample_rate=24000)
        service.model.inference_zero_shot.return_value = [{"tts_speech": torch.zeros(1, 2)}]
        with patch("torchaudio.save") as save:
            self.assertNotIn("audio", service.synthesize("test", include_audio=False))
            save.assert_not_called()
            self.assertIn("audio", service.synthesize("test"))
            save.assert_called_once()
