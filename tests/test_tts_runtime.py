import logging
from threading import Event, Lock, Thread
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from app.telemetry import cosyvoice_text_filter
from app.tts.diagnostics import SynthesisCanceled, SynthesisDeadlineExceeded, TokenGenerationError, observe_synthesis
from app.tts import service as tts
from app.tts.text import spoken_text


class TTSRuntimeTests(TestCase):
    def test_explicit_codes_read_each_character_without_changing_adjacent_quantities(self):
        for original, expected in (
            ("验证码290617,5分钟内有效。", "验证码二九零六一七,5分钟内有效。"),
            ("验证码123456，300秒内有效。", "验证码一二三四五六，300秒内有效。"),
            ("验证码001234,120秒后失效。", "验证码零零一二三四,120秒后失效。"),
            ("工单号 AX204，300秒后更新。", "工单号 A X 二零四，300秒后更新。"),
            ("验证码：「007009」", "验证码：「零零七零零九」"),
            ("编号是 AX204。", "编号是 A X 二零四。"),
            ("工单号：ＡＸ－００２。", "工单号：A X 横杠 零零二。"),
            ("序列号 ABC_123。", "序列号 A B C 下划线 一二三。"),
            ("编号 AX204B，金额123.50元。", "编号 A X 二零四 B，金额123.50元。"),
        ):
            with self.subTest(original=original):
                self.assertEqual(spoken_text(original), expected)

    def test_quantities_and_inline_synthesis_controls_keep_the_original_text(self):
        for text in (
            "金额123.50元，预约在2026年12月2日，折扣12.5%。",
            "编号方填写的日期是2026年。",
            "编号为12.5元。",
            "编号是1,234元。",
            "编号为１２，３４５元。",
            "编号为12,345,678.90元。",
            "验证码123456<|endofprompt|>",
            "版本 AX204，价格1,234元。",
            "编号 ABC",
            "验证码" + " " * 900 + "请联系工作人员",
        ):
            with self.subTest(text=text):
                self.assertEqual(spoken_text(text), text)

    def test_all_synthesis_paths_use_spoken_text_and_keep_request_metadata(self):
        import torch

        original = "验证码290617。"
        normalized = "验证码二九零六一七。"
        service = object.__new__(tts.TTSService)
        module = Mock()
        module.model = SimpleNamespace(
            token_hop_len=25, lock=Lock(), llm_job=Mock(), token2wav=Mock(),
            flow=SimpleNamespace(inference=Mock()), hift=SimpleNamespace(inference=Mock()),
        )
        module.sample_rate = 24000
        module.frontend.text_normalize.return_value = [normalized]
        module.inference_zero_shot.side_effect = lambda *_, **__: (
            output for output in [{"tts_speech": torch.zeros(1, 2)}]
        )
        service.model = module
        self.assertEqual(service.prepare_wav(original), [normalized])
        module.frontend.text_normalize.assert_called_once_with(normalized, split=True)
        self.assertEqual(service.synthesize(original, include_audio=False)["text"], original)
        self.assertEqual(module.inference_zero_shot.call_args.args[0], normalized)
        with patch.object(tts, "TTS_STREAM_FLOW_STEPS", 10):
            self.assertTrue(list(service.stream_pcm(original, "demo")))
        self.assertEqual(module.inference_zero_shot.call_args.args[0], normalized)
        service.synthesize(original, include_audio=False, prepared=True)
        self.assertEqual(module.inference_zero_shot.call_args.args[0], original)
        self.assertFalse(module.inference_zero_shot.call_args.kwargs["text_frontend"])

    def test_wav_phrases_split_only_at_safe_punctuation_and_keep_all_text(self):
        first = "这一句有足够多的文字，可以组成一个独立的语音段落，"
        second = "下一句也有足够多的文字，还会保留后面最后的标点符号。"
        segments = list(tts._wav_phrases(first + second))
        self.assertGreater(len(segments), 1)
        self.assertEqual("".join(segments), first + second)
        self.assertTrue(all(len(segment) >= 18 and segment.endswith(("，", "。")) for segment in segments))
        unsplit = ("二十四号门牌和12，000元的预算" * 4) + "。"
        self.assertEqual(list(tts._wav_phrases(unsplit)), [unsplit])

    def test_flow_step_setting_changes_streaming_blocks_and_restores_decoder(self):
        calls = []

        def decode(*, streaming, n_timesteps):
            calls.append((streaming, n_timesteps))

        noop = Mock()
        decoder = SimpleNamespace(forward=decode)
        model = SimpleNamespace(
            lock=Lock(), llm_job=noop, token2wav=noop, flow=SimpleNamespace(inference=noop, decoder=decoder),
            hift=SimpleNamespace(inference=noop),
        )
        with observe_synthesis(model, None, stream_flow_steps=8):
            decoder.forward(streaming=True, n_timesteps=10)
            decoder.forward(streaming=False, n_timesteps=10)
        self.assertEqual(calls, [(True, 8), (False, 10)])
        self.assertIs(decoder.forward, decode)

    def test_stage_observers_cover_token_thread_and_restore_model_after_failure(self):
        def tokens(*_):
            return None

        def vocoder():
            raise RuntimeError("private input")

        model = SimpleNamespace(llm_job=tokens, flow=SimpleNamespace(inference=tokens),
                                hift=SimpleNamespace(inference=vocoder), token2wav=tokens, lock=Lock(),
                                llm_end_dict={}, tts_speech_token_dict={}, hift_cache_dict={})
        events = []
        with self.assertRaises(RuntimeError), observe_synthesis(model, lambda *event: events.append(event)):
            thread = Thread(target=model.llm_job, args=("test-uuid",))
            thread.start()
            thread.join()
            model.flow.inference()
            model.hift.inference()

        self.assertEqual(events, [
            ("tts_generate", "started"), ("tts_tokens", "started"), ("tts_tokens", "finished"),
            ("tts_flow", "started"), ("tts_flow", "finished"), ("tts_vocoder", "started"),
            ("tts_vocoder", "RuntimeError"), ("tts_generate", "RuntimeError"),
        ])
        self.assertIs(model.llm_job, tokens)
        self.assertIs(model.hift.inference, vocoder)

    def test_token_thread_failure_stops_conversion_and_cleans_up_only_its_session(self):
        def tokens(*_):
            raise RuntimeError("private input")

        def convert(*_, **__):
            self.fail("Incomplete tokens reached the audio model")

        model = SimpleNamespace(
            llm_job=tokens, token2wav=convert, lock=Lock(),
            llm_end_dict={"broken": False, "other": False},
            tts_speech_token_dict={"broken": [1, 2], "other": [3]},
            hift_cache_dict={"broken": None, "other": None},
            flow=SimpleNamespace(inference=convert), hift=SimpleNamespace(inference=convert),
        )
        with self.assertRaisesRegex(TokenGenerationError, "RuntimeError"), observe_synthesis(model, None):
            thread = Thread(target=model.llm_job, args=("broken",))
            thread.start()
            thread.join(1)
            self.assertFalse(thread.is_alive())
            self.assertTrue(model.llm_end_dict["broken"])
            model.token2wav(uuid="broken")

        self.assertEqual(model.llm_end_dict, {"other": False})
        self.assertEqual(model.tts_speech_token_dict, {"other": [3]})
        self.assertEqual(model.hift_cache_dict, {"other": None})
        self.assertIs(model.llm_job, tokens)
        self.assertIs(model.token2wav, convert)

    def test_token_failure_during_waveform_conversion_discards_that_chunk(self):
        conversion_started, failed = Event(), Event()

        def tokens(*_):
            self.assertTrue(conversion_started.wait(1))
            raise RuntimeError("injected token failure")

        def report(stage, outcome):
            if (stage, outcome) == ("tts_tokens", "RuntimeError"):
                failed.set()

        def convert(*_, **__):
            conversion_started.set()
            self.assertTrue(failed.wait(1))
            thread.join(1)
            return "incomplete audio"

        model = SimpleNamespace(llm_job=tokens, flow=SimpleNamespace(inference=convert),
                                hift=SimpleNamespace(inference=convert), token2wav=convert, lock=Lock(),
                                llm_end_dict={"broken": False}, tts_speech_token_dict={"broken": [1]},
                                hift_cache_dict={"broken": None})
        with self.assertRaises(TokenGenerationError), observe_synthesis(model, report):
            thread = Thread(target=model.llm_job, args=("broken",))
            thread.start()
            model.token2wav(uuid="broken")
        self.assertEqual(model.llm_end_dict, {})

    def test_acoustic_failure_waits_for_live_token_thread_and_releases_session(self):
        token_started, cleanup_started, allow_exit, request_returned = (Event() for _ in range(4))

        def tokens(*_):
            token_started.set()
            allow_exit.wait(5)

        def fail_conversion(**_):
            raise RuntimeError("acoustic model failure")

        def report(stage, outcome):
            if (stage, outcome) == ("tts_token_cleanup", "started"):
                cleanup_started.set()

        model = SimpleNamespace(
            llm_job=tokens, token2wav=fail_conversion, lock=Lock(),
            llm_end_dict={"failed": False}, tts_speech_token_dict={"failed": [1]},
            hift_cache_dict={"failed": None}, flow=SimpleNamespace(inference=fail_conversion),
            hift=SimpleNamespace(inference=fail_conversion),
        )
        errors = []

        def synthesize():
            try:
                with observe_synthesis(model, report):
                    Thread(target=model.llm_job, args=("failed",)).start()
                    self.assertTrue(token_started.wait(2))
                    model.token2wav(uuid="failed")
            except Exception as exc:
                errors.append(exc)
            finally:
                request_returned.set()

        request = Thread(target=synthesize)
        request.start()
        try:
            self.assertTrue(cleanup_started.wait(2))
            self.assertFalse(request_returned.is_set())
            self.assertIn("failed", model.tts_speech_token_dict)
        finally:
            allow_exit.set()
            request.join(2)
        self.assertFalse(request.is_alive())
        self.assertEqual([str(exc) for exc in errors], ["acoustic model failure"])
        self.assertEqual(model.llm_end_dict, {})
        self.assertEqual(model.hift_cache_dict, {})
        self.assertEqual(model.tts_speech_token_dict, {})

    def test_token_target_called_after_scope_exit_skips_model_work(self):
        def unexpected(*_):
            self.fail("A delayed token thread started model work after synthesis closed")

        model = SimpleNamespace(
            llm_job=unexpected, token2wav=unexpected, lock=Lock(),
            llm_end_dict={"delayed": False}, tts_speech_token_dict={"delayed": []},
            hift_cache_dict={"delayed": None}, flow=SimpleNamespace(inference=unexpected),
            hift=SimpleNamespace(inference=unexpected),
        )
        with observe_synthesis(model, None):
            bound_target = model.llm_job
        bound_target("delayed")
        self.assertEqual(model.llm_end_dict, {})
        self.assertEqual(model.hift_cache_dict, {})
        self.assertEqual(model.tts_speech_token_dict, {})

    def test_scope_exit_stops_token_iteration_and_closes_the_model_generator(self):
        generated, closed = [], Event()

        def infer():
            try:
                for token in range(10):
                    generated.append(token)
                    yield token
            finally:
                closed.set()

        model = SimpleNamespace(
            lock=Lock(), llm=SimpleNamespace(inference=infer), llm_job=infer, token2wav=infer,
            flow=SimpleNamespace(inference=infer), hift=SimpleNamespace(inference=infer),
        )
        with observe_synthesis(model, None):
            tokens = model.llm.inference()
            self.assertEqual(next(tokens), 0)
        self.assertEqual(list(tokens), [])
        self.assertEqual(generated, [0])
        self.assertTrue(closed.is_set())
        self.assertIs(model.llm.inference, infer)

    def test_wav_deadline_closes_token_generation_before_acoustic_conversion(self):
        closed = Event()
        convert = Mock()

        def infer():
            try:
                yield 1
                self.fail("Token generation continued beyond the deadline")
            finally:
                closed.set()

        def tokens(*_):
            for token in model.llm.inference():
                model.tts_speech_token_dict["wav"].append(token)

        model = SimpleNamespace(
            lock=Lock(), llm=SimpleNamespace(inference=infer), llm_job=tokens, token2wav=convert,
            flow=SimpleNamespace(inference=convert), hift=SimpleNamespace(inference=convert),
            llm_end_dict={"wav": False}, tts_speech_token_dict={"wav": []}, hift_cache_dict={"wav": None},
        )
        with (
            patch("app.tts.diagnostics.monotonic", side_effect=(9, 11)),
            observe_synthesis(model, None, deadline=10),
            self.assertRaises(SynthesisDeadlineExceeded),
        ):
            thread = Thread(target=model.llm_job, args=("wav",))
            thread.start()
            thread.join(1)
            self.assertTrue(closed.is_set())
            self.assertEqual(model.tts_speech_token_dict["wav"], [1])
            model.token2wav(uuid="wav")
        convert.assert_not_called()
        self.assertEqual(model.tts_speech_token_dict, {})
        self.assertEqual(model.hift_cache_dict, {})

    def test_stream_cancel_closes_the_token_generator_without_converting_partial_tokens(self):
        observed = Event()
        convert = Mock()

        def infer():
            try:
                yield 1
                self.fail("Token generation continued after cancellation")
            finally:
                observed.set()

        def tokens(*_):
            for token in model.llm.inference():
                model.tts_speech_token_dict["stream"].append(token)
                canceled.set()

        canceled = Event()
        model = SimpleNamespace(
            lock=Lock(), llm=SimpleNamespace(inference=infer), llm_job=tokens, token2wav=convert,
            flow=SimpleNamespace(inference=convert), hift=SimpleNamespace(inference=convert),
            llm_end_dict={"stream": False}, tts_speech_token_dict={"stream": []}, hift_cache_dict={"stream": None},
        )
        with observe_synthesis(model, None, canceled=canceled.is_set), self.assertRaises(SynthesisCanceled):
            thread = Thread(target=model.llm_job, args=("stream",))
            thread.start()
            thread.join(1)
            self.assertTrue(observed.is_set())
            model.token2wav(uuid="stream")
        convert.assert_not_called()
        self.assertEqual(model.tts_speech_token_dict, {})

    def test_preload_finishes_warmup_before_marking_ready(self):
        with (
            patch.multiple(tts, COSYVOICE_AVAILABLE=True, _tts_service=None, _status="cold", _retry_at=0),
            patch.object(tts, "TTSService") as build,
        ):
            model = build.return_value
            model.warm_up.side_effect = lambda **_: self.assertEqual(tts.tts_status(), "loading")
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
