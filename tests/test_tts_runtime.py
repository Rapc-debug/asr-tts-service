import json
import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Lock, Thread
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from app.telemetry import cosyvoice_text_filter
from app.tts.diagnostics import SynthesisCanceled, SynthesisDeadlineExceeded, TokenGenerationError, observe_synthesis
from app.tts import service as tts
from app.tts.text import spoken_fragments, spoken_text


class TTSRuntimeTests(TestCase):
    def test_empty_speaker_config_can_be_repaired_after_startup(self):
        with TemporaryDirectory() as directory:
            config = Path(directory) / "speakers.json"
            wav = Path(directory) / "prompt.wav"
            wav.touch()
            with patch.dict("os.environ", TTS_SPEAKERS_FILE=str(config)):
                tts.invalidate_speaker_references()
                self.addCleanup(tts.invalidate_speaker_references)
                config.write_text("{}", encoding="utf8")
                self.assertEqual(tts.speaker_references(), {})
                config.write_text(json.dumps({"speaker": {"wav": wav.name, "text": "prompt"}}), encoding="utf8")
                self.assertEqual(tts.speaker_references()["speaker"].wav, wav)

    def test_custom_tts_config_keeps_upstream_loader(self):
        if not tts.COSYVOICE_AVAILABLE:
            self.skipTest("requires the CosyVoice runtime")
        from app.tts import loader
        with TemporaryDirectory() as directory, patch.object(loader, "CosyVoice2") as native:
            path = Path(directory)
            (path / "cosyvoice2.yaml").write_text("custom: true", encoding="utf8")
            self.assertIs(loader.load_model(path), native.return_value)
            native.assert_called_once_with(str(path), fp16=loader.torch.cuda.is_available())

    def test_config_only_encoder_keeps_shared_weights_and_rotary_buffer(self):
        if not tts.COSYVOICE_AVAILABLE:
            self.skipTest("requires the CosyVoice runtime")
        import torch
        from transformers import Qwen2Config, Qwen2ForCausalLM
        from app.tts.loader import CheckpointEncoder

        config = Qwen2Config(vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                             num_attention_heads=2, num_key_value_heads=1, tie_word_embeddings=True)
        with TemporaryDirectory() as directory, TemporaryDirectory() as config_only:
            Qwen2ForCausalLM(config).save_pretrained(directory)
            reference = Qwen2ForCausalLM.from_pretrained(directory)
            config.save_pretrained(config_only)
            restored = CheckpointEncoder(config_only).model.eval()
            restored.load_state_dict(reference.state_dict(), strict=True)
        self.assertIs(restored.get_input_embeddings().weight, restored.get_output_embeddings().weight)
        ids = torch.tensor([[1, 2, 3]])
        with torch.inference_mode():
            torch.testing.assert_close(reference(ids).logits, restored(ids).logits, rtol=0, atol=0)

    def test_resident_cuda_projections_match_autocast_for_prompt_and_cached_tokens(self):
        import torch
        if not torch.cuda.is_available() or not tts.COSYVOICE_AVAILABLE:
            self.skipTest("requires the CUDA CosyVoice2 runtime")
        from cosyvoice.llm.llm import Qwen2Encoder
        from transformers import Qwen2Config, Qwen2ForCausalLM

        encoder = Qwen2Encoder.__new__(Qwen2Encoder)
        torch.nn.Module.__init__(encoder)
        encoder.model = Qwen2ForCausalLM(Qwen2Config(vocab_size=80, hidden_size=32, intermediate_size=64,
                                                     num_hidden_layers=2, num_attention_heads=4,
                                                     num_key_value_heads=2)).cuda().eval()
        model = SimpleNamespace(fp16=False, device=torch.device("cuda"), llm=SimpleNamespace(llm=encoder))
        weights = encoder.model.model.layers[0].self_attn.q_proj
        tts._store_cuda_projections(model)
        self.assertEqual(weights.weight.dtype, torch.float32)

        prompt = torch.tensor([[1, 2, 3, 4]], device="cuda")
        def logits():
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
                first = encoder.model(input_ids=prompt, use_cache=True)
                next_token = encoder.model(input_ids=prompt[:, :1], past_key_values=first.past_key_values)
                return first.logits, next_token.logits

        before = logits()
        model.fp16 = True
        tts._store_cuda_projections(model)
        self.assertEqual(weights.weight.dtype, torch.float16)
        self.assertEqual(encoder.model.model.embed_tokens.weight.dtype, torch.float32)
        self.assertEqual(encoder.model.model.layers[0].input_layernorm.weight.dtype, torch.float32)
        self.assertEqual(encoder.model.lm_head.weight.dtype, torch.float32)
        for reference, compact in zip(before, logits()):
            torch.testing.assert_close(reference, compact, atol=0, rtol=0)

    def test_static_attention_mask_reuses_only_geometry_and_repairs_empty_rows(self):
        import torch
        from app.tts.attention import static_chunk_masks

        fallback = Mock()
        geometry = Mock(side_effect=lambda n, size, left, device:
                        (torch.arange(n)[None, :] // size <= torch.arange(n)[:, None] // size).to(device))
        build = static_chunk_masks(fallback, geometry)
        xs = torch.zeros(2, 4, 1)
        mask = torch.tensor([[[1, 1, 0, 0]], [[0, 0, 1, 0]]], dtype=torch.bool)
        for padding in (mask, ~mask):
            expected = padding & torch.tensor([[1, 1, 0, 0], [1, 1, 0, 0], [1, 1, 1, 1], [1, 1, 1, 1]], dtype=torch.bool)
            expected[expected.sum(-1) == 0] = True
            self.assertTrue(torch.equal(build(xs, padding, False, False, 0, 2, -1), expected))
        geometry.assert_called_once()
        empty = torch.zeros_like(mask)
        self.assertTrue(build(xs, empty, False, False, 0, 0, -1).all())
        self.assertIs(build(xs, mask, True, False, 2, 2, 1), fallback.return_value)
        fallback.assert_called_once()

    def test_fast_duplex_changes_only_incremental_text_and_restores_hop_after_close(self):
        from contextlib import nullcontext
        import torch

        service = object.__new__(tts.TTSService)
        runtime = SimpleNamespace(token_hop_len=25)
        def generate(*args, **kwargs):
            runtime.token_hop_len = 50
            yield {"tts_speech": torch.zeros(1, 10)}
        service.model = SimpleNamespace(model=runtime, sample_rate=24000, inference_zero_shot=generate)
        for enabled, incremental, steps, expected in (
            (False, True, 10, 10), (True, False, 10, 10), (True, True, 10, 8), (True, True, 6, 6),
        ):
            with (self.subTest(enabled=enabled, incremental=incremental, steps=steps),
                  patch.multiple(tts, TTS_DUPLEX_LOW_LATENCY=enabled, TTS_STREAM_FLOW_STEPS=steps),
                  patch.object(tts, "_synthesis_scope", return_value=nullcontext()) as scope):
                text = (piece for piece in ("你", "好")) if incremental else "你好"
                chunks = service.stream_pcm(text, "demo")
                next(chunks)
                chunks.close()
                self.assertEqual(scope.call_args.kwargs["stream_flow_steps"], expected)
                self.assertEqual(scope.call_args.kwargs["duplex_decoder"], enabled and incremental)
                self.assertEqual(runtime.token_hop_len, 25)

    def test_speech_decoder_matches_qwen_hidden_states_during_prefill_and_cached_decode(self):
        import torch
        from transformers import Qwen2Config, Qwen2ForCausalLM
        from app.tts.diagnostics import _speech_decoder_step

        model = Qwen2ForCausalLM(Qwen2Config(vocab_size=80, hidden_size=32, intermediate_size=64,
                                             num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2)).eval()
        step = _speech_decoder_step(model.get_decoder())
        reference_cache = candidate_cache = None
        with torch.inference_mode():
            for length, total in ((4, 4), (1, 5), (2, 7)):
                xs = torch.randn(1, length, 32)
                masks = torch.ones(1, total, total, dtype=torch.bool).tril()
                expected = model(inputs_embeds=xs, attention_mask=masks[:, -1, :], past_key_values=reference_cache,
                                 output_hidden_states=True, use_cache=True, return_dict=True)
                actual, candidate_cache = step(xs, masks, candidate_cache)
                torch.testing.assert_close(actual, expected.hidden_states[-1], atol=0, rtol=0)
                reference_cache = expected.past_key_values
                self.assertEqual(candidate_cache.get_seq_length(), reference_cache.get_seq_length())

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
                self.check_fragment_splits(original, expected.replace(" 横杠 ", "，横杠，"))

    def check_fragment_splits(self, text, expected):
        self.assertEqual("".join(spoken_fragments(iter(text))), expected)
        for cut in range(1, len(text)):
            self.assertEqual("".join(spoken_fragments((text[:cut], text[cut:]))), expected, cut)

    def test_incremental_plain_text_and_completed_identifiers_do_not_wait_for_end(self):
        source = iter(("今天好。验", "证", "码0012", "。欢迎", "回来"))
        spoken = spoken_fragments(source)
        self.assertEqual(next(spoken), "今天好。")
        self.assertEqual(next(spoken), "验证码零零一二。欢迎")
        self.assertEqual(next(source), "回来")
        source = iter(("验证码001234，", "稍后失效。"))
        self.assertEqual(next(spoken_fragments(source)), "验证码零零一二三四，")
        self.assertEqual(next(source), "稍后失效。")
        self.check_fragment_splits("验证码0012。编号为AX-007", "验证码零零一二。编号为A X，横杠，零零七")

    def test_incremental_controls_remain_intact_across_fragments(self):
        self.assertEqual(list(spoken_fragments(("前<", "|验", "证码123", "|>后"))),
                         ["前", "<|验证码123|>", "后"])
        self.assertEqual(list(spoken_fragments(("<|", "未结束"))), ["<|未结束"])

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
                if "<|" not in text and len(text) < 100:
                    self.check_fragment_splits(text, text)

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
        with patch.object(tts, "_synthesis_scope"):
            self.assertTrue(list(service.stream_pcm(iter(original), "demo")))
        self.assertEqual("".join(module.inference_zero_shot.call_args.args[0]), normalized)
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

    def test_acoustic_error_wakes_duplex_token_thread_waiting_for_another_frame(self):
        from collections import deque
        from time import monotonic
        from app.worker import _text_fragments

        waiting, closed, interrupted = Event(), Event(), Event()
        def tokens(session):
            def poll():
                waiting.set()
                return False
            try:
                list(_text_fragments("您好", deque(), poll, monotonic() + 2, closed, Event()))
            except SynthesisCanceled:
                interrupted.set()
                raise

        model = SimpleNamespace(llm_job=tokens, token2wav=Mock(side_effect=ValueError("flow failed")),
                                lock=Lock(), flow=SimpleNamespace(inference=Mock()), hift=SimpleNamespace(inference=Mock()),
                                llm_end_dict={}, tts_speech_token_dict={}, hift_cache_dict={})
        with self.assertRaisesRegex(ValueError, "flow failed"), observe_synthesis(model, None, input_closed=closed):
            thread = Thread(target=model.llm_job, args=("session",))
            thread.start()
            self.assertTrue(waiting.wait(1))
            model.token2wav(uuid="session")
        self.assertTrue(interrupted.is_set())
        self.assertFalse(thread.is_alive())
        self.assertEqual(model.llm_end_dict, {})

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
            with self.assertRaises(tts.TTSUnavailable) as failed:
                tts.get_tts_service()
            self.assertEqual(tts.tts_status(), "failed")
            with self.assertRaises(tts.TTSUnavailable) as deferred:
                tts.get_tts_service()
            self.assertTrue(failed.exception.attempted)
            self.assertFalse(deferred.exception.attempted)
            self.assertEqual(failed.exception.retry_at, 10 + tts.INITIALIZATION_RETRY_SECONDS)
            self.assertEqual(deferred.exception.retry_at, failed.exception.retry_at)
            build.assert_called_once()

    def test_cosyvoice_logs_keep_metrics_and_drop_input_text(self):
        def record(message):
            return logging.LogRecord("root", logging.INFO, "cosyvoice.py", 98, message, (), None)

        self.assertFalse(cosyvoice_text_filter.filter(record("synthesis text private message")))
        self.assertTrue(cosyvoice_text_filter.filter(record("yield speech len 3.0, rtf 1.1")))
