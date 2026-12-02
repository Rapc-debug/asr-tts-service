"""Observe and supervise the pinned CosyVoice2 pipeline."""

from contextlib import ExitStack, closing, contextmanager
from functools import wraps
from threading import Event, current_thread
from time import monotonic


class TokenGenerationError(RuntimeError):
    pass


class SynthesisDeadlineExceeded(TimeoutError):
    pass


class SynthesisCanceled(RuntimeError):
    pass


@contextmanager
def phase(progress, name):
    if progress is None:
        yield
        return

    progress(name, "started")
    try:
        yield
    except Exception as exc:
        progress(name, type(exc).__name__)
        raise
    else:
        progress(name, "finished")


def _observe_call(original, progress, name):
    @wraps(original)
    def observed(*args, **kwargs):
        with phase(progress, name):
            return original(*args, **kwargs)

    return observed


def _set_stream_flow_steps(original, steps):
    @wraps(original)
    def decode(*args, **kwargs):
        if kwargs.get("streaming"):
            kwargs["n_timesteps"] = steps
        return original(*args, **kwargs)

    return decode


def _speech_decoder_step(decoder):
    # The pinned CosyVoice Qwen2Encoder consumes only the last hidden state and
    # KV cache. Its separate speech head predicts the next audio token.
    def step(xs, masks, cache=None):
        result = decoder(inputs_embeds=xs, attention_mask=masks[:, -1, :], past_key_values=cache,
                         use_cache=True, output_hidden_states=False, return_dict=True)
        return result.last_hidden_state, result.past_key_values

    return step


def check_canceled(canceled):
    if canceled is not None and canceled():
        raise SynthesisCanceled


def _check_stop(deadline, canceled):
    check_canceled(canceled)
    if deadline is not None and monotonic() >= deadline:
        raise SynthesisDeadlineExceeded


def _stop_token_iterator(original, stop, deadline, canceled):
    @wraps(original)
    def generate(*args, **kwargs):
        with closing(original(*args, **kwargs)) as tokens:
            while not stop.is_set():
                _check_stop(deadline, canceled)
                try:
                    token = next(tokens)
                except StopIteration:
                    return
                if not stop.is_set():
                    yield token

    return generate


@contextmanager
def observe_synthesis(model, progress, *, deadline=None, canceled=None, stream_flow_steps=10,
                      duplex_decoder=False, duplex_masks=False, input_closed=None):
    failures = {}
    sessions = set()
    token_threads = set()
    # An acoustic failure must also wake a token thread waiting for the next LLM text frame.
    closed = input_closed if input_closed is not None else Event()
    run_tokens = model.llm_job
    convert_tokens = model.token2wav

    def clear_session(session):
        model.tts_speech_token_dict.pop(session, None)
        model.llm_end_dict.pop(session, None)
        model.hift_cache_dict.pop(session, None)

    def generate_tokens(*args):
        session = args[-1]  # The pinned model passes its session UUID last.
        thread = current_thread()
        with model.lock:
            if closed.is_set():
                clear_session(session)
                return
            sessions.add(session)
            token_threads.add(thread)
        try:
            with phase(progress, "tts_tokens"):
                run_tokens(*args)
        except Exception as exc:
            with model.lock:
                failures[session] = type(exc)
                # Wake the streaming loop. The conversion hook reports the failure
                # before the model uses any incomplete tokens.
                model.llm_end_dict[session] = True
        finally:
            with model.lock:
                token_threads.discard(thread)

    def check_tokens(request):
        with model.lock:
            failure = failures.get(request)
        if failure in (SynthesisDeadlineExceeded, SynthesisCanceled):
            raise failure
        if failure is not None:
            raise TokenGenerationError(f"CosyVoice2 token generation failed: {failure.__name__}")

    def tokens_to_waveform(*args, uuid, **kwargs):
        check_tokens(uuid)
        _check_stop(deadline, canceled)
        result = convert_tokens(*args, uuid=uuid, **kwargs)
        check_tokens(uuid)
        return result

    # The token thread takes its target from llm_job when synthesis begins.
    stages = [
        (model, "llm_job", generate_tokens),
        (model, "token2wav", tokens_to_waveform),
        (model.flow, "inference", _observe_call(model.flow.inference, progress, "tts_flow")),
        (model.hift, "inference", _observe_call(model.hift.inference, progress, "tts_vocoder")),
    ]
    if stream_flow_steps != 10:
        decoder = model.flow.decoder
        stages.append((decoder, "forward", _set_stream_flow_steps(decoder.forward, stream_flow_steps)))
    llm = getattr(model, "llm", None)
    if duplex_masks:
        from cosyvoice.flow import decoder as acoustic
        from cosyvoice.utils.mask import subsequent_chunk_mask
        from app.tts.attention import static_chunk_masks

        if type(getattr(model.flow.decoder, "estimator", None)) is acoustic.CausalConditionalDecoder:
            stages.append((acoustic, "add_optional_chunk_mask",
                           static_chunk_masks(acoustic.add_optional_chunk_mask, subsequent_chunk_mask)))
    if duplex_decoder:
        from cosyvoice.llm.llm import Qwen2Encoder
        from transformers import Qwen2ForCausalLM

        encoder = getattr(llm, "llm", None)
        if type(encoder) is Qwen2Encoder and type(encoder.model) is Qwen2ForCausalLM:
            stages.append((encoder, "forward_one_step", _speech_decoder_step(encoder.model.get_decoder())))
    for name in ("inference", "inference_bistream"):
        generate = getattr(llm, name, None)
        if generate is not None:
            stages.append((llm, name, _stop_token_iterator(generate, closed, deadline, canceled)))
    with ExitStack() as restore, phase(progress, "tts_generate"):
        for owner, attribute, wrapper in stages:
            original = getattr(owner, attribute)
            if attribute in vars(owner):
                restore.callback(setattr, owner, attribute, original)
            else:
                restore.callback(delattr, owner, attribute)
            setattr(owner, attribute, wrapper)
        try:
            yield
        finally:
            with model.lock:
                closed.set()
                remaining = tuple(token_threads)
            if remaining:
                # A flow or vocoder failure can unwind while the token thread is
                # still using the device. Keep the slot until it exits or the
                # parent's existing execution deadline replaces the worker.
                with phase(progress, "tts_token_cleanup"):
                    for thread in remaining:
                        thread.join()
            with model.lock:
                for session in sessions:
                    clear_session(session)
