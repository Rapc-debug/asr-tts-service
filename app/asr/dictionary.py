"""Cache Jieba's inferred word frequencies in its native text dictionary format."""

import hashlib
import json
import logging
import os
import sys
from pathlib import Path

import jieba
import yaml
from filelock import FileLock

logger = logging.getLogger("uvicorn.error.service")


def _digest(stream):
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(block)
    return digest.hexdigest()


def _cached_path(cache, key):
    for candidate in cache.glob(f"{key}-*.txt"):
        with candidate.open("rb") as compiled:
            if candidate.stem == f"{key}-{_digest(compiled)}":
                return candidate
    return None


def _write_frequencies(source, output):
    # Preserve insertion order, repeated words and optional POS tags.
    class Compiler(jieba.Tokenizer):
        def add_word(self, word, freq=None, tag=None):
            super().add_word(word, freq, tag)
            line = f"{word} {self.FREQ[word]}" + (f" {tag}" if tag else "")
            output.write((line + "\n").encode("utf-8"))

    source.seek(0)
    Compiler().load_userdict(source)


def _compiled_dictionary(source, cache):
    with jieba.dt.get_dict_file() as base, source.open("rb") as words:
        key = hashlib.sha256("|".join(("1", jieba.__version__, sys.implementation.cache_tag,
                                       _digest(base), _digest(words))).encode()).hexdigest()
        cache.mkdir(mode=0o700, parents=True, exist_ok=True)
        hit = _cached_path(cache, key)
        if hit:
            return hit
        lock = FileLock(cache / f"{key}.lock", timeout=0, preserve_lock_file=True, fallback_to_soft=False)
        with lock:
            hit = _cached_path(cache, key)
            if hit:
                return hit
            # A killed builder leaves at most one partial file for this key.
            temporary = cache / f"{key}.partial"
            temporary.unlink(missing_ok=True)
            try:
                with temporary.open("x+b") as output:
                    _write_frequencies(words, output)
                    output.seek(0)
                    target = cache / f"{key}-{_digest(output)}.txt"
                os.replace(temporary, target)
                return target
            finally:
                temporary.unlink(missing_ok=True)


def punctuation_options(model_dir):
    source = model_dir / "jieba_usr_dict"
    manifest = model_dir / "configuration.json"
    if not source.is_file() or not manifest.is_file() or jieba.dt.initialized or jieba.dt.dictionary:
        return {}
    try:
        config = json.loads(manifest.read_text(encoding="utf-8"))
        metas = config.get("file_path_metas") if isinstance(config, dict) else None
        if not isinstance(metas, dict) or metas.get("jieba_usr_dict") != source.name or metas.get("config") != "config.yaml":
            return {}
        model = yaml.safe_load((model_dir / "config.yaml").read_text(encoding="utf-8"))
        if not isinstance(model, dict) or model.get("model") != "CTTransformer":
            return {}
        directory = os.getenv("ASR_DICTIONARY_CACHE_DIR")
        cache = Path(directory) if directory else Path.home() / ".cache" / "asr-tts-service" / "jieba"
        return {"punc_kwargs": {"jieba_usr_dict": str(_compiled_dictionary(source, cache))}}
    except (OSError, ValueError, yaml.YAMLError) as exc:
        logger.warning("Using original ASR dictionary: %s", type(exc).__name__)
        return {}
