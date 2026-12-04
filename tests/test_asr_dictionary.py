import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import jieba
from filelock import FileLock, Timeout

from app.asr.dictionary import _compiled_dictionary, punctuation_options


class DictionaryTests(TestCase):
    def test_equivalent_frequencies_tags_and_invalidation(self):
        with TemporaryDirectory() as root, patch.object(jieba.finalseg, "Force_Split_Words", set()):
            source = Path(root) / "jieba_usr_dict"
            cache = Path(root) / "cache"
            source.write_text("云语音\n云语音 77 nz\n用户词组\n空词 0\n", encoding="utf8")
            compiled = _compiled_dictionary(source, cache)
            original, restored = jieba.Tokenizer(), jieba.Tokenizer()
            original.load_userdict(str(source))
            restored.load_userdict(str(compiled))
            self.assertEqual((original.FREQ, original.total, original.user_word_tag_tab),
                             (restored.FREQ, restored.total, restored.user_word_tag_tab))
            with patch.object(jieba.Tokenizer, "load_userdict", side_effect=AssertionError("rebuilt on hit")):
                self.assertEqual(_compiled_dictionary(source, cache), compiled)
            valid = compiled.read_bytes()
            compiled.write_bytes(b"interrupted")
            key = compiled.stem.split("-")[0]
            partial = cache / f"{key}.partial"
            partial.write_bytes(b"unfinished build")
            with FileLock(cache / f"{key}.lock", preserve_lock_file=True):
                with self.assertRaises(Timeout):
                    _compiled_dictionary(source, cache)
                self.assertEqual(partial.read_bytes(), b"unfinished build")
            self.assertEqual(_compiled_dictionary(source, cache).read_bytes(), valid)
            self.assertFalse(partial.exists())
            source.write_text("另一个词\n", encoding="utf8")
            self.assertNotEqual(_compiled_dictionary(source, cache), compiled)

    def test_unwritable_cache_keeps_native_model_options(self):
        with TemporaryDirectory() as root:
            folder = Path(root)
            source = folder / "jieba_usr_dict"
            source.write_text("新词\n", encoding="utf8")
            (folder / "configuration.json").write_text(json.dumps({
                "file_path_metas": {"config": "config.yaml", "jieba_usr_dict": source.name},
            }), encoding="utf8")
            (folder / "config.yaml").write_text("model: CTTransformer", encoding="utf8")
            with patch.dict("os.environ", ASR_DICTIONARY_CACHE_DIR=str(source)), patch.object(jieba.dt, "initialized", False):
                self.assertEqual(punctuation_options(folder), {})
