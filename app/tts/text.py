"""Handle identifiers that should be spoken character by character."""

import re
import unicodedata
from collections.abc import Iterable, Iterator


_CODE_CHARACTERS = "A-Za-zＡ-Ｚａ-ｚ0-9０-９"
_LABELS = ("验证码", "校验码", "短信码", "动态码", "订单号", "工单号", "运单号", "序列号", "参考号", "编号")
_LABEL_STARTS = {label[:size] for label in _LABELS for size in range(1, len(label))}
_LABEL_SUFFIX = re.compile("(?:" + "|".join(sorted(_LABEL_STARTS)) + r")\Z")
_PREFIX = (r"(?:" + "|".join(_LABELS) + r")"
           r'\s*(?:(?:是|为)\s*)?(?:[:：]\s*)?(?:[#＃]\s*)?(?:[（(【\[“「"]\s*)?')
_VALUE = rf"[{_CODE_CHARACTERS}]+(?:[-－_＿][{_CODE_CHARACTERS}]+)*"
_IDENTIFIER = re.compile(
    rf'(?P<prefix>{_PREFIX})'
    # A thousands separator follows a group of at most three leading digits.
    r'(?![0-9０-９]{1,3}[,，][0-9０-９]{3}(?!\d))'
    rf'(?P<value>{_VALUE})'
    rf'(?![{_CODE_CHARACTERS}]|[-－_＿][{_CODE_CHARACTERS}]|[.．]\d|\s*[％%元年月日点时分秒])'
)
# A later fragment can extend the value, supply a unit after spaces, or
# distinguish a decimal/thousands separator from sentence punctuation.
_UNFINISHED = re.compile(
    rf"{_PREFIX}(?:{_VALUE}(?:[-－_＿.．]|\s*)|[0-9０-９]{{1,3}}[,，][0-9０-９]{{0,3}})?\Z"
)
_DIGIT_NAMES = str.maketrans("0123456789", "零一二三四五六七八九")


def _speak_identifier(match: re.Match) -> str:
    value = unicodedata.normalize("NFKC", match["value"])
    if not any(character.isdigit() for character in value):
        return match[0]
    pieces = []
    for part in re.findall(r"[A-Za-z]+|[0-9]+|[-_]", value):
        if part.isalpha():
            pieces.append(" ".join(part.upper()))
        elif part.isdigit():
            pieces.append(part.translate(_DIGIT_NAMES))
        else:
            pieces.append("横杠" if part == "-" else "下划线")
    return match["prefix"] + " ".join(pieces)


def spoken_text(text: str) -> str:
    # The pinned frontend treats these spans as caller-supplied synthesis controls.
    if "<|" in text and "|>" in text:
        return text
    return _IDENTIFIER.sub(_speak_identifier, text)


def _spoken_fragment(text: str) -> str:
    # With incremental tokenization the model can blend the letter before a hyphen
    # into the word 横杠. Punctuation cues keep them distinct in the audio.
    return _IDENTIFIER.sub(lambda match: _speak_identifier(match).replace(" 横杠 ", "，横杠，"), text)


def split_ready_text(text: str) -> tuple[list[str], str]:
    """Separate stable model inputs from a suffix that needs another fragment."""
    ready = []
    while "<|" in text:
        before, _, control = text.partition("<|")
        if before:
            ready.append(before)
        token, end, text = control.partition("|>")
        if not end:
            return ready, "<|" + control
        ready.append("<|" + token + end)
    cut = len(text)
    if text.endswith("<"):
        cut -= 1
    else:
        for pattern in (_UNFINISHED, _LABEL_SUFFIX):
            match = pattern.search(text)
            if match:
                cut = min(cut, match.start())
    if cut:
        ready.append(text[:cut])
    return ready, text[cut:]


def spoken_fragments(fragments: Iterable[str]) -> Iterator[str]:
    """Emit ordinary text immediately and keep ambiguous identifier suffixes for lookahead."""
    pending = ""
    for delta in fragments:
        ready, pending = split_ready_text(pending + delta)
        for part in ready:
            yield part if part.startswith("<|") else _spoken_fragment(part)
    if pending:
        yield pending if pending.startswith("<|") else _spoken_fragment(pending)
