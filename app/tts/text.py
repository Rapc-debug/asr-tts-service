"""Handle identifiers that should be spoken character by character."""

import re
import unicodedata


_CODE_CHARACTERS = "A-Za-zＡ-Ｚａ-ｚ0-9０-９"
_IDENTIFIER = re.compile(
    r'(?P<prefix>(?:验证码|校验码|短信码|动态码|订单号|工单号|运单号|序列号|参考号|编号)'
    r'\s*(?:(?:是|为)\s*)?(?:[:：]\s*)?(?:[#＃]\s*)?(?:[（(【\[“「"]\s*)?)'
    # A thousands separator follows a group of at most three leading digits.
    r'(?![0-9０-９]{1,3}[,，][0-9０-９]{3}(?!\d))'
    rf'(?P<value>[{_CODE_CHARACTERS}]+(?:[-－_＿][{_CODE_CHARACTERS}]+)*)'
    rf'(?![{_CODE_CHARACTERS}]|[-－_＿][{_CODE_CHARACTERS}]|[.．]\d|\s*[％%元年月日点时分秒])'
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
