"""Read raw PCM16 and common mono PCM16 WAV layouts without conversion."""

import os
import struct
from typing import BinaryIO, Callable

from fastapi import HTTPException


def _wav_data_size(source: BinaryIO, rate: int, file_end: int, check: Callable[[], None]) -> int | None:
    pcm_format = struct.pack("<4sIHHIIHH", b"fmt ", 16, 1, 1, rate, rate * 2, 2, 16)
    header = source.read(36)
    if header[:4] != b"RIFF" or header[8:12] != b"WAVE" or header[12:] != pcm_format:
        return None
    riff_size = int.from_bytes(header[4:8], "little")
    if riff_size in (0, 0xffffffff):
        return None  # Streaming encoders can leave the size unknown.
    while True:
        check()
        chunk = source.read(8)
        if len(chunk) != 8:
            return None
        kind, size = struct.unpack("<4sI", chunk)
        if kind == b"data":
            if size == 0xffffffff:
                return None
            data_end = source.tell() + size
            if data_end > file_end:
                raise HTTPException(400, "WAV 音频数据不完整")
            if data_end != file_end or data_end != riff_size + 8:
                return None  # Additional chunks and unfamiliar layouts go to the demuxer.
            if size % 2:
                raise HTTPException(400, "WAV 音频数据不完整")
            return size
        if kind not in (b"LIST", b"JUNK"):
            return None
        source.seek(size + (size % 2), os.SEEK_CUR)


def read_pcm(source: BinaryIO, audio_format: str, rate: int, max_seconds: int, max_bytes: int,
             check: Callable[[], None]) -> bytes | bytearray | None:
    source.seek(0, os.SEEK_END)
    file_size = source.tell()
    source.seek(0)
    if file_size > max_bytes:
        raise HTTPException(413, f"音频文件不得超过 {max_bytes} 字节")
    size = _wav_data_size(source, rate, file_size, check) if audio_format == "wav" else file_size
    if size is None or size % 2:
        return None
    if size > max_seconds * rate * 2:
        raise HTTPException(413, f"音频不得超过 {max_seconds} 秒")

    pcm = bytearray()
    while len(pcm) < size:
        check()
        chunk = source.read(min(size - len(pcm), 256 * 1024))
        if not chunk:
            raise HTTPException(400, "音频数据不完整")
        if len(chunk) == size:
            check()
            return chunk
        pcm.extend(chunk)
    check()
    return pcm
