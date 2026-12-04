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
    data_start = None
    data_size = 0
    while source.tell() < file_end:
        check()
        chunk = source.read(8)
        if len(chunk) != 8:
            raise HTTPException(400, "WAV 分块头不完整")
        kind, size = struct.unpack("<4sI", chunk)
        start = source.tell()
        end = start + size + (size % 2)
        if kind == b"data":
            if size == 0xffffffff or data_start is not None:
                return None
            if size % 2:
                raise HTTPException(400, "WAV 音频数据不完整")
            data_start, data_size = start, size
            if end == file_end == riff_size + 8:
                return size
        elif kind not in (b"LIST", b"JUNK"):
            return None
        if end > file_end or riff_size + 8 > file_end:
            raise HTTPException(400, "WAV 分块数据不完整")
        if riff_size + 8 != file_end:
            return None
        if kind == b"LIST" and (size < 4 or source.read(4) != b"INFO"):
            return None
        source.seek(end)
    if data_start is None:
        return None
    source.seek(data_start)
    return data_size


def read_pcm(source: BinaryIO, audio_format: str, rate: int, max_seconds: int, max_bytes: int,
             check: Callable[[], None]) -> bytes | bytearray | None:
    source.seek(0, os.SEEK_END)
    file_size = source.tell()
    source.seek(0)
    if file_size > max_bytes:
        raise HTTPException(413, f"音频文件不得超过 {max_bytes} 字节")
    size = _wav_data_size(source, rate, file_size, check) if audio_format == "wav" else file_size
    if size is None:
        return None
    if size % 2:
        raise HTTPException(400, "PCM16 音频最后一个采样不完整")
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
