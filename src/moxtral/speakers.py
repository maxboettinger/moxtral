from __future__ import annotations

import io
import os
import re
import stat
import struct
import unicodedata
import wave
from dataclasses import dataclass
from pathlib import Path

from moxtral.errors import InputError
from moxtral.models import SpeakerReference
from moxtral.sources import require_local_path

MAX_SPEAKERS = 8
MAX_CLIP_BYTES = 8 * 1024 * 1024
MIN_CLIP_SECONDS = 3
MAX_CLIP_SECONDS = 15

_GENERIC_LABEL = re.compile(r"speaker_[0-9]+")
# Control characters (tabs and line breaks included), line and paragraph separators and lone
# surrogates from undecodable arguments.
_FORBIDDEN_NAME_CATEGORIES = frozenset({"Cc", "Cs", "Zl", "Zp"})
_PCM_TAG = 1
_EXTENSIBLE_TAG = 0xFFFE
# KSDATAFORMAT_SUBTYPE_PCM in little-endian GUID layout.
_PCM_SUBTYPE = bytes.fromhex("01000000 0000 1000 8000 00aa00389b71")
_PCM_BIT_DEPTHS = frozenset({8, 16, 24, 32})
_FMT_FIELDS = struct.Struct("<HHIIHH")
_FMT_EXTENSION = struct.Struct("<HHI16s")  # cbSize, valid bits, channel mask, subtype
# Masks that decoders treat like "unspecified" (0). Every other mask picks channels, so it stays.
_DEFAULT_MASKS = {1: 0x4, 2: 0x3}
_CHUNK_HEADER = struct.Struct("<4sI")


@dataclass(frozen=True, slots=True)
class _Format:
    """The fmt chunk facts the rebuild needs beyond what `wave` reports."""

    frame_size: int
    extensible: bool  # `wave` on Python 3.11 reads only the plain PCM tag.
    valid_bits: int
    channel_mask: int


class _Rejected(Exception):
    """A clip problem. The text is fixed, so it can never contain input."""


def _name_problem(name: str) -> str | None:
    if any(unicodedata.category(character) in _FORBIDDEN_NAME_CATEGORIES for character in name):
        return "the name contains a control character or line break."
    trimmed = name.strip()
    if not trimmed:
        return "the name must not be blank."
    if _GENERIC_LABEL.fullmatch(trimmed) is not None:
        return "the name is reserved for anonymous speakers."
    return None


def _parse(position: int, value: str) -> tuple[str, str]:
    prefix = f"--speaker {position}:"
    name, separator, path = value.partition("=")
    if not separator:
        raise InputError(f"{prefix} expected NAME=FILE.")
    problem = _name_problem(name)
    if problem is not None:
        raise InputError(f"{prefix} {problem}")
    try:
        require_local_path(path)
    except InputError as error:
        raise InputError(f"{prefix} {error}") from None
    return name.strip(), path


def _pcm_format(data: bytes, offset: int, size: int) -> _Format:
    tag, channels, rate, byte_rate, alignment, bits = _FMT_FIELDS.unpack_from(data, offset)
    extensible = int(tag) == _EXTENSIBLE_TAG
    valid_bits = bits
    mask = 0
    if extensible:
        if size < _FMT_FIELDS.size + _FMT_EXTENSION.size:
            raise _Rejected("is not uncompressed PCM audio.")
        extra, valid_bits, mask, subtype = _FMT_EXTENSION.unpack_from(
            data, offset + _FMT_FIELDS.size
        )
        # cbSize counts the bytes after the two-byte size field itself.
        if size != _FMT_FIELDS.size + 2 + extra or not 0 < valid_bits <= bits:
            raise _Rejected("is not a valid WAV file.")
        if subtype != _PCM_SUBTYPE:
            raise _Rejected("is not uncompressed PCM audio.")
    elif tag != _PCM_TAG:
        raise _Rejected("is not uncompressed PCM audio.")
    if bits not in _PCM_BIT_DEPTHS:
        raise _Rejected("is not uncompressed PCM audio.")
    if not channels or not rate or alignment != channels * (bits // 8):
        raise _Rejected("is not a valid WAV file.")
    if byte_rate != rate * alignment:
        raise _Rejected("is not a valid WAV file.")
    return _Format(int(alignment), extensible, int(valid_bits), int(mask))


def _validate_wav(data: bytes) -> tuple[io.BytesIO, int, _Format]:
    """Check all chunk bounds and return the reader input, PCM byte count and format."""
    if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise _Rejected("is not a WAV file.")
    end = 8 + int.from_bytes(data[4:8], "little")
    if end > len(data):
        raise _Rejected("is truncated.")
    if end != len(data):
        raise _Rejected("is not a valid WAV file.")

    stream = io.BytesIO(data)
    fmt: _Format | None = None
    data_size = None
    offset = 12
    while offset < end:
        body = offset + _CHUNK_HEADER.size
        if body > end:
            raise _Rejected("is truncated.")
        chunk_id, size = _CHUNK_HEADER.unpack_from(data, offset)
        offset = body + size
        if offset > end:
            raise _Rejected("is truncated.")

        if chunk_id == b"fmt ":
            if fmt is not None or size < _FMT_FIELDS.size:
                raise _Rejected("is not a valid WAV file.")
            fmt = _pcm_format(data, body, size)
            if fmt.extensible:
                # Python 3.11 only reads tag 1. wave skips the remaining fmt bytes.
                stream.seek(body)
                stream.write(struct.pack("<H", _PCM_TAG))
                stream.seek(0)
        elif chunk_id == b"data":
            # wave rounds down the frame count when the last frame is incomplete.
            if fmt is None or data_size is not None or size % fmt.frame_size:
                raise _Rejected("is not a valid WAV file.")
            data_size = int(size)

        # Python's wave writer omits the pad byte on an odd final data chunk.
        if chunk_id == b"data" and offset == end:
            break
        offset += size & 1
        if offset > end:
            raise _Rejected("is truncated.")

    if fmt is None or data_size is None:
        raise _Rejected("is not a valid WAV file.")
    return stream, data_size, fmt


def _with_channel_mask(params: wave._wave_params, pcm: bytes, fmt: _Format) -> bytes:
    """Rebuild a PCM WAV whose header keeps the valid bits and channel mask, which `wave` drops."""
    bits = params.sampwidth * 8
    alignment = params.nchannels * params.sampwidth
    header = _FMT_FIELDS.pack(
        _EXTENSIBLE_TAG,
        params.nchannels,
        params.framerate,
        params.framerate * alignment,
        alignment,
        bits,
    ) + _FMT_EXTENSION.pack(22, fmt.valid_bits, fmt.channel_mask, _PCM_SUBTYPE)
    body = b"WAVE"
    for chunk_id, chunk in ((b"fmt ", header), (b"data", pcm)):
        body += _CHUNK_HEADER.pack(chunk_id, len(chunk)) + chunk + b"\x00" * (len(chunk) & 1)
    return b"RIFF" + struct.pack("<I", len(body)) + body


def _clean_wav(data: bytes) -> bytes:
    """Check the clip and return it rebuilt as a bare PCM WAV with the same frames.

    The result is plain PCM unless the channel mask assigns channels in a way plain PCM cannot say.
    """
    stream, data_size, fmt = _validate_wav(data)
    try:
        with wave.open(stream, "rb") as reader:
            params = reader.getparams()
            frames = params.nframes
            if frames < MIN_CLIP_SECONDS * params.framerate:
                raise _Rejected(f"is shorter than {MIN_CLIP_SECONDS} seconds.")
            if frames > MAX_CLIP_SECONDS * params.framerate:
                raise _Rejected(f"is longer than {MAX_CLIP_SECONDS} seconds.")
            pcm = reader.readframes(frames)
            if len(pcm) != data_size:
                raise _Rejected("is truncated.")

        if fmt.channel_mask not in (0, _DEFAULT_MASKS.get(params.nchannels)):
            return _with_channel_mask(params, pcm, fmt)

        clean = io.BytesIO()
        with wave.open(clean, "wb") as writer:
            writer.setparams(params)
            writer.writeframes(pcm)
        return clean.getvalue()
    except (wave.Error, EOFError, RuntimeError, struct.error):
        raise _Rejected("is not a valid WAV file.") from None


def _read_clip(position: int, text: str) -> bytes:
    prefix = f"--speaker {position}: file"
    try:
        path = Path(text).expanduser()
        info = path.stat()
    except (FileNotFoundError, NotADirectoryError):
        raise InputError(f"{prefix} does not exist.") from None
    except (OSError, RuntimeError, ValueError):
        raise InputError(f"{prefix} could not be read.") from None
    if not stat.S_ISREG(info.st_mode):
        raise InputError(f"{prefix} is not a regular file.")
    if info.st_size > MAX_CLIP_BYTES:
        raise InputError(f"{prefix} is larger than 8 MiB.")

    try:
        with path.open("rb") as handle:
            if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
                raise InputError(f"{prefix} is not a regular file.")
            data = handle.read(MAX_CLIP_BYTES + 1)
    except InputError:
        raise
    except (OSError, ValueError):
        raise InputError(f"{prefix} could not be read.") from None
    if len(data) > MAX_CLIP_BYTES:
        raise InputError(f"{prefix} is larger than 8 MiB.")
    if not data:
        raise InputError(f"{prefix} is empty.")

    try:
        return _clean_wav(data)
    except _Rejected as rejected:
        raise InputError(f"{prefix} {rejected}") from None


def read_speakers(values: tuple[str, ...]) -> tuple[SpeakerReference, ...]:
    """Validate the `NAME=FILE` values, then read each clip once.

    Count, names and paths are checked before any file is opened. Every message names the
    option and the position, never the name, the path or any bytes.
    """
    if len(values) > MAX_SPEAKERS:
        raise InputError(f"--speaker accepts at most {MAX_SPEAKERS} references.")

    entries: list[tuple[str, str]] = []
    positions: dict[str, int] = {}
    for position, value in enumerate(values, start=1):
        name, path = _parse(position, value)
        if name in positions:
            raise InputError(
                f"--speaker {position}: the name repeats the one of --speaker {positions[name]}."
            )
        positions[name] = position
        entries.append((name, path))

    return tuple(
        SpeakerReference(name, _read_clip(position, path))
        for position, (name, path) in enumerate(entries, start=1)
    )
