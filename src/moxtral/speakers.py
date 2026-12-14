from __future__ import annotations

import io
import os
import re
import stat
import struct
import unicodedata
import wave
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
_PCM_BIT_DEPTHS = frozenset({8, 16, 24, 32})
_FMT_FIELDS = struct.Struct("<HHIIHH")
_CHUNK_HEADER = struct.Struct("<4sI")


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


def _fmt_fields(data: bytes) -> tuple[int, int, int, int] | None:
    """Return tag, channels, rate and bit depth of the first fmt chunk before the data chunk."""
    offset = 12
    while offset + _CHUNK_HEADER.size <= len(data):
        chunk_id, size = _CHUNK_HEADER.unpack_from(data, offset)
        body = offset + _CHUNK_HEADER.size
        if chunk_id == b"data":
            return None
        if chunk_id == b"fmt ":
            if size < _FMT_FIELDS.size or body + _FMT_FIELDS.size > len(data):
                raise _Rejected("is not a valid WAV file.")
            tag, channels, rate, _, _, bits = _FMT_FIELDS.unpack_from(data, body)
            return int(tag), int(channels), int(rate), int(bits)
        offset = body + size + (size & 1)
    return None


def _clean_wav(data: bytes) -> bytes:
    """Check the clip and return it rebuilt as a bare PCM WAV with the same frames."""
    if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise _Rejected("is not a WAV file.")
    fmt = _fmt_fields(data)
    if fmt is None:
        raise _Rejected("is not a valid WAV file.")
    tag, channels, rate, bits = fmt
    if tag != _PCM_TAG or bits not in _PCM_BIT_DEPTHS:
        raise _Rejected("is not uncompressed PCM audio.")
    if channels == 0 or rate == 0:
        raise _Rejected("is not a valid WAV file.")

    try:
        with wave.open(io.BytesIO(data), "rb") as reader:
            width = reader.getsampwidth()
            frames = reader.getnframes()
            if (
                reader.getnchannels() != channels
                or reader.getframerate() != rate
                or width * 8 != bits
            ):
                raise _Rejected("is not a valid WAV file.")
            # Integer frame counts. Both limits are inclusive.
            if frames < MIN_CLIP_SECONDS * rate:
                raise _Rejected(f"is shorter than {MIN_CLIP_SECONDS} seconds.")
            if frames > MAX_CLIP_SECONDS * rate:
                raise _Rejected(f"is longer than {MAX_CLIP_SECONDS} seconds.")
            frame_size = channels * width
            # The header claims more audio than the file holds. Nothing is read from header sizes.
            if frames * frame_size > len(data):
                raise _Rejected("is truncated.")
            pcm = reader.readframes(frames)
    except (wave.Error, EOFError, struct.error):
        raise _Rejected("is not a valid WAV file.") from None
    if len(pcm) != frames * frame_size:
        raise _Rejected("is truncated.")

    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        36 + len(pcm),
        b"WAVE",
        b"fmt ",
        16,
        _PCM_TAG,
        channels,
        rate,
        rate * frame_size,
        frame_size,
        bits,
        b"data",
        len(pcm),
    )
    return header + pcm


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
