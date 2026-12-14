import io
import os
import struct
import wave
from collections.abc import Callable
from pathlib import Path
from typing import Any, BinaryIO, Self
from unittest.mock import patch

import pytest
from conftest import make_wav, wav_bytes, wav_chunk

from moxtral.dedupe import request_fingerprint
from moxtral.errors import InputError
from moxtral.models import (
    InputSource,
    SourceKind,
    SpeakerReference,
    transcription_request_factory,
    transcription_request_metadata,
)
from moxtral.speakers import read_speakers

MAX_CLIP = 8 * 1024 * 1024


def _fail(values: tuple[str, ...]) -> InputError:
    with pytest.raises(InputError) as error:
        read_speakers(values)
    return error.value


def _assert_safe(error: InputError, *private: str, position: int | None = None) -> None:
    text = str(error)
    assert text.startswith("--speaker")
    if position is not None:
        assert text.startswith(f"--speaker {position}: ")
    for value in private:
        assert not value or value not in text
    assert "b'" not in text
    assert "\\x" not in text
    assert "Traceback" not in text
    assert error.__cause__ is None
    assert error.__suppress_context__ or error.__context__ is None


def _parse_wav(data: bytes) -> tuple[tuple[int, int, int], bytes]:
    with wave.open(io.BytesIO(data), "rb") as reader:
        params = (reader.getnchannels(), reader.getsampwidth(), reader.getframerate())
        return params, reader.readframes(reader.getnframes())


# --- count and values ---------------------------------------------------------


def test_no_references_read_nothing() -> None:
    assert read_speakers(()) == ()


@pytest.mark.parametrize("count", [1, 8])
def test_one_to_eight_references_are_read_in_order(tmp_path: Path, count: int) -> None:
    values = []
    for number in range(count):
        make_wav(tmp_path, f"{number}.wav", fill=number)
        values.append(f"Name {number}={tmp_path / f'{number}.wav'}")

    references = read_speakers(tuple(values))

    assert [reference.name for reference in references] == [f"Name {n}" for n in range(count)]
    assert all(isinstance(reference, SpeakerReference) for reference in references)


def test_nine_references_are_rejected_before_any_file_is_touched() -> None:
    values = tuple(f"N{number}=/missing/{number}.wav" for number in range(9))

    error = _fail(values)

    assert str(error) == "--speaker accepts at most 8 references."


def test_names_are_validated_before_any_file_is_read(tmp_path: Path) -> None:
    values = (f"A={tmp_path / 'one.wav'}", f"B={tmp_path / 'two.wav'}", "bad\nname=x.wav")

    with patch.object(Path, "open", side_effect=AssertionError("file read")):
        error = _fail(values)

    _assert_safe(error, "bad", position=3)


@pytest.mark.parametrize(
    "value",
    [
        pytest.param("=a.wav", id="noname"),
        pytest.param("   =a.wav", id="blank"),
        pytest.param("a.wav", id="noeq"),
        pytest.param("Alice", id="noeq2"),
        pytest.param("", id="empty"),
        pytest.param("Alice=", id="nopath"),
        pytest.param("Al\x00ice=a.wav", id="nul"),
        pytest.param("Al\tice=a.wav", id="tab"),
        pytest.param("Alice\n=a.wav", id="lf"),
        pytest.param("Al\rice=a.wav", id="cr"),
        pytest.param("Al\x1bice=a.wav", id="esc"),
        pytest.param("Al\x7fice=a.wav", id="del"),
        pytest.param("Al\x85ice=a.wav", id="nel"),
        pytest.param("Al\u2028ice=a.wav", id="ls"),
        pytest.param("Al\u2029ice=a.wav", id="ps"),
        pytest.param("Al\udc80ice=a.wav", id="surr"),
        pytest.param("speaker_0=a.wav", id="gen0"),
        pytest.param("speaker_12=a.wav", id="gen12"),
        pytest.param(" speaker_3 =a.wav", id="gen3"),
    ],
)
def test_bad_names_fail_safely(value: str) -> None:
    error = _fail(("Okay=ok.wav", value))

    _assert_safe(error, value.partition("=")[0].strip(), position=2)


def test_duplicate_names_are_rejected_by_position() -> None:
    error = _fail(("Alice=a.wav", "Bob=b.wav", "Alice=c.wav"))

    _assert_safe(error, "Alice", position=3)
    assert "--speaker 1" in str(error)


def test_names_are_trimmed_before_the_duplicate_check() -> None:
    error = _fail(("Alice=a.wav", "  Alice  =b.wav"))

    _assert_safe(error, "Alice", position=2)


def test_names_compare_case_sensitively_and_keep_unicode(tmp_path: Path) -> None:
    for name in ("a.wav", "b.wav", "c.wav"):
        make_wav(tmp_path, name)

    references = read_speakers(
        (
            f"Alice={tmp_path / 'a.wav'}",
            f"alice={tmp_path / 'b.wav'}",
            f"  Zoë 李 O'Brien  ={tmp_path / 'c.wav'}",
        )
    )

    assert [reference.name for reference in references] == ["Alice", "alice", "Zoë 李 O'Brien"]


@pytest.mark.parametrize("name", ["speaker_", "speaker_a", "Speaker_1", "my_speaker_1", "speaker1"])
def test_names_that_only_resemble_generic_labels_are_kept(tmp_path: Path, name: str) -> None:
    path = make_wav(tmp_path)

    assert read_speakers((f"{name}={path}",))[0].name == name


def test_the_name_ends_at_the_first_equals_sign(tmp_path: Path) -> None:
    folder = tmp_path / "a=b"
    folder.mkdir()
    path = make_wav(folder, "c=d.wav")

    references = read_speakers((f"Alice={path}",))

    assert references[0].name == "Alice"


def test_path_whitespace_is_preserved(tmp_path: Path) -> None:
    folder = tmp_path / "my folder"
    folder.mkdir()
    path = make_wav(folder, "x y.wav")

    assert read_speakers((f"A={path}",))[0].wav == wav_bytes()


@pytest.mark.skipif(os.name == "nt", reason="Windows drops leading spaces in file names")
def test_a_leading_space_in_the_file_name_is_not_trimmed(tmp_path: Path) -> None:
    make_wav(tmp_path, " lead.wav")

    assert read_speakers((f"A={tmp_path / ' lead.wav'}",))

    error = _fail((f"A={tmp_path}{os.sep}lead.wav",))
    assert "does not exist" in str(error)


def test_a_leading_tilde_is_expanded(tmp_path: Path) -> None:
    make_wav(tmp_path, "home.wav")

    assert read_speakers(("A=~/home.wav",))[0].wav == wav_bytes()


@pytest.mark.parametrize(
    "path",
    [
        pytest.param("http://example.test/a.wav", id="http"),
        pytest.param("HTTPS://example.test/a.wav?sig=SECRET", id="https"),
        pytest.param("ftp://example.test/a.wav", id="ftp"),
        pytest.param("file:///tmp/a.wav", id="file"),
        pytest.param("s3://bucket/a.wav", id="s3"),
        pytest.param("data:audio/wav;base64,AAAA", id="data"),
        pytest.param("http://[::1", id="bad"),
    ],
)
def test_url_and_scheme_paths_are_rejected_without_echo(path: str) -> None:
    error = _fail(("Okay=ok.wav", f"Alice={path}"))

    _assert_safe(error, path, "SECRET", "example", "Alice", position=2)
    assert "local" in str(error)


@pytest.mark.parametrize("path", [r"Z:\nowhere\a.wav", "Z:/nowhere/a.wav"])
def test_windows_drive_paths_count_as_local(path: str) -> None:
    error = _fail((f"A={path}",))

    assert str(error) == "--speaker 1: file does not exist."


# --- file problems ------------------------------------------------------------


def test_missing_file(tmp_path: Path) -> None:
    error = _fail((f"Alice={tmp_path / 'nope.wav'}",))

    _assert_safe(error, str(tmp_path), "nope", "Alice", position=1)
    assert "does not exist" in str(error)


def test_a_file_below_a_regular_file_does_not_exist(tmp_path: Path) -> None:
    path = make_wav(tmp_path)

    assert "does not exist" in str(_fail((f"A={path / 'inner.wav'}",)))


def test_directory(tmp_path: Path) -> None:
    error = _fail((f"Alice={tmp_path}",))

    _assert_safe(error, str(tmp_path), position=1)
    assert "regular file" in str(error)


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs named pipes")
def test_a_named_pipe_is_rejected_without_blocking(tmp_path: Path) -> None:
    pipe = tmp_path / "pipe.wav"
    os.mkfifo(pipe)

    assert "regular file" in str(_fail((f"A={pipe}",)))


def test_unreadable_file(tmp_path: Path) -> None:
    path = make_wav(tmp_path)

    with patch.object(Path, "open", side_effect=PermissionError("denied by policy")):
        error = _fail((f"Alice={path}",))

    _assert_safe(error, str(tmp_path), "denied", "ref.wav", position=1)
    assert "could not be read" in str(error)


def test_a_file_that_vanishes_after_the_stat_is_a_read_failure(tmp_path: Path) -> None:
    path = make_wav(tmp_path)

    with patch.object(Path, "open", side_effect=FileNotFoundError("gone")):
        error = _fail((f"A={path}",))

    _assert_safe(error, str(tmp_path), "gone", position=1)


def test_oversized_file_is_rejected_from_its_size_alone(tmp_path: Path) -> None:
    path = tmp_path / "big.wav"
    with path.open("wb") as handle:
        handle.truncate(MAX_CLIP + 1)

    with patch.object(Path, "open", side_effect=AssertionError("read")):
        error = _fail((f"A={path}",))

    _assert_safe(error, str(tmp_path), position=1)
    assert "8 MiB" in str(error)


class _SpyHandle:
    def __init__(self, handle: BinaryIO, reads: list[int]) -> None:
        self._handle = handle
        self._reads = reads

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self._handle.close()

    def fileno(self) -> int:
        return self._handle.fileno()

    def read(self, size: int = -1) -> bytes:
        self._reads.append(size)
        return self._handle.read(size)


def test_reads_are_bounded_at_the_limit_plus_one_byte(tmp_path: Path) -> None:
    path = make_wav(tmp_path)
    real_open = Path.open
    reads: list[int] = []

    def spy(self: Path, *args: Any, **kwargs: Any) -> _SpyHandle:
        return _SpyHandle(real_open(self, *args, **kwargs), reads)

    with patch.object(Path, "open", spy):
        read_speakers((f"A={path}",))

    assert reads == [MAX_CLIP + 1]


def test_a_file_that_grows_past_the_limit_is_still_rejected(tmp_path: Path) -> None:
    path = make_wav(tmp_path)
    real_open = Path.open

    class Grown(_SpyHandle):
        def read(self, size: int = -1) -> bytes:
            super().read(size)
            return b"x" * size

    def grown(self: Path, *args: Any, **kwargs: Any) -> Grown:
        return Grown(real_open(self, *args, **kwargs), [])

    with patch.object(Path, "open", grown):
        error = _fail((f"A={path}",))

    assert "8 MiB" in str(error)


def test_the_limit_itself_is_not_a_size_error(tmp_path: Path) -> None:
    path = tmp_path / "edge.wav"
    path.write_bytes(b"x" * MAX_CLIP)

    assert "not a WAV" in str(_fail((f"A={path}",)))


# --- WAV content --------------------------------------------------------------


def _bad(data: bytes, tmp_path: Path) -> InputError:
    ok = make_wav(tmp_path, "ok.wav")
    bad = tmp_path / "bad.wav"
    bad.write_bytes(data)
    return _fail((f"Okay={ok}", f"Alice={bad}"))


def _riff(*chunks: bytes) -> bytes:
    body = b"WAVE" + b"".join(chunks)
    return b"RIFF" + len(body).to_bytes(4, "little") + body


def _with_field(offset: int, value: int, size: int = 4) -> bytes:
    data = wav_bytes()
    return data[:offset] + value.to_bytes(size, "little") + data[offset + size :]


_FMT = wav_chunk(b"fmt ", struct.pack("<HHIIHH", 1, 1, 8_000, 16_000, 2, 16))


def _extensible_wav(
    *,
    extension_size: int = 22,
    valid_bits: int = 24,
    subtype: int = 1,
    alignment: int = 3,
    guid_tail: int = 0x71,
    trim: int = 0,
) -> bytes:
    fmt = struct.pack("<HHIIHH", 0xFFFE, 1, 8_000, 24_000, alignment, 24)
    guid = struct.pack("<I", subtype) + bytes.fromhex("00001000800000aa00389b") + bytes([guid_tail])
    extension = struct.pack("<HHI", extension_size, valid_bits, 4) + guid
    return _riff(
        wav_chunk(b"JUNK", b"odd"),
        wav_chunk(b"fmt ", fmt + extension[: len(extension) - trim]),
        wav_chunk(b"data", b"\x10" * 72_000),
        wav_chunk(b"LIST", b"INFOprivate"),
    )


@pytest.mark.parametrize("valid_bits", [24, 20])
def test_extensible_pcm_matches_plain_pcm(tmp_path: Path, valid_bits: int) -> None:
    path = tmp_path / "extended.wav"
    path.write_bytes(_extensible_wav(valid_bits=valid_bits))
    plain = make_wav(tmp_path, width=3, fill=16)
    source = InputSource(kind=SourceKind.FILE, value=str(plain), filename=plain.name, path=plain)

    def fingerprint(clip: Path) -> str:
        references = read_speakers((f"A={clip}",))
        assert references[0].wav == plain.read_bytes()
        request = transcription_request_factory(
            model="voxtral-mini-transcribe-3", speaker_references=references
        )(source)
        return request_fingerprint(transcription_request_metadata(request))

    assert fingerprint(path) == fingerprint(plain)


_LAYOUT_PCM = bytes(range(256)) * 375  # 3 seconds of 16-bit stereo at 8 kHz


def _layout_wav(
    mask: int,
    channels: int = 2,
    pcm: bytes = _LAYOUT_PCM,
    *,
    bits: int = 16,
    valid_bits: int = 16,
) -> bytes:
    alignment = channels * bits // 8
    fmt = struct.pack("<HHIIHH", 0xFFFE, channels, 8_000, 8_000 * alignment, alignment, bits)
    guid = struct.pack("<I", 1) + bytes.fromhex("00001000800000aa00389b71")
    return _riff(
        wav_chunk(b"JUNK", b"odd"),
        wav_chunk(b"fmt ", fmt + struct.pack("<HHI", 22, valid_bits, mask) + guid),
        wav_chunk(b"data", pcm),
        wav_chunk(b"LIST", b"INFOprivate"),
    )


def _chunks(data: bytes) -> dict[bytes, bytes]:
    found: dict[bytes, bytes] = {}
    offset = 12
    while offset < len(data):
        chunk_id, size = struct.unpack_from("<4sI", data, offset)
        found[chunk_id] = data[offset + 8 : offset + 8 + size]
        offset += 8 + size + (size & 1)
    return found


def _upload(tmp_path: Path, data: bytes) -> tuple[bytes, str]:
    clip = tmp_path / "clip.wav"
    clip.write_bytes(data)
    source = InputSource(kind=SourceKind.FILE, value=str(clip), filename=clip.name, path=clip)
    references = read_speakers((f"A={clip}",))
    request = transcription_request_factory(
        model="voxtral-mini-transcribe-3", speaker_references=references
    )(source)
    return references[0].wav, request_fingerprint(transcription_request_metadata(request))


def _plain_wav(pcm: bytes, channels: int) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as writer:
        writer.setparams((channels, 2, 8_000, len(pcm) // (2 * channels), "NONE", "not compressed"))
        writer.writeframes(pcm)
    return buffer.getvalue()


def test_nondefault_channel_layouts_stay_distinct(tmp_path: Path) -> None:
    pcm = _LAYOUT_PCM[:96_000]
    uploads = {mask: _upload(tmp_path, _layout_wav(mask, pcm=pcm)) for mask in (0x3, 0xC, 0x30)}
    for mask in (0xC, 0x30):
        upload, _ = uploads[mask]
        chunks = _chunks(upload)
        assert list(chunks) == [b"fmt ", b"data"]
        assert chunks[b"data"] == pcm
        assert struct.unpack_from("<HHI", chunks[b"fmt "], 16)[2] == mask
        assert _upload(tmp_path, upload) == uploads[mask]
    assert uploads[0xC][0] != uploads[0x30][0]
    assert uploads[0xC][1] != uploads[0x30][1]
    assert uploads[0xC][1] != uploads[0x3][1]


@pytest.mark.parametrize(("bits", "valid_bits"), [(16, 12), (24, 20)])
def test_nondefault_channel_layouts_keep_the_valid_bits(
    tmp_path: Path, bits: int, valid_bits: int
) -> None:
    pcm = (_LAYOUT_PCM * 2)[: 24_000 * 2 * bits // 8]
    uploads = {
        (mask, valid): _upload(tmp_path, _layout_wav(mask, pcm=pcm, bits=bits, valid_bits=valid))
        for mask in (0xC, 0x30)
        for valid in (valid_bits, bits)
    }
    for (mask, valid), (upload, _) in uploads.items():
        chunks = _chunks(upload)
        assert list(chunks) == [b"fmt ", b"data"]
        assert chunks[b"data"] == pcm
        assert struct.unpack_from("<HHIIHH", chunks[b"fmt "]) == (
            0xFFFE, 2, 8_000, 8_000 * 2 * bits // 8, 2 * bits // 8, bits
        )  # fmt: skip
        assert struct.unpack_from("<HHI", chunks[b"fmt "], 16) == (22, valid, mask)
        assert _upload(tmp_path, upload) == uploads[(mask, valid)]
    assert len({digest for _, digest in uploads.values()}) == len(uploads)


@pytest.mark.parametrize(
    ("mask", "channels"),
    [
        pytest.param(0, 2, id="stereo-0"),
        pytest.param(0x3, 2, id="stereo-lr"),
        pytest.param(0, 1, id="mono-0"),
        pytest.param(0x4, 1, id="mono-center"),
    ],
)
def test_default_channel_layouts_become_plain_pcm(tmp_path: Path, mask: int, channels: int) -> None:
    pcm = _LAYOUT_PCM[: 48_000 * channels]
    plain = _plain_wav(pcm, channels)
    upload, fingerprint = _upload(tmp_path, _layout_wav(mask, channels, pcm))
    assert upload == plain
    assert fingerprint == _upload(tmp_path, plain)[1]


@pytest.mark.parametrize(
    "fields",
    [
        pytest.param({"extension_size": 21}, id="small"),
        pytest.param({"extension_size": 23}, id="large"),
        pytest.param({"trim": 1}, id="cut"),
        pytest.param({"valid_bits": 0}, id="zero"),
        pytest.param({"valid_bits": 25}, id="wide"),
        pytest.param({"subtype": 3}, id="float"),
        pytest.param({"guid_tail": 0}, id="guid"),
        pytest.param({"alignment": 2}, id="align"),
    ],
)
def test_bad_extensible_wav_fails_safely(tmp_path: Path, fields: dict[str, int]) -> None:
    error = _bad(_extensible_wav(**fields), tmp_path)
    _assert_safe(error, str(tmp_path), "bad.wav", "Alice", "private", position=2)


_BAD: list[Any] = [
    pytest.param(lambda: b"", "empty", id="empty"),
    pytest.param(lambda: b"plain text, no audio", "not a WAV", id="text"),
    pytest.param(lambda: b"ID3\x04\x00\x00" + bytes(200), "not a WAV", id="mp3"),
    pytest.param(lambda: b"fLaC" + bytes(200), "not a WAV", id="flac"),
    pytest.param(lambda: b"OggS" + bytes(200), "not a WAV", id="ogg"),
    pytest.param(lambda: b"RIFF", "not a WAV", id="short"),
    pytest.param(lambda: b"RIFF\x04\x00\x00\x00WAVE", "not a valid WAV", id="hdr"),
    pytest.param(lambda: wav_bytes().replace(b"RIFF", b"RIFX", 1), "not a WAV", id="rifx"),
    pytest.param(lambda: wav_bytes().replace(b"WAVE", b"AVI ", 1), "not a WAV", id="avi"),
    pytest.param(lambda: _riff(wav_chunk(b"data", bytes(100))), "not a valid WAV", id="nofmt"),
    pytest.param(lambda: _riff(_FMT), "not a valid WAV", id="nodata"),
    pytest.param(
        lambda: _riff(wav_chunk(b"data", bytes(100)), _FMT), "not a valid WAV", id="datafirst"
    ),
    pytest.param(
        lambda: _riff(wav_chunk(b"fmt ", bytes(8)), wav_chunk(b"data", bytes(100))),
        "not a valid WAV",
        id="shortfmt",
    ),
    pytest.param(lambda: wav_bytes(tag=3, width=4), "uncompressed PCM", id="float"),
    pytest.param(lambda: wav_bytes(tag=6, width=1), "uncompressed PCM", id="alaw"),
    pytest.param(lambda: wav_bytes(tag=0x55), "uncompressed PCM", id="mpeg"),
    pytest.param(lambda: wav_bytes(tag=0xFFFE), "uncompressed PCM", id="ext"),
    pytest.param(lambda: wav_bytes(bits=12), "uncompressed PCM", id="bits12"),
    pytest.param(lambda: wav_bytes(width=8, bits=64), "uncompressed PCM", id="bits64"),
    pytest.param(lambda: wav_bytes(bits=0), "uncompressed PCM", id="bits0"),
    pytest.param(lambda: wav_bytes(channels=0), "not a valid WAV", id="ch0"),
    pytest.param(lambda: wav_bytes(rate=0), "not a valid WAV", id="rate0"),
    pytest.param(lambda: wav_bytes(frames=0), "shorter than 3 seconds", id="nodur"),
    pytest.param(lambda: wav_bytes(23_999), "shorter than 3 seconds", id="s3m1"),
    pytest.param(lambda: wav_bytes(120_001), "longer than 15 seconds", id="s15p1"),
    pytest.param(lambda: wav_bytes(24_002, rate=8_001), "shorter than 3 seconds", id="r8001"),
    pytest.param(lambda: wav_bytes(trim=20_000), "truncated", id="cut"),
    pytest.param(lambda: wav_bytes(trim=2), "truncated", id="cut1"),
    pytest.param(lambda: wav_bytes(data_size=24_001 * 2), "truncated", id="claim1"),
    pytest.param(lambda: wav_bytes(trim=48_004), "truncated", id="nohdr"),
    pytest.param(lambda: wav_bytes(data_size=0xFFFFFFFF), "truncated", id="huge"),
    pytest.param(lambda: wav_bytes(100, data_size=48_000), "truncated", id="claim3"),
    pytest.param(lambda: wav_bytes(3, rate=1, channels=32_768), "not a valid WAV", id="wide"),
    pytest.param(lambda: _with_field(32, 1, 2), "not a valid WAV", id="align"),
    pytest.param(lambda: _with_field(28, 8_000), "not a valid WAV", id="byterate"),
    pytest.param(lambda: _with_field(16, 100_000), "truncated", id="fmtend"),
    pytest.param(lambda: _with_field(4, 48_038), "truncated", id="riffbig"),
    pytest.param(lambda: wav_bytes() + b"xx", "not a valid WAV", id="riffsmall"),
    pytest.param(lambda: wav_bytes(after=(b"junk",)), "truncated", id="tail"),
    pytest.param(lambda: wav_bytes(after=(b"JUNK" + b"\\xff" * 4,)), "truncated", id="tagend"),
    pytest.param(lambda: wav_bytes(before=(_FMT,)), "not a valid WAV", id="twofmt"),
    pytest.param(
        lambda: wav_bytes(after=(wav_chunk(b"data", b"xx"),)), "not a valid WAV", id="twodata"
    ),
    pytest.param(
        lambda: _riff(_FMT, wav_chunk(b"data", bytes(48_001))), "not a valid WAV", id="partial"
    ),
]


@pytest.mark.parametrize(("build", "message"), _BAD)
def test_unusable_clips_fail_safely(
    tmp_path: Path, build: Callable[[], bytes], message: str
) -> None:
    error = _bad(build(), tmp_path)

    _assert_safe(error, str(tmp_path), "bad.wav", "Alice", "ok.wav", position=2)
    assert message in str(error)


@pytest.mark.parametrize(
    ("frames", "rate", "channels", "width"),
    [
        pytest.param(24_000, 8_000, 1, 2, id="min"),
        pytest.param(120_000, 8_000, 1, 2, id="max"),
        pytest.param(132_300, 44_100, 2, 1, id="c44"),
        pytest.param(661_500, 44_100, 1, 1, id="m44"),
        pytest.param(24_001, 8_000, 1, 3, id="p1"),
        pytest.param(119_999, 8_000, 1, 4, id="m1"),
        pytest.param(33, 11, 1, 1, id="tiny"),
        pytest.param(165, 11, 1, 1, id="tinymax"),
    ],
)
def test_three_and_fifteen_seconds_are_inclusive(
    tmp_path: Path, frames: int, rate: int, channels: int, width: int
) -> None:
    path = make_wav(tmp_path, frames=frames, rate=rate, channels=channels, width=width, fill=7)

    reference = read_speakers((f"A={path}",))[0]

    params, pcm = _parse_wav(reference.wav)
    assert params == (channels, width, rate)
    assert pcm == bytes([7]) * (frames * channels * width)


@pytest.mark.parametrize(
    ("frames", "rate", "message"),
    [
        pytest.param(131_999, 44_100, "shorter", id="lo"),
        pytest.param(661_501, 44_100, "longer", id="hi"),
        pytest.param(32, 11, "shorter", id="tlo"),
        pytest.param(166, 11, "longer", id="thi"),
    ],
)
def test_one_frame_outside_each_boundary_is_rejected(
    tmp_path: Path, frames: int, rate: int, message: str
) -> None:
    path = make_wav(tmp_path, frames=frames, rate=rate, width=1)

    assert message in str(_fail((f"A={path}",)))


def test_the_clip_is_rebuilt_without_extra_chunks(tmp_path: Path) -> None:
    clean = wav_bytes(fill=5)
    noisy = wav_bytes(
        fill=5,
        before=(wav_chunk(b"LIST", b"INFOISFT" + b"tagged"), wav_chunk(b"junk", b"odd")),
        after=(wav_chunk(b"id3 ", b"title"),),
    )
    (tmp_path / "clean.wav").write_bytes(clean)
    (tmp_path / "noisy.wav").write_bytes(noisy)

    one = read_speakers((f"A={tmp_path / 'clean.wav'}",))[0].wav
    two = read_speakers((f"A={tmp_path / 'noisy.wav'}",))[0].wav

    assert one == two
    assert len(one) == 44 + 24_000 * 2
    assert one[:4] == b"RIFF"
    assert one[8:16] == b"WAVEfmt "
    assert one[36:40] == b"data"
    assert b"LIST" not in one
    assert b"tagged" not in one
    assert _parse_wav(one) == ((1, 2, 8_000), bytes([5]) * 48_000)


def test_the_clip_does_not_depend_on_the_file_name_or_tags(tmp_path: Path) -> None:
    make_wav(tmp_path, "first.wav", fill=1, before=(wav_chunk(b"LIST", b"INFOone!"),))
    make_wav(tmp_path, "renamed.wav", fill=1, before=(wav_chunk(b"LIST", b"INFOtwo!"),))

    first = read_speakers((f"A={tmp_path / 'first.wav'}",))
    renamed = read_speakers((f"A={tmp_path / 'renamed.wav'}",))

    assert first == renamed


def test_unpadded_odd_pcm_from_wave_keeps_every_frame(tmp_path: Path) -> None:
    path = tmp_path / "odd.wav"
    pcm = b"\x80" * 24_000 + b"\x81"
    with wave.open(str(path), "wb") as writer:
        writer.setparams((1, 1, 8_000, 0, "NONE", "not compressed"))
        writer.writeframes(pcm)

    reference = read_speakers((f"A={path}",))[0]

    assert _parse_wav(reference.wav) == ((1, 1, 8_000), pcm)


def test_references_hide_the_name_and_the_clip_from_every_representation(
    tmp_path: Path,
) -> None:
    reference = read_speakers((f"Zoë={make_wav(tmp_path)}",))[0]

    for text in (repr(reference), str(reference), f"{reference!r}", repr((reference,))):
        assert "Zo" not in text
        assert "RIFF" not in text
        assert "\\x" not in text
        assert "name" not in text
        assert "wav" not in text


def test_first_failure_wins_and_names_its_position(tmp_path: Path) -> None:
    good = make_wav(tmp_path, "good.wav")
    bad = tmp_path / "bad.wav"
    bad.write_bytes(b"nope")
    worse = tmp_path / "worse.wav"
    worse.write_bytes(b"")

    error = _fail((f"A={good}", f"B={bad}", f"C={worse}"))

    _assert_safe(error, position=2)
