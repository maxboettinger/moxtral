from __future__ import annotations

import errno
import hashlib
import json
import os
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from moxtral.dedupe import (
    DedupeIndex,
    DedupeMatch,
    content_key,
    request_fingerprint,
)
from moxtral.errors import InputError
from moxtral.models import (
    InputSource,
    JSONMapping,
    JSONValue,
    Operation,
    SavedResult,
    SourceKind,
    SpeakerReference,
    TranscriptionRequest,
    ocr_request_factory,
    ocr_request_metadata,
    transcription_request_factory,
    transcription_request_metadata,
)


@dataclass
class FakeClock:
    """A settable clock double, injected wherever `DedupeIndex` needs `now()`."""

    now: datetime

    def __call__(self) -> datetime:
        return self.now


def make_file_source(path: Path, *, filename: str | None = None) -> InputSource:
    return InputSource(
        kind=SourceKind.FILE,
        value=str(path),
        filename=filename if filename is not None else path.name,
        path=path,
    )


def _utf16_escapes(text: object) -> list[str]:
    """Spell every UTF-16 unit of `text` as a JSON `\\uXXXX` escape."""
    encoded = str(text).encode("utf-16-be")
    return [f"\\u{encoded[i : i + 2].hex()}" for i in range(0, len(encoded), 2)]


def make_url_source(value: str) -> InputSource:
    return InputSource(kind=SourceKind.URL, value=value, filename="remote")


# --- content_key ------------------------------------------------------------


def test_content_key_hashes_local_file_bytes_with_sha256_prefix(tmp_path: Path) -> None:
    path = tmp_path / "a.pdf"
    path.write_bytes(b"hello world")

    expected = f"sha256:{hashlib.sha256(b'hello world').hexdigest()}"
    assert content_key(make_file_source(path)) == expected


def test_content_key_uses_url_prefix_with_the_raw_value() -> None:
    source = make_url_source("https://example.test/files/a.pdf?token=1")
    assert content_key(source) == "url:https://example.test/files/a.pdf?token=1"


def test_content_key_hashes_only_a_url_that_contains_a_known_secret() -> None:
    secrets = ("fake-key",)
    plain = make_url_source("https://example.test/a.pdf?token=1")
    first = make_url_source("https://example.test/a.pdf?token=fake-key")
    second = make_url_source("https://example.test/b.pdf?token=fake-key")

    assert content_key(plain, secrets) == content_key(plain)
    # The index keeps this value, so it must never change.
    assert content_key(first, secrets) == (
        f"url-sha256:{hashlib.sha256(first.value.encode()).hexdigest()}"
    )
    assert content_key(first, secrets) == content_key(first, ("other-key", *secrets))
    assert content_key(first, secrets) != content_key(second, secrets)


def test_content_key_ignores_filename_for_identical_bytes(tmp_path: Path) -> None:
    first = tmp_path / "first.pdf"
    second = tmp_path / "renamed-copy.pdf"
    first.write_bytes(b"identical payload")
    second.write_bytes(b"identical payload")

    assert content_key(make_file_source(first)) == content_key(make_file_source(second))


def test_content_key_differs_for_different_bytes_with_the_same_name(
    tmp_path: Path,
) -> None:
    first_dir = tmp_path / "a"
    second_dir = tmp_path / "b"
    first_dir.mkdir()
    second_dir.mkdir()
    first = first_dir / "same.pdf"
    second = second_dir / "same.pdf"
    first.write_bytes(b"payload one")
    second.write_bytes(b"payload two")

    assert content_key(make_file_source(first)) != content_key(make_file_source(second))


def test_content_key_falls_back_to_the_value_path_when_path_is_unset(
    tmp_path: Path,
) -> None:
    path = tmp_path / "fallback.pdf"
    path.write_bytes(b"fallback bytes")
    without_path = InputSource(kind=SourceKind.FILE, value=str(path), filename="fallback.pdf")

    assert content_key(without_path) == content_key(make_file_source(path))


def test_content_key_raises_input_error_for_an_unreadable_file(tmp_path: Path) -> None:
    missing = tmp_path / "missing.pdf"
    with pytest.raises(InputError, match="could not be hashed") as error:
        content_key(make_file_source(missing))

    assert str(error.value) == f"source could not be hashed: {os.strerror(errno.ENOENT)}"


# --- request_fingerprint -----------------------------------------------------


def test_request_fingerprint_ignores_timeout_ms() -> None:
    base: dict[str, JSONValue] = {"model": "m", "language": "en", "timeout_ms": 1000}
    other_timeout = {**base, "timeout_ms": 999_999}

    assert request_fingerprint(base) == request_fingerprint(other_timeout)


def test_request_fingerprint_is_independent_of_key_order() -> None:
    a: dict[str, JSONValue] = {"model": "m", "language": "en", "diarize": False}
    b: dict[str, JSONValue] = {"diarize": False, "language": "en", "model": "m"}

    assert request_fingerprint(a) == request_fingerprint(b)


@pytest.mark.parametrize(
    "overrides",
    [
        {"model": "different-model"},
        {"diarize": True},
        {"language": "de"},
        {"pages": "0-2"},
        {"table_format": "html"},
    ],
    ids=["model", "diarize", "language", "pages", "table_format"],
)
def test_request_fingerprint_changes_when_request_metadata_changes(
    overrides: dict[str, JSONValue],
) -> None:
    base: dict[str, JSONValue] = {
        "model": "voxtral-mini-latest",
        "language": "en",
        "diarize": False,
        "pages": None,
        "table_format": None,
        "timeout_ms": 300_000,
    }
    changed = {**base, **overrides}

    assert request_fingerprint(base) != request_fingerprint(changed)


def test_request_fingerprint_sorts_timestamps_so_flag_order_does_not_matter() -> None:
    forward: dict[str, JSONValue] = {"model": "m", "timestamps": ["word", "segment"]}
    reverse: dict[str, JSONValue] = {"model": "m", "timestamps": ["segment", "word"]}

    assert request_fingerprint(forward) == request_fingerprint(reverse)


def test_request_fingerprint_changes_when_timestamps_granularity_differs() -> None:
    word_only: dict[str, JSONValue] = {"model": "m", "timestamps": ["word"]}
    both: dict[str, JSONValue] = {"model": "m", "timestamps": ["word", "segment"]}

    assert request_fingerprint(word_only) != request_fingerprint(both)


def test_fingerprint_matches_entries_written_before_retries_existed() -> None:
    legacy = {"model": "m", "pages": None}  # metadata shape from mistral-cli <= 0.2.0
    current = {"model": "m", "pages": None, "retries": 3, "timeout_ms": 300_000}

    assert request_fingerprint(legacy) == request_fingerprint(current)


def test_fingerprint_canonicalization_is_frozen() -> None:
    """Guards the on-disk index format: this hash must never change."""
    fingerprint = request_fingerprint({"model": "mistral-ocr-latest", "pages": None})

    assert fingerprint == "db2ef5ae92fdc3ebb908db68e2906daf0ddf9515c6ee18fb51618b6cce08106a"


# Computed outside moxtral from the canonical JSON of the legacy metadata keys.
_LEGACY_TRANSCRIPTION_FINGERPRINT = (
    "93d9fbb8f53706b8c447ead9b7bb35c018f9767a895ad18a065a4b0a3e0dad4e"
)
_SPEAKER_TRANSCRIPTION_FINGERPRINT = (
    "d8b672dccde03bdb08e20a5c2ed29fd8de426ad7384ed4dbd5ba16354ca0dabc"
)


def _diarized_request(*references: SpeakerReference) -> TranscriptionRequest:
    source = InputSource(kind=SourceKind.FILE, value="a.mp3", filename="a.mp3", path=Path("a.mp3"))
    return transcription_request_factory(
        model="voxtral-mini-transcribe-3", diarize=True, speaker_references=references
    )(source)


def test_requests_without_references_keep_their_fingerprint() -> None:
    metadata = transcription_request_metadata(_diarized_request())

    assert request_fingerprint(metadata) == _LEGACY_TRANSCRIPTION_FINGERPRINT


def test_the_speaker_digest_has_a_pinned_fingerprint() -> None:
    request = _diarized_request(
        SpeakerReference("Zoë", b"zoe-clip"), SpeakerReference("Alice", b"alice-clip")
    )

    fingerprint = request_fingerprint(transcription_request_metadata(request))

    assert fingerprint == _SPEAKER_TRANSCRIPTION_FINGERPRINT


def test_fingerprint_follows_samples_names_and_association_but_not_order() -> None:
    alice = SpeakerReference("Alice", b"alice-clip")
    zoe = SpeakerReference("Zoë", b"zoe-clip")

    def fingerprint(*references: SpeakerReference) -> str:
        return request_fingerprint(transcription_request_metadata(_diarized_request(*references)))

    base = fingerprint(alice, zoe)
    assert fingerprint(zoe, alice) == base
    assert fingerprint(SpeakerReference("Alice", b"alice-clip!"), zoe) != base
    assert (
        fingerprint(SpeakerReference("Zoë", b"alice-clip"), SpeakerReference("Alice", b"zoe-clip"))
        != base
    )
    assert fingerprint(SpeakerReference("Alicia", b"alice-clip"), zoe) != base
    assert fingerprint(alice) != base


# --- DedupeIndex.lookup / record ---------------------------------------------


def test_lookup_returns_none_when_the_index_file_does_not_exist(tmp_path: Path) -> None:
    index = DedupeIndex(tmp_path / "missing" / "index.ndjson")

    match = index.lookup(
        operation=Operation.OCR,
        content_key="sha256:anything",
        request_fingerprint="fingerprint",
        window_days=30.0,
        require_markdown=False,
        require_json=False,
    )

    assert match is None


def test_record_then_lookup_round_trips_saved_artifacts(tmp_path: Path) -> None:
    saved_at = datetime(2026, 7, 1, 12, 0, 0, tzinfo=UTC)
    index = DedupeIndex(tmp_path / "index.ndjson", clock=FakeClock(saved_at))
    source_path = tmp_path / "input.pdf"
    source_path.write_bytes(b"payload")
    markdown = tmp_path / "result.md"
    markdown.write_text("# hi", encoding="utf-8")
    json_path = tmp_path / "result.json"
    json_path.write_text("{}", encoding="utf-8")

    key = content_key(make_file_source(source_path))
    fingerprint = request_fingerprint({"model": "mistral-ocr-latest"})
    index.record(
        operation=Operation.OCR,
        content_key=key,
        request_fingerprint=fingerprint,
        source=make_file_source(source_path),
        model="mistral-ocr-latest",
        saved=SavedResult(markdown=markdown, json=json_path),
    )

    match = index.lookup(
        operation=Operation.OCR,
        content_key=key,
        request_fingerprint=fingerprint,
        window_days=30.0,
        require_markdown=True,
        require_json=True,
    )

    assert match == DedupeMatch(
        saved_at=saved_at,
        markdown=markdown.resolve(),
        json=json_path.resolve(),
        model="mistral-ocr-latest",
    )


def test_record_is_a_noop_when_no_artifact_was_saved(tmp_path: Path) -> None:
    index_path = tmp_path / "index.ndjson"
    index = DedupeIndex(index_path, clock=FakeClock(datetime(2026, 7, 1, tzinfo=UTC)))
    source_path = tmp_path / "input.pdf"
    source_path.write_bytes(b"payload")

    index.record(
        operation=Operation.OCR,
        content_key=content_key(make_file_source(source_path)),
        request_fingerprint=request_fingerprint({"model": "m"}),
        source=make_file_source(source_path),
        model="m",
        saved=SavedResult(markdown=None, json=None),
    )

    assert not index_path.exists()


@pytest.mark.parametrize(
    ("operation", "key_suffix", "fingerprint_suffix", "expect_match"),
    [
        pytest.param(Operation.TRANSCRIPTION, "", "", True, id="exact-identity-match"),
        pytest.param(Operation.OCR, "", "", False, id="different-operation"),
        pytest.param(Operation.TRANSCRIPTION, "-x", "", False, id="different-content-key"),
        pytest.param(Operation.TRANSCRIPTION, "", "-x", False, id="different-fingerprint"),
    ],
)
def test_lookup_requires_operation_content_key_and_fingerprint_to_all_match(
    tmp_path: Path,
    operation: Operation,
    key_suffix: str,
    fingerprint_suffix: str,
    expect_match: bool,
) -> None:
    index = DedupeIndex(
        tmp_path / "index.ndjson", clock=FakeClock(datetime(2026, 7, 1, tzinfo=UTC))
    )
    source_path = tmp_path / "input.mp3"
    source_path.write_bytes(b"payload")
    markdown = tmp_path / "result.md"
    markdown.write_text("hi", encoding="utf-8")
    key = content_key(make_file_source(source_path))
    fingerprint = request_fingerprint({"model": "voxtral-mini-latest"})
    index.record(
        operation=Operation.TRANSCRIPTION,
        content_key=key,
        request_fingerprint=fingerprint,
        source=make_file_source(source_path),
        model="voxtral-mini-latest",
        saved=SavedResult(markdown=markdown),
    )

    match = index.lookup(
        operation=operation,
        content_key=key + key_suffix,
        request_fingerprint=fingerprint + fingerprint_suffix,
        window_days=30.0,
        require_markdown=False,
        require_json=False,
    )

    assert (match is not None) is expect_match


def test_lookup_window_boundary_is_inclusive_of_the_exact_edge(tmp_path: Path) -> None:
    recorded_at = datetime(2026, 6, 1, tzinfo=UTC)
    clock = FakeClock(recorded_at)
    index = DedupeIndex(tmp_path / "index.ndjson", clock=clock)
    source_path = tmp_path / "input.pdf"
    source_path.write_bytes(b"payload")
    markdown = tmp_path / "result.md"
    markdown.write_text("hi", encoding="utf-8")
    key = content_key(make_file_source(source_path))
    fingerprint = request_fingerprint({"model": "m"})
    index.record(
        operation=Operation.OCR,
        content_key=key,
        request_fingerprint=fingerprint,
        source=make_file_source(source_path),
        model="m",
        saved=SavedResult(markdown=markdown),
    )

    def lookup_at(now: datetime) -> DedupeMatch | None:
        clock.now = now
        return index.lookup(
            operation=Operation.OCR,
            content_key=key,
            request_fingerprint=fingerprint,
            window_days=10.0,
            require_markdown=False,
            require_json=False,
        )

    assert lookup_at(recorded_at + timedelta(days=10)) is not None
    assert lookup_at(recorded_at + timedelta(days=10, seconds=1)) is None


def test_lookup_clamps_an_extreme_window_and_still_matches_a_fresh_entry(
    tmp_path: Path,
) -> None:
    recorded_at = datetime(2026, 6, 1, tzinfo=UTC)
    clock = FakeClock(recorded_at)
    index = DedupeIndex(tmp_path / "index.ndjson", clock=clock)
    source_path = tmp_path / "input.pdf"
    source_path.write_bytes(b"payload")
    markdown = tmp_path / "result.md"
    markdown.write_text("hi", encoding="utf-8")
    key = content_key(make_file_source(source_path))
    fingerprint = request_fingerprint({"model": "m"})
    index.record(
        operation=Operation.OCR,
        content_key=key,
        request_fingerprint=fingerprint,
        source=make_file_source(source_path),
        model="m",
        saved=SavedResult(markdown=markdown),
    )

    def lookup_with(window_days: float) -> DedupeMatch | None:
        return index.lookup(
            operation=Operation.OCR,
            content_key=key,
            request_fingerprint=fingerprint,
            window_days=window_days,
            require_markdown=False,
            require_json=False,
        )

    # Sanity check: once the entry is well outside a normal window it is
    # excluded -- this is what gives the huge-window assertion below teeth.
    clock.now = recorded_at + timedelta(days=40)
    assert lookup_with(30.0) is None

    # `--dedupe-window 1e12` must clamp instead of raising OverflowError out
    # of `timedelta(days=...)`, and should still find the (now 40-day-old)
    # entry -- i.e. behave like "almost forever" rather than crashing or
    # excluding everything.
    match = lookup_with(1e12)
    assert match is not None
    assert match.saved_at == recorded_at


def test_lookup_returns_the_most_recent_qualifying_entry(tmp_path: Path) -> None:
    clock = FakeClock(datetime(2026, 6, 1, tzinfo=UTC))
    index = DedupeIndex(tmp_path / "index.ndjson", clock=clock)
    source_path = tmp_path / "input.pdf"
    source_path.write_bytes(b"payload")
    key = content_key(make_file_source(source_path))
    fingerprint = request_fingerprint({"model": "m"})
    older_markdown = tmp_path / "older.md"
    older_markdown.write_text("older", encoding="utf-8")
    newer_markdown = tmp_path / "newer.md"
    newer_markdown.write_text("newer", encoding="utf-8")

    index.record(
        operation=Operation.OCR,
        content_key=key,
        request_fingerprint=fingerprint,
        source=make_file_source(source_path),
        model="m",
        saved=SavedResult(markdown=older_markdown),
    )
    clock.now = datetime(2026, 6, 15, tzinfo=UTC)
    index.record(
        operation=Operation.OCR,
        content_key=key,
        request_fingerprint=fingerprint,
        source=make_file_source(source_path),
        model="m",
        saved=SavedResult(markdown=newer_markdown),
    )

    match = index.lookup(
        operation=Operation.OCR,
        content_key=key,
        request_fingerprint=fingerprint,
        window_days=60.0,
        require_markdown=True,
        require_json=False,
    )

    assert match is not None
    assert match.saved_at == datetime(2026, 6, 15, tzinfo=UTC)
    assert match.markdown == newer_markdown.resolve()


def test_lookup_disqualifies_a_match_whose_required_artifact_was_deleted(
    tmp_path: Path,
) -> None:
    index = DedupeIndex(
        tmp_path / "index.ndjson", clock=FakeClock(datetime(2026, 7, 1, tzinfo=UTC))
    )
    source_path = tmp_path / "input.pdf"
    source_path.write_bytes(b"payload")
    markdown = tmp_path / "result.md"
    markdown.write_text("hi", encoding="utf-8")
    json_path = tmp_path / "result.json"
    json_path.write_text("{}", encoding="utf-8")
    key = content_key(make_file_source(source_path))
    fingerprint = request_fingerprint({"model": "m"})
    index.record(
        operation=Operation.OCR,
        content_key=key,
        request_fingerprint=fingerprint,
        source=make_file_source(source_path),
        model="m",
        saved=SavedResult(markdown=markdown, json=json_path),
    )

    def lookup(*, require_markdown: bool, require_json: bool) -> DedupeMatch | None:
        return index.lookup(
            operation=Operation.OCR,
            content_key=key,
            request_fingerprint=fingerprint,
            window_days=30.0,
            require_markdown=require_markdown,
            require_json=require_json,
        )

    assert lookup(require_markdown=True, require_json=True) is not None

    markdown.unlink()
    assert lookup(require_markdown=True, require_json=False) is None
    assert lookup(require_markdown=False, require_json=True) is not None
    assert lookup(require_markdown=False, require_json=False) is not None

    json_path.unlink()
    assert lookup(require_markdown=False, require_json=True) is None
    assert lookup(require_markdown=False, require_json=False) is not None


def test_lookup_ignores_corrupt_unknown_schema_and_non_dict_lines(
    tmp_path: Path,
) -> None:
    index_path = tmp_path / "index.ndjson"
    key = "sha256:abc123"
    fingerprint = "fingerprint-1"
    valid_entry: dict[str, JSONValue] = {
        "schema_version": 1,
        "operation": "ocr",
        "content_key": key,
        "request_fingerprint": fingerprint,
        "source": {"kind": "file", "value": "/tmp/a.pdf", "filename": "a.pdf"},
        "model": "mistral-ocr-latest",
        "saved_at": "2026-07-01T00:00:00Z",
        "artifacts": {"markdown": None, "json": None},
    }
    lines = [
        "",
        "not-json-at-all",
        json.dumps([1, 2, 3]),
        json.dumps({**valid_entry, "schema_version": 2}),
        json.dumps(valid_entry),
    ]
    index_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    index = DedupeIndex(index_path, clock=FakeClock(datetime(2026, 7, 2, tzinfo=UTC)))

    match = index.lookup(
        operation=Operation.OCR,
        content_key=key,
        request_fingerprint=fingerprint,
        window_days=30.0,
        require_markdown=False,
        require_json=False,
    )

    assert match is not None
    assert match.model == "mistral-ocr-latest"


@pytest.mark.parametrize(
    "key",
    [
        "sha256:abc123",
        "url:https://example.test/Gebühren/雪/😀.pdf",
        'url:https://example.test/a"b\\c.pdf',
        "url:https://example.test/a%20b.pdf?x=1&y=<2>",
    ],
    ids=["sha256", "non-ascii-url", "quote-and-backslash-url", "plain-url"],
)
@pytest.mark.parametrize(
    "encode",
    [
        pytest.param(
            lambda entry: json.dumps(entry, sort_keys=True, separators=(",", ":")), id="as-written"
        ),
        pytest.param(json.dumps, id="other-key-order-and-spaces"),
        pytest.param(
            lambda entry: json.dumps(entry, ensure_ascii=False, separators=(" , ", " : ")),
            id="unescaped-non-ascii",
        ),
        pytest.param(
            lambda entry: json.dumps(entry, ensure_ascii=False).replace("/", "\\/"),
            id="escaped-slashes",
        ),
        pytest.param(
            lambda entry: json.dumps(entry).replace(
                json.dumps(entry["content_key"]),
                '"' + "".join(_utf16_escapes(entry["content_key"])) + '"',
            ),
            id="every-character-escaped",
        ),
    ],
)
def test_lookup_matches_every_json_spelling_of_the_content_key(
    tmp_path: Path, key: str, encode: Callable[[dict[str, JSONValue]], str]
) -> None:
    entry: dict[str, JSONValue] = {
        "schema_version": 1,
        "operation": "ocr",
        "content_key": key,
        "request_fingerprint": "fingerprint-1",
        "source": {"kind": "url", "value": "remote", "filename": "remote"},
        "model": "expected",
        "saved_at": "2026-07-01T00:00:00Z",
        "artifacts": {"markdown": None, "json": None},
    }
    line = encode(entry)
    assert json.loads(line) == entry
    other = json.dumps({**entry, "content_key": "sha256:other", "model": "other"})
    index_path = tmp_path / "index.ndjson"
    index_path.write_text(f"{other}\n{line}\n{other}\n", encoding="utf-8")
    index = DedupeIndex(index_path, clock=FakeClock(datetime(2026, 7, 2, tzinfo=UTC)))

    match = index.lookup(
        operation=Operation.OCR,
        content_key=key,
        request_fingerprint="fingerprint-1",
        window_days=30.0,
        require_markdown=False,
        require_json=False,
    )

    assert match is not None
    assert match.model == "expected"


@pytest.mark.parametrize(
    "damage",
    [
        pytest.param(lambda line: b"\xff\xfe\n", id="line-of-invalid-utf-8"),
        pytest.param(lambda line: line.replace(b'"damaged"', b'"d\xffmaged"'), id="invalid-byte"),
        pytest.param(
            lambda line: line.replace(b'"damaged"', b"[" * 200_000 + b"]" * 200_000),
            id="deep-nesting",
        ),
        pytest.param(
            lambda line: line.replace(b"2026-07-01T00:00:00Z", b"9999-12-31T23:59:59-23:00"),
            id="date-out-of-range",
        ),
    ],
)
def test_lookup_skips_only_the_damaged_line(
    tmp_path: Path, damage: Callable[[bytes], bytes]
) -> None:
    key = "sha256:abc123"
    entry: dict[str, JSONValue] = {
        "schema_version": 1,
        "operation": "ocr",
        "content_key": key,
        "request_fingerprint": "fingerprint-1",
        "source": {"kind": "file", "value": "/tmp/a.pdf", "filename": "a.pdf"},
        "model": "damaged",
        "saved_at": "2026-07-01T00:00:00Z",
        "artifacts": {"markdown": None, "json": None},
    }
    line = json.dumps(entry).encode() + b"\n"
    damaged = damage(line)
    assert damaged != line
    intact = json.dumps({**entry, "model": "intact", "saved_at": "2026-06-30T00:00:00Z"}).encode()
    index_path = tmp_path / "index.ndjson"
    index_path.write_bytes(damaged + intact + b"\n" + damaged)
    index = DedupeIndex(index_path, clock=FakeClock(datetime(2026, 7, 2, tzinfo=UTC)))

    match = index.lookup(
        operation=Operation.OCR,
        content_key=key,
        request_fingerprint="fingerprint-1",
        window_days=30.0,
        require_markdown=False,
        require_json=False,
    )

    assert match is not None
    assert match.model == "intact"


def test_lookup_ignores_the_content_key_in_other_fields(tmp_path: Path) -> None:
    key = "url:https://example.test/a.pdf"
    entry: dict[str, JSONValue] = {
        "schema_version": 1,
        "operation": "ocr",
        "content_key": "sha256:other",
        "request_fingerprint": "fingerprint-1",
        "source": {"kind": "url", "value": key, "filename": key},
        "model": key,
        "saved_at": "2026-07-01T00:00:00Z",
        "artifacts": {"markdown": None, "json": None},
    }
    index_path = tmp_path / "index.ndjson"
    index_path.write_text(json.dumps(entry) + "\n", encoding="utf-8")
    index = DedupeIndex(index_path, clock=FakeClock(datetime(2026, 7, 2, tzinfo=UTC)))

    match = index.lookup(
        operation=Operation.OCR,
        content_key=key,
        request_fingerprint="fingerprint-1",
        window_days=30.0,
        require_markdown=False,
        require_json=False,
    )

    assert match is None


def test_record_redacts_known_secrets_in_every_descriptive_field(tmp_path: Path) -> None:
    index_path = tmp_path / "index.ndjson"
    index = DedupeIndex(index_path, clock=FakeClock(datetime(2026, 7, 1, tzinfo=UTC)))
    directory = tmp_path / "results"
    directory.mkdir()

    index.record(
        operation=Operation.OCR,
        content_key="sha256:abc123",
        request_fingerprint="fingerprint-1",
        source=make_file_source(tmp_path / "fake-key.pdf"),
        model="model-fake-key",
        saved=SavedResult(markdown=directory / "a.md", json=directory / "a.json"),
        secrets=("fake-key",),
    )

    line = index_path.read_text(encoding="utf-8")
    assert "fake-key" not in line
    entry = json.loads(line)
    assert entry["content_key"] == "sha256:abc123"
    assert entry["source"]["filename"] == "[REDACTED].pdf"
    assert entry["model"] == "model-[REDACTED]"


def test_record_writes_no_entry_for_an_artifact_path_with_a_known_secret(tmp_path: Path) -> None:
    index_path = tmp_path / "index.ndjson"
    directory = tmp_path / "fake-key"
    directory.mkdir()

    with pytest.raises(OSError, match="the result path contains an API key"):
        DedupeIndex(index_path).record(
            operation=Operation.OCR,
            content_key="sha256:abc123",
            request_fingerprint="fingerprint-1",
            source=make_file_source(tmp_path / "a.pdf"),
            model=None,
            saved=SavedResult(markdown=None, json=directory / "a.json"),
            secrets=("fake-key",),
        )

    assert not index_path.exists()


@pytest.mark.parametrize("existing_default", [False, True])
def test_record_creates_the_index_file_with_private_permissions(
    tmp_path: Path, existing_default: bool
) -> None:
    directory = tmp_path / (".moxtral" if existing_default else "nested")
    if existing_default:
        directory.mkdir()
        if os.name == "posix":
            directory.chmod(0o755)
    index_path = directory / "index.ndjson"
    index = DedupeIndex(index_path, clock=FakeClock(datetime(2026, 7, 1, tzinfo=UTC)))
    source_path = tmp_path / "input.pdf"
    source_path.write_bytes(b"payload")
    markdown = tmp_path / "result.md"
    markdown.write_text("hi", encoding="utf-8")

    index.record(
        operation=Operation.OCR,
        content_key=content_key(make_file_source(source_path)),
        request_fingerprint=request_fingerprint({"model": "m"}),
        source=make_file_source(source_path),
        model="m",
        saved=SavedResult(markdown=markdown),
    )

    if os.name == "posix":
        assert index_path.parent.stat().st_mode & 0o777 == 0o700
        assert index_path.stat().st_mode & 0o777 == 0o600


def _record_numbered(index: DedupeIndex, directory: Path, number: int) -> None:
    index.record(
        operation=Operation.OCR,
        content_key=f"sha256:{number}",
        request_fingerprint="fingerprint-1",
        source=make_url_source(f"https://example.test/{number}"),
        model="m",
        saved=SavedResult(markdown=directory / f"{number}.md"),
    )


def _is_indexed(index: DedupeIndex, number: int) -> bool:
    match = index.lookup(
        operation=Operation.OCR,
        content_key=f"sha256:{number}",
        request_fingerprint="fingerprint-1",
        window_days=30.0,
        require_markdown=False,
        require_json=False,
    )
    return match is not None


def test_record_writes_the_whole_line_when_the_system_writes_less(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    index_path = tmp_path / "index.ndjson"
    index = DedupeIndex(index_path)
    real_write = os.write

    with monkeypatch.context() as patch:
        patch.setattr(os, "write", lambda fd, data: real_write(fd, data[:7]))
        _record_numbered(index, tmp_path, 1)

    assert index_path.read_text(encoding="utf-8").endswith("}\n")
    assert _is_indexed(index, 1)


@pytest.mark.parametrize("result_of_second_write", [OSError(errno.ENOSPC, "disk full"), 0])
def test_incomplete_line_does_not_damage_the_next_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, result_of_second_write: OSError | int
) -> None:
    index_path = tmp_path / "index.ndjson"
    index = DedupeIndex(index_path)
    _record_numbered(index, tmp_path, 1)
    real_write = os.write
    calls: list[int] = []

    def write_part_then_stop(fd: int, data: bytes) -> int:
        calls.append(fd)
        if len(calls) == 1:
            return real_write(fd, data[:20])
        if isinstance(result_of_second_write, OSError):
            raise result_of_second_write
        return result_of_second_write

    with monkeypatch.context() as patch:
        patch.setattr(os, "write", write_part_then_stop)
        with pytest.raises(OSError):
            _record_numbered(index, tmp_path, 2)
    assert not index_path.read_bytes().endswith(b"\n")
    _record_numbered(index, tmp_path, 3)

    assert [_is_indexed(index, number) for number in (1, 2, 3)] == [True, False, True]
    assert len(index_path.read_bytes().splitlines()) == 3


@pytest.mark.skipif(os.name != "posix", reason="the index is only locked on POSIX")
def test_concurrent_appends_keep_every_line_whole_despite_short_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    index_path = tmp_path / "index.ndjson"
    real_write = os.write
    monkeypatch.setattr(os, "write", lambda fd, data: real_write(fd, data[:50]))

    def record(number: int) -> None:
        # Each call opens the file itself, so threads lock each other out like processes do.
        _record_numbered(DedupeIndex(index_path), tmp_path, number)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(record, range(40)))

    keys = [
        json.loads(line)["content_key"]
        for line in index_path.read_text(encoding="utf-8").splitlines()
    ]
    assert sorted(keys) == sorted(f"sha256:{number}" for number in range(40))


def test_record_stops_waiting_for_a_held_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fcntl = pytest.importorskip("fcntl")
    monkeypatch.setattr("moxtral.dedupe._LOCK_TIMEOUT_SECONDS", 0.05, raising=False)
    index_path = tmp_path / "index.ndjson"

    with index_path.open("ab") as holder, ThreadPoolExecutor(max_workers=1) as pool:
        fcntl.flock(holder, fcntl.LOCK_EX)
        try:
            appended = pool.submit(
                DedupeIndex(index_path).record,
                operation=Operation.OCR,
                content_key="sha256:abc123",
                request_fingerprint="fingerprint-1",
                source=make_url_source("https://example.test/a.pdf"),
                model=None,
                saved=SavedResult(markdown=tmp_path / "a.md", json=None),
            )
            appended.result(timeout=1)
        finally:
            fcntl.flock(holder, fcntl.LOCK_UN)

    assert index_path.read_bytes().endswith(b"\n")


_PINNED_SOURCE = InputSource(SourceKind.URL, "https://example.test/a.pdf", "a.pdf")


# Digests computed at e32103e (v0.6.0). Index entries written by that release store them, so a
# change here makes moxtral pay again for every source it has already processed.
@pytest.mark.parametrize(
    ("metadata", "digest"),
    [
        (
            ocr_request_metadata(ocr_request_factory(model="mistral-ocr-latest")(_PINNED_SOURCE)),
            "5577d69c3130b6bd3a518fc187ade18117d7fe410f98cc160e2b77ad5f9975fc",
        ),
        (
            ocr_request_metadata(
                ocr_request_factory(
                    model="mistral-ocr-latest",
                    pages="0,2-4",
                    table_format="html",
                    extract_header=True,
                    include_images=True,
                    image_limit=3,
                    include_blocks=True,
                    confidence="word",
                )(_PINNED_SOURCE)
            ),
            "4dd342545a1d15a4631599356645031c923502f76692ebb82c7da96337554f7d",
        ),
        (
            transcription_request_metadata(
                transcription_request_factory(model="voxtral-mini-transcribe-3")(_PINNED_SOURCE)
            ),
            "2f18c45e5a8abf9bfa433fb2c3946e84624109e84a5ebf3db370a8f6f2f232fc",
        ),
    ],
    ids=["default-ocr", "ocr-options", "default-transcription"],
)
def test_fingerprints_match_the_ones_in_existing_indexes(
    metadata: JSONMapping,
    digest: str,
) -> None:
    assert request_fingerprint(metadata) == digest
