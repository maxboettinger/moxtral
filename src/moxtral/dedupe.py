from __future__ import annotations

import contextlib
import errno
import hashlib
import json
import os
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import cast

from moxtral.config import create_private_directories
from moxtral.errors import InputError, error_cause, redact
from moxtral.formatters import format_utc_datetime
from moxtral.models import (
    InputSource,
    JSONMapping,
    JSONValue,
    Operation,
    SavedResult,
    SourceKind,
    utc_now,
)

DEDUPE_INDEX_FILENAME = "index.ndjson"

_CHUNK_BYTES = 1024 * 1024
_LOCK_TIMEOUT_SECONDS = 2.0
_LOCK_RETRY_SECONDS = 0.005
_INDEX_SCHEMA_VERSION = 1
# timedelta(days=...) overflows past this; clamping keeps huge windows ≈ forever.
_MAX_WINDOW_DAYS = 999_999_999


@dataclass(frozen=True, slots=True)
class DedupeMatch:
    """A prior saved result that satisfies an identity match."""

    saved_at: datetime
    markdown: Path | None
    json: Path | None
    model: str | None


def content_key(source: InputSource, secrets: tuple[str, ...] = ()) -> str:
    """Return the identity key for a source's content.

    The index stores this key, so a URL that contains a known secret is hashed.
    """
    if source.kind is SourceKind.URL:
        if redact(source.value, secrets) == source.value:
            return f"url:{source.value}"
        encoded = source.value.encode("utf-8", "surrogatepass")
        return f"url-sha256:{hashlib.sha256(encoded).hexdigest()}"

    path = source.path if source.path is not None else Path(source.value)
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            while True:
                chunk = handle.read(_CHUNK_BYTES)
                if not chunk:
                    break
                digest.update(chunk)
    except OSError as error:
        raise InputError(f"source could not be hashed: {error_cause(error)}") from error
    return f"sha256:{digest.hexdigest()}"


def request_fingerprint(metadata: JSONMapping) -> str:
    """Return the identity key for a request's metadata, ignoring timeout_ms/retries."""
    payload = dict(metadata)
    payload.pop("timeout_ms", None)
    payload.pop("retries", None)
    # Timestamp granularities are order-insensitive; canonicalize them so CLI
    # flag order never defeats deduplication.
    timestamps = payload.get("timestamps")
    if isinstance(timestamps, list):
        strings = [item for item in timestamps if isinstance(item, str)]
        if len(strings) == len(timestamps):
            payload["timestamps"] = cast("list[JSONValue]", sorted(strings))
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _parse_saved_at(value: object) -> datetime:
    if not isinstance(value, str):
        raise TypeError("saved_at must be a string")
    normalized = value[:-1] + "+00:00" if value.endswith("Z") else value
    parsed = datetime.fromisoformat(normalized)
    if parsed.utcoffset() is None:
        raise ValueError("saved_at must be timezone-aware")
    return parsed.astimezone(UTC)


def _artifact_path(value: object) -> Path | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError("artifact path must be a string or null")
    return Path(value)


def _file_state(path: Path | None) -> bool | PermissionError:
    """Return whether `path` exists, or the PermissionError that hides the answer."""
    if path is None:
        return False
    try:
        # Not Path.exists(), which hides a PermissionError on some Python versions.
        path.stat()
    except PermissionError as error:
        return error
    except (OSError, ValueError):
        return False
    return True


def _parse_entry(
    line: str,
    *,
    operation: Operation,
    content_key: str,
    request_fingerprint: str,
) -> DedupeMatch | None:
    stripped = line.strip()
    if not stripped:
        return None
    try:
        stripped.encode("utf-8")  # fails if lookup() had to escape an invalid byte
        raw = json.loads(stripped)
    except (ValueError, RecursionError):
        return None
    if not isinstance(raw, dict):
        return None
    entry = cast("dict[str, object]", raw)

    try:
        if entry.get("schema_version") != _INDEX_SCHEMA_VERSION:
            return None
        if entry["operation"] != operation.value:
            return None
        if entry["content_key"] != content_key:
            return None
        if entry["request_fingerprint"] != request_fingerprint:
            return None
        saved_at = _parse_saved_at(entry["saved_at"])
        artifacts = entry["artifacts"]
        if not isinstance(artifacts, dict):
            return None
        artifacts = cast("dict[str, object]", artifacts)
        markdown_path = _artifact_path(artifacts["markdown"])
        json_path = _artifact_path(artifacts["json"])
        model = entry["model"]
        if model is not None and not isinstance(model, str):
            return None
    except (ValueError, TypeError, KeyError, OverflowError):
        return None

    return DedupeMatch(saved_at=saved_at, markdown=markdown_path, json=json_path, model=model)


def _resolved_path_text(path: Path | None, secrets: tuple[str, ...]) -> str | None:
    if path is None:
        return None
    text = str(path.resolve())
    # A redacted path would name a different file, so such a result is not indexed at all.
    if redact(text, secrets) != text:
        raise OSError("the result path contains an API key")
    return text


def _lock_until_closed(fd: int) -> None:
    """Make other moxtral processes wait with their append until `fd` is closed.

    Gives up after a short wait, so a process that holds the lock cannot hang this run.
    """
    if sys.platform == "win32":
        return
    import fcntl

    deadline = time.monotonic() + _LOCK_TIMEOUT_SECONDS
    # Some network filesystems cannot lock. An unlocked append is better than none.
    with contextlib.suppress(OSError):
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    return
                time.sleep(_LOCK_RETRY_SECONDS)


def _append_line(fd: int, line: bytes) -> None:
    """Append all of `line`, on a new line if an earlier append was cut off."""
    if os.lseek(fd, 0, os.SEEK_END) > 0:
        os.lseek(fd, -1, os.SEEK_END)
        if os.read(fd, 1) != b"\n":
            line = b"\n" + line
    while line:
        written = os.write(fd, line)
        if written == 0:
            raise OSError(errno.EIO, "the index entry was only partly written")
        line = line[written:]


class DedupeIndex:
    """Append-only NDJSON index of saved results, used to skip duplicates."""

    def __init__(self, path: Path, clock: Callable[[], datetime] = utc_now) -> None:
        self._path = path
        self._clock = clock

    def lookup(
        self,
        *,
        operation: Operation,
        content_key: str,
        request_fingerprint: str,
        window_days: float,
        require_markdown: bool,
        require_json: bool,
        accept: Callable[[DedupeMatch], bool] = lambda match: True,
        on_inaccessible: Callable[[Path, OSError], None] | None = None,
    ) -> DedupeMatch | None:
        """Return the most recent still-valid entry matching the given identity.

        The last entry that `accept` approves is the one returned. A rejected entry leaves
        the older ones in play. An entry whose required file cannot be checked for lack of
        permission counts as missing, and `on_inaccessible` learns of it, unless another required
        file is missing or was never saved.
        """
        try:
            # An invalid byte must spoil only its own line. Reading bytes is slower.
            handle = self._path.open("r", encoding="utf-8", errors="surrogateescape")
        except FileNotFoundError:
            return None

        best: DedupeMatch | None = None
        now = self._clock()
        window = timedelta(days=min(window_days, _MAX_WINDOW_DAYS))
        with handle:
            for line in handle:
                # Parsing is the slow part. A JSON string without a backslash holds its
                # value verbatim, so such a line cannot match unless it contains the key.
                if "\\" not in line and content_key not in line:
                    continue
                candidate = _parse_entry(
                    line,
                    operation=operation,
                    content_key=content_key,
                    request_fingerprint=request_fingerprint,
                )
                if candidate is None:
                    continue
                if now - candidate.saved_at > window:
                    continue
                if best is not None and candidate.saved_at <= best.saved_at:
                    continue
                required = [
                    path
                    for needed, path in (
                        (require_markdown, candidate.markdown),
                        (require_json, candidate.json),
                    )
                    if needed
                ]
                states = [_file_state(path) for path in required]
                if not all(state is True for state in states):
                    # Report a denied file only if every other required file is there.
                    # A file that is missing or never saved makes the entry unusable anyway.
                    if on_inaccessible is not None and all(
                        state is True or isinstance(state, PermissionError) for state in states
                    ):
                        for path, state in zip(required, states, strict=True):
                            if isinstance(state, PermissionError) and path is not None:
                                on_inaccessible(path, state)
                    continue
                if accept(candidate):
                    best = candidate
        return best

    def record(
        self,
        *,
        operation: Operation,
        content_key: str,
        request_fingerprint: str,
        source: InputSource,
        model: str | None,
        saved: SavedResult,
        secrets: tuple[str, ...] = (),
    ) -> None:
        """Append one entry describing a newly saved result, without any known secret."""
        if saved.markdown is None and saved.json is None:
            return

        entry: dict[str, JSONValue] = {
            "schema_version": _INDEX_SCHEMA_VERSION,
            "operation": operation.value,
            "content_key": content_key,
            "request_fingerprint": request_fingerprint,
            "source": {
                "kind": source.kind.value,
                "value": redact(source.value, secrets),
                "filename": redact(source.filename, secrets),
            },
            "model": None if model is None else redact(model, secrets),
            "saved_at": format_utc_datetime(self._clock()),
            "artifacts": {
                "markdown": _resolved_path_text(saved.markdown, secrets),
                "json": _resolved_path_text(saved.json, secrets),
            },
        }
        payload = (
            json.dumps(entry, ensure_ascii=True, sort_keys=True, separators=(",", ":")) + "\n"
        ).encode("utf-8")

        if os.name == "posix":
            create_private_directories(self._path.parent)
        else:
            self._path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(self._path), os.O_RDWR | os.O_CREAT | os.O_APPEND, 0o600)
        try:
            _lock_until_closed(fd)
            _append_line(fd, payload)
            os.fsync(fd)
        finally:
            os.close(fd)
