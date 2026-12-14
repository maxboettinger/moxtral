from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import cast

from moxtral.console import sanitize_terminal_text
from moxtral.models import ApiResult, JSONMapping, JSONValue, parse_strict_json

# A string is matched as a whole, so digits inside it are never taken for a number.
_JSON_STRING_OR_INDEX = re.compile(r'"[^"\\]*(?:\\.[^"\\]*)*"|[0-9]+')
_TIMESTAMP_SEPARATOR = "\N{EN DASH}"

RECORD_SCHEMA_VERSION = 2


def format_timestamp(seconds: float) -> str:
    """Format a nonnegative API timestamp with millisecond precision."""
    if type(seconds) not in (int, float):
        raise ValueError("timestamp must be a finite nonnegative number")
    try:
        is_finite = math.isfinite(seconds)
    except OverflowError as error:
        raise ValueError("timestamp is too large") from error
    if not is_finite or seconds < 0:
        raise ValueError("timestamp must be a finite nonnegative number")

    milliseconds_value = seconds * 1000
    try:
        milliseconds_are_finite = math.isfinite(milliseconds_value)
    except OverflowError as error:
        raise ValueError("timestamp is too large") from error
    if not milliseconds_are_finite:
        raise ValueError("timestamp is too large")
    total_milliseconds = math.floor(milliseconds_value + 0.5)
    total_seconds, milliseconds = divmod(total_milliseconds, 1000)
    total_minutes, second = divmod(total_seconds, 60)
    hours, minute = divmod(total_minutes, 60)
    return f"{hours:02d}:{minute:02d}:{second:02d}.{milliseconds:03d}"


def format_utc_datetime(value: datetime) -> str:
    """Format a timezone-aware datetime as an ISO 8601 UTC string ending in Z."""
    if value.utcoffset() is None:
        raise ValueError("datetime must be timezone-aware")
    return value.astimezone(UTC).isoformat().replace("+00:00", "Z")


def _string(value: object) -> str | None:
    return value if isinstance(value, str) and value.strip() else None


def _is_internal_request_key(key: str) -> bool:
    normalized = re.sub(r"[^a-z0-9]", "", key.lower())
    return (
        "apikey" in normalized
        or "config" in normalized
        or normalized.startswith("path")
        or normalized.endswith("path")
    )


def _model(result: ApiResult) -> str:
    response_model = _string(result.response.get("model"))
    request_model = _string(result.request_metadata.get("model"))
    return response_model or request_model or "unknown"


def _provenance(result: ApiResult, title: str) -> str:
    return (
        f"# {title}\n\n"
        f"- Created: `{format_utc_datetime(result.created_at)}`\n"
        f"- Source: `{result.source.filename}`\n"
        f"- Model: `{_model(result)}`"
    )


def _page_number(page: Mapping[str, object], position: int) -> int:
    index = page.get("index")
    if isinstance(index, int) and not isinstance(index, bool) and index >= 0:
        return index + 1
    return position + 1


def _readable_annotation(annotation: object) -> str | None:
    """Pretty-print the JSON text of an annotation, or return None if it is not strict JSON.

    Each number is serialized as its index in `numbers` and then replaced by its original
    text, because a float would change it.
    """
    if not isinstance(annotation, str):
        return None
    numbers: list[str] = []

    def index_of(number: str) -> int:
        numbers.append(number)
        return len(numbers) - 1

    def original(match: re.Match[str]) -> str:
        token = match[0]
        return token if token.startswith('"') else numbers[int(token)]

    try:
        document = serialize_json(parse_strict_json(annotation, index_of))
    except (ValueError, RecursionError):
        return None
    document = _JSON_STRING_OR_INDEX.sub(original, document)
    # Half of a surrogate pair cannot be saved as UTF-8, so it stays a JSON escape.
    return document.encode("utf-8", "backslashreplace").decode("utf-8")


def _annotation_section(heading: str, annotation: object) -> str | None:
    """Render an annotation as a fenced block under its heading, or None if it is empty."""
    text = _string(annotation)
    if text is None:
        return None
    document = _readable_annotation(text)
    if document is not None:
        return f"{heading}\n\n```json\n{document}```"
    # Sanitize first: a control character removed later could join two runs of backticks.
    text = sanitize_terminal_text(text)
    longest_run = max(map(len, re.findall(r"`+", text)), default=0)
    fence = "`" * max(3, longest_run + 1)
    return f"{heading}\n\n{fence}\n{text}\n{fence}"


def _mappings(value: object) -> list[Mapping[str, object]]:
    """Return the objects of a JSON array and skip everything else."""
    if not isinstance(value, list):
        return []
    return [cast(Mapping[str, object], item) for item in value if isinstance(item, Mapping)]


def unusable_annotations(response: JSONMapping, *, document: bool, images: bool) -> list[str]:
    """Name each requested kind of annotation that is missing or not valid JSON."""
    kinds: list[str] = []
    if document and _readable_annotation(response.get("document_annotation")) is None:
        kinds.append("document annotation")
    if images and any(
        _readable_annotation(image.get("image_annotation")) is None
        for page in _mappings(response.get("pages"))
        for image in _mappings(page.get("images"))
    ):
        kinds.append("image annotation")
    return kinds


def format_ocr_markdown(result: ApiResult) -> str:
    """Render an OCR API result as deterministic Markdown."""
    sections = [_provenance(result, "OCR Result")]
    annotation = _annotation_section(
        "## Document annotation", result.response.get("document_annotation")
    )
    if annotation is not None:
        sections.append(annotation)
    pages = result.response.get("pages")
    if isinstance(pages, list):
        for position, value in enumerate(pages):
            if not isinstance(value, Mapping):
                continue
            page = cast(Mapping[str, object], value)
            parts = [f"<!-- Page {_page_number(page, position)} -->"]
            header = _string(page.get("header"))
            markdown = _string(page.get("markdown"))
            footer = _string(page.get("footer"))
            if header is not None:
                parts.append(header)
            if markdown is not None:
                parts.append(markdown)
            if footer is not None:
                parts.append(footer)
            for image in _mappings(page.get("images")):
                image_id = _string(image.get("id")) or "unknown"
                annotation = _annotation_section(
                    f"### Image annotation: {image_id}", image.get("image_annotation")
                )
                if annotation is not None:
                    parts.append(annotation)
            sections.append("\n\n".join(parts))
    return "\n\n".join(sections) + "\n"


_LABEL_ESCAPES = str.maketrans({char: "\\" + char for char in "\\`*_{}[]()#+-.!|<>~&$^="})


def _speaker_label(segment: Mapping[str, object]) -> str | None:
    for key in ("speaker_id", "speaker"):
        value = _string(segment.get(key))
        if value is not None:
            label = " ".join(sanitize_terminal_text(value).splitlines()).strip()
            if label:
                return label
    return None


def _segment_parts(value: object, *, named: bool) -> tuple[str, str | None, str] | None:
    if not isinstance(value, Mapping):
        return None
    segment = cast(Mapping[str, object], value)
    text = _string(segment.get("text"))
    start = segment.get("start", segment.get("start_time"))
    end = segment.get("end", segment.get("end_time"))
    if text is None:
        return None
    try:
        start_text = format_timestamp(cast(float, start))
        end_text = format_timestamp(cast(float, end))
    except ValueError:
        return None
    if cast(float, end) < cast(float, start):
        return None

    if named:
        speaker = _speaker_label(segment)
    else:
        speaker = _string(segment.get("speaker", segment.get("speaker_id")))
    return f"[{start_text}{_TIMESTAMP_SEPARATOR}{end_text}]", speaker, text


def has_renderable_segments(response: JSONMapping, *, require_labels: bool = False) -> bool:
    """Check the same segments and times that Markdown can render."""
    segments = response.get("segments")
    if not isinstance(segments, list) or not segments:
        return False
    for segment in segments:
        parts = _segment_parts(segment, named=True)
        if parts is None or (require_labels and parts[1] is None):
            return False
    return True


def has_labeled_segments(response: JSONMapping) -> bool:
    return has_renderable_segments(response, require_labels=True)


def format_transcription_markdown(result: ApiResult) -> str:
    """Render a transcription API result as deterministic Markdown."""
    sections = [_provenance(result, "Transcription Result")]
    named = "speaker_references_sha256" in result.request_metadata
    segments = result.response.get("segments")
    lines: list[str] = []
    if isinstance(segments, list):
        for segment in segments:
            parts = _segment_parts(segment, named=named)
            if parts is None:
                lines = []
                break
            times, speaker, text = parts
            if named and speaker is not None and not re.fullmatch(r"speaker_[0-9]+", speaker):
                speaker = speaker.translate(_LABEL_ESCAPES)
            speaker_text = f" {speaker}" if speaker is not None else ""
            lines.append(f"**{times}{speaker_text}:** {text}")
    if lines:
        sections.append("\n\n".join(lines))
    else:
        text = _string(result.response.get("text"))
        if text is not None:
            sections.append(text)
    return "\n\n".join(sections) + "\n"


def _plain_json(value: object, *, omit_sensitive: bool = False) -> JSONValue:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Mapping):
        mapping = cast(Mapping[object, object], value)
        if any(not isinstance(key, str) for key in mapping):
            raise TypeError("JSON object keys must be strings")
        return {
            cast(str, key): _plain_json(item, omit_sensitive=omit_sensitive)
            for key, item in mapping.items()
            if not (omit_sensitive and _is_internal_request_key(cast(str, key)))
        }
    if isinstance(value, (list, tuple)):
        sequence = cast(Sequence[object], value)
        return [_plain_json(item, omit_sensitive=omit_sensitive) for item in sequence]
    raise TypeError(f"value of type {type(value).__name__} is not JSON serializable")


def build_envelope(result: ApiResult, cli_version: str) -> dict[str, JSONValue]:
    """Build the stable, public JSON result envelope."""
    return {
        "schema_version": 1,
        "created_at": format_utc_datetime(result.created_at),
        "source": {
            "kind": result.source.kind.value,
            "value": result.source.value,
            "filename": result.source.filename,
        },
        "request": _plain_json(result.request_metadata, omit_sensitive=True),
        "response": _plain_json(result.response),
        "cli_version": cli_version,
    }


def build_existing_result(
    *,
    saved_at: datetime,
    markdown: str | None,
    json_path: str | None,
    model: str | None,
) -> dict[str, JSONValue]:
    """Build the saved-result payload shared by skipped and dry-run records."""
    return {
        "saved_at": format_utc_datetime(saved_at),
        "markdown": markdown,
        "json": json_path,
        "model": model,
    }


def build_ok_record(
    *,
    source: str,
    envelope: dict[str, JSONValue],
    saved_markdown: str | None,
    saved_json: str | None,
) -> dict[str, JSONValue]:
    """Build the stdout record for a successfully processed source."""
    return {
        "schema_version": RECORD_SCHEMA_VERSION,
        "status": "ok",
        "source": source,
        "envelope": envelope,
        "saved": {"markdown": saved_markdown, "json": saved_json},
    }


def build_error_record(
    *,
    source: str | None,
    code: str,
    message: str,
    status_code: int | None,
) -> dict[str, JSONValue]:
    """Build the stdout record for a failed source or setup failure."""
    return {
        "schema_version": RECORD_SCHEMA_VERSION,
        "status": "error",
        "source": source,
        "error": {"code": code, "message": message, "status_code": status_code},
    }


def build_dry_run_record(
    *,
    source: str,
    request_metadata: JSONMapping,
    duplicate: dict[str, JSONValue] | None = None,
) -> dict[str, JSONValue]:
    """Build the stdout record for a validated source under --dry-run."""
    record: dict[str, JSONValue] = {
        "schema_version": RECORD_SCHEMA_VERSION,
        "status": "dry_run",
        "source": source,
        "request": _plain_json(request_metadata, omit_sensitive=True),
    }
    if duplicate is not None:
        record["duplicate"] = duplicate
    return record


def build_skipped_record(
    *,
    source: str,
    existing: dict[str, JSONValue],
    saved_markdown: str | None,
    saved_json: str | None,
) -> dict[str, JSONValue]:
    """Build the stdout record for a source skipped as a duplicate."""
    return {
        "schema_version": RECORD_SCHEMA_VERSION,
        "status": "skipped",
        "source": source,
        "reason": "duplicate",
        "existing": existing,
        "saved": {"markdown": saved_markdown, "json": saved_json},
    }


def build_not_processed_record(*, source: str, reason: str) -> dict[str, JSONValue]:
    """Build the stdout record for a source that an aborted run did not finish."""
    return {
        "schema_version": RECORD_SCHEMA_VERSION,
        "status": "not_processed",
        "source": source,
        "reason": reason,
    }


def build_summary_record(
    *, succeeded: int, failed: int, skipped: int, not_processed: int
) -> dict[str, JSONValue]:
    """Build the final stdout record of a run."""
    return {
        "schema_version": RECORD_SCHEMA_VERSION,
        "status": "summary",
        "succeeded": succeeded,
        "failed": failed,
        "skipped": skipped,
        "not_processed": not_processed,
    }


def serialize_ndjson(value: object) -> str:
    """Serialize one ASCII-only NDJSON record line."""
    return json.dumps(value, ensure_ascii=True, allow_nan=False, separators=(",", ":")) + "\n"


def serialize_json(value: object) -> str:
    """Serialize a strict, readable UTF-8 JSON document."""
    document = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)
    return re.sub(r"[\x7f-\x9f]", lambda match: f"\\u{ord(match[0]):04X}", document) + "\n"
