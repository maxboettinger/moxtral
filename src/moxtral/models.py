from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Literal, TypeAlias, cast

from moxtral.errors import InputError

TableFormat: TypeAlias = Literal["markdown", "html"]
Confidence: TypeAlias = Literal["page", "word", "block"]
TimestampGranularity: TypeAlias = Literal["segment", "word"]
JSONScalar: TypeAlias = bool | int | float | str | None
JSONValue: TypeAlias = JSONScalar | list["JSONValue"] | dict[str, "JSONValue"]
JSONMapping: TypeAlias = Mapping[str, JSONValue]

_PAGE_TOKEN = re.compile(r"[0-9]+(?:-[0-9]+)?")
_TABLE_FORMATS: tuple[TableFormat, ...] = ("markdown", "html")
_CONFIDENCE_VALUES: tuple[Confidence, ...] = ("page", "word", "block")
_TIMESTAMP_VALUES: tuple[TimestampGranularity, ...] = ("segment", "word")

DEFAULT_RETRIES = 3
DEFAULT_TRANSCRIPTION_MODEL = "voxtral-mini-transcribe-3"

ModelFamily: TypeAlias = Literal["v2", "v3", "unknown"]

# "-latest" aliases match exactly; dated ids also accept a "-suffix".
_V2_PREFIXES = (
    "voxtral-mini-latest",
    "voxtral-mini-2602",
    "voxtral-mini-transcribe-26-02",
    "voxtral-mini-2507",
    "voxtral-mini-transcribe-2507",
    "voxtral-small-latest",
    "voxtral-small-2507",
    "voxtral-mini-transcribe-realtime-2602",
)
_V3_PREFIXES = (
    "voxtral-mini-transcribe-3",
    "voxtral-small-transcribe-3",
    "voxtral-mini-transcribe-latest",
    "voxtral-small-transcribe-latest",
    "voxtral-mini-transcribe-realtime-3",
)


# Recorded-audio speaker references are documented for these six ids only. The match is exact,
# unlike the family prefixes above, so a dated or suffixed id never qualifies.
SPEAKER_REFERENCE_MODELS = (
    "voxtral-mini-transcribe-3",
    "voxtral-mini-transcribe-3-0",
    "voxtral-mini-transcribe-latest",
    "voxtral-small-transcribe-3",
    "voxtral-small-transcribe-3-0",
    "voxtral-small-transcribe-latest",
)


def model_family(model: str) -> ModelFamily:
    """Classify a transcription model id; unknown ids get no client-side rules."""
    if any(model.startswith(prefix) for prefix in _V3_PREFIXES):
        return "v3"
    for prefix in _V2_PREFIXES:
        if model == prefix:
            return "v2"
        if not prefix.endswith("-latest") and model.startswith(prefix + "-"):
            return "v2"
    return "unknown"


class SourceKind(StrEnum):
    FILE = "file"
    URL = "url"


class OcrSourceKind(StrEnum):
    DOCUMENT = "document"
    IMAGE = "image"


class Operation(StrEnum):
    OCR = "ocr"
    TRANSCRIPTION = "transcription"


class OutputFormat(StrEnum):
    MD = "md"
    JSON = "json"
    BOTH = "both"


@dataclass(frozen=True, slots=True)
class InputSource:
    kind: SourceKind
    value: str
    filename: str
    path: Path | None = None
    ocr_kind: OcrSourceKind = OcrSourceKind.DOCUMENT


@dataclass(frozen=True, slots=True)
class OcrRequest:
    source: InputSource
    model: str
    pages: str | None = None
    table_format: TableFormat | None = None
    extract_header: bool = False
    extract_footer: bool = False
    include_images: bool = False
    image_limit: int | None = None
    image_min_size: int | None = None
    include_blocks: bool = False
    confidence: Confidence | None = None
    document_schema: str | None = None
    document_prompt: str | None = None
    image_schema: str | None = None
    retries: int = DEFAULT_RETRIES
    timeout_ms: int = 300_000


@dataclass(frozen=True, slots=True)
class SpeakerReference:
    """A validated name and the clean WAV clip of that speaker.

    Both fields stay out of repr, so no log line, traceback or test failure can print them.
    """

    name: str = field(repr=False)
    wav: bytes = field(repr=False)


@dataclass(frozen=True, slots=True)
class TranscriptionRequest:
    source: InputSource
    model: str
    language: str | None = None
    temperature: float | None = None
    diarize: bool = False
    context_bias: tuple[str, ...] = ()
    timestamps: tuple[TimestampGranularity, ...] = ()
    retries: int = DEFAULT_RETRIES
    timeout_ms: int = 300_000
    speaker_references: tuple[SpeakerReference, ...] = ()


def utc_now() -> datetime:
    return datetime.now(UTC)


@dataclass(frozen=True, slots=True)
class ApiResult:
    operation: Operation
    source: InputSource
    request_metadata: JSONMapping
    response: JSONMapping
    created_at: datetime

    def __post_init__(self) -> None:
        if self.created_at.utcoffset() is None:
            raise ValueError("created_at must be timezone-aware")


@dataclass(frozen=True, slots=True)
class SavedResult:
    markdown: Path | None = None
    json: Path | None = None


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def ocr_request_metadata(request: OcrRequest) -> dict[str, JSONValue]:
    """Build the JSON-safe request metadata echoed into result envelopes.

    Schemas and the prompt appear only as digests, and only when they are used, so
    that requests without them keep their fingerprint.
    """
    metadata: dict[str, JSONValue] = {
        "model": request.model,
        "pages": request.pages,
        "table_format": request.table_format,
        "extract_header": request.extract_header,
        "extract_footer": request.extract_footer,
        "include_images": request.include_images,
        "image_limit": request.image_limit,
        "image_min_size": request.image_min_size,
        "include_blocks": request.include_blocks,
        "confidence": request.confidence,
        "retries": request.retries,
        "timeout_ms": request.timeout_ms,
    }
    if request.document_schema is not None:
        prompt = request.document_prompt
        metadata["document_annotation"] = {
            "schema_sha256": _sha256(request.document_schema),
            "prompt_sha256": None if prompt is None else _sha256(prompt),
        }
    if request.image_schema is not None:
        metadata["image_annotation"] = {"schema_sha256": _sha256(request.image_schema)}
    return metadata


def speaker_references_digest(references: tuple[SpeakerReference, ...]) -> str:
    """Return the SHA-256 hex digest of the names mapped to the digests of their clips.

    The map is ASCII JSON with sorted keys and compact separators, so flag order, file names
    and WAV tags do not matter. Neither a name nor a clip appears in the metadata itself.
    """
    clips = {reference.name: hashlib.sha256(reference.wav).hexdigest() for reference in references}
    canonical = json.dumps(clips, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("ascii")).hexdigest()


def transcription_request_metadata(
    request: TranscriptionRequest,
) -> dict[str, JSONValue]:
    """Build the JSON-safe request metadata echoed into result envelopes.

    The speaker digest appears only when references are used, so that requests without them
    keep their fingerprint.
    """
    metadata: dict[str, JSONValue] = {
        "model": request.model,
        "language": request.language,
        "temperature": request.temperature,
        "diarize": request.diarize,
        "context_bias": list(request.context_bias),
        "timestamps": list(request.timestamps),
        "retries": request.retries,
        "timeout_ms": request.timeout_ms,
    }
    if request.speaker_references:
        metadata["speaker_references_sha256"] = speaker_references_digest(
            request.speaker_references
        )
    return metadata


def _validate_model(model: str) -> None:
    if not model.strip():
        raise InputError("--model must not be blank.")


def _normalize_pages(pages: str | None) -> str | None:
    if pages is None:
        return None

    tokens = tuple(token.strip() for token in pages.strip().split(","))
    if not tokens or any(not token for token in tokens):
        raise InputError("--pages must be a comma-separated list of page numbers or ranges.")

    for token in tokens:
        if _PAGE_TOKEN.fullmatch(token) is None:
            raise InputError("--pages must contain nonnegative page numbers or ascending ranges.")
        number_texts = token.split("-", maxsplit=1)
        try:
            numbers = tuple(int(number) for number in number_texts)
        except ValueError as error:
            raise InputError("--pages page numbers are too large.") from error
        if len(numbers) == 2 and numbers[0] > numbers[1]:
            raise InputError("--pages ranges must be ascending.")

    return ",".join(tokens)


def _validate_nonnegative_option(value: int | None, option: str) -> None:
    if value is not None and (type(value) is not int or value < 0):
        raise InputError(f"{option} must be a nonnegative integer.")


def _validate_retries(retries: int) -> None:
    if type(retries) is not int or retries < 0:
        raise InputError("--retries must be a nonnegative integer.")


def _timeout_milliseconds(timeout_seconds: float) -> int:
    if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise InputError("--timeout must be a finite number greater than zero.")
    timeout_ms = timeout_seconds * 1000
    if not math.isfinite(timeout_ms):
        raise InputError("--timeout is too large to represent in milliseconds.")
    return math.ceil(timeout_ms)


def _reject_constant(name: str) -> None:
    raise ValueError(f"{name} is not strict JSON")


def parse_strict_json(
    text: str, parse_number: Callable[[str], JSONScalar] | None = None
) -> JSONValue:
    """Decode JSON text and reject NaN and Infinity, which json.loads accepts.

    `parse_number` gets the text of each number. Without it, a number too long for int fails.
    """
    value = json.loads(
        text,
        parse_constant=_reject_constant,
        parse_float=parse_number,
        parse_int=parse_number,
    )
    return cast(JSONValue, value)


def compact_schema(option: str, text: str) -> str:
    """Check that `text` is a bare JSON Schema of an object and return it as compact JSON."""
    try:
        schema = parse_strict_json(text)
        compact = json.dumps(schema, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        compact.encode("utf-8")  # fails on half of a surrogate pair
    except json.JSONDecodeError as error:
        raise InputError(
            f"{option} is not valid JSON (line {error.lineno}, column {error.colno})."
        ) from error
    except RecursionError as error:
        raise InputError(f"{option} is nested too deeply.") from error
    except ValueError as error:
        raise InputError(
            f"{option} contains NaN, Infinity or another value that strict JSON does not allow."
        ) from error

    if isinstance(schema, dict):
        if schema.get("type") == "object":
            return compact
        if schema.get("type") == "json_schema" or "json_schema" in schema:
            raise InputError(
                f"{option} requires the bare JSON Schema, without the response_format wrapper."
            )
    raise InputError(f'{option} requires a JSON Schema with "type": "object" at the top level.')


def _validate_document_prompt(prompt: str | None, document_schema: str | None) -> None:
    if prompt is None:
        return
    if not prompt.strip():
        raise InputError("--document-prompt must not be blank.")
    if document_schema is None:
        raise InputError("--document-prompt requires --document-schema.")
    try:
        prompt.encode("utf-8")
    except UnicodeEncodeError as error:
        raise InputError("--document-prompt must be valid Unicode text.") from error


def ocr_request_factory(
    *,
    model: str,
    pages: str | None = None,
    table_format: TableFormat | None = None,
    extract_header: bool = False,
    extract_footer: bool = False,
    include_images: bool = False,
    image_limit: int | None = None,
    image_min_size: int | None = None,
    include_blocks: bool = False,
    confidence: Confidence | None = None,
    document_schema: str | None = None,
    document_prompt: str | None = None,
    image_schema: str | None = None,
    retries: int = DEFAULT_RETRIES,
    timeout_seconds: float = 300,
) -> Callable[[InputSource], OcrRequest]:
    """Validate the OCR options once and return a builder that adds the source."""
    _validate_model(model)
    normalized_pages = _normalize_pages(pages)

    if table_format is not None and table_format not in _TABLE_FORMATS:
        raise InputError("--table-format must be 'markdown' or 'html'.")
    if confidence is not None and confidence not in _CONFIDENCE_VALUES:
        raise InputError("--confidence must be 'page', 'word', or 'block'.")

    _validate_document_prompt(document_prompt, document_schema)
    if document_schema is not None:
        document_schema = compact_schema("--document-schema", document_schema)
    if image_schema is not None:
        image_schema = compact_schema("--image-schema", image_schema)

    _validate_nonnegative_option(image_limit, "--image-limit")
    _validate_nonnegative_option(image_min_size, "--image-min-size")
    uses_images = include_images or image_schema is not None
    if not uses_images and (image_limit is not None or image_min_size is not None):
        raise InputError(
            "--image-limit and --image-min-size require --include-images or --image-schema."
        )
    _validate_retries(retries)
    timeout_ms = _timeout_milliseconds(timeout_seconds)
    # Block scores arrive on the blocks, so asking for them asks for the blocks.
    include_blocks = include_blocks or confidence == "block"

    def build(source: InputSource) -> OcrRequest:
        return OcrRequest(
            source=source,
            model=model,
            pages=normalized_pages,
            table_format=table_format,
            extract_header=extract_header,
            extract_footer=extract_footer,
            include_images=include_images,
            image_limit=image_limit,
            image_min_size=image_min_size,
            include_blocks=include_blocks,
            confidence=confidence,
            document_schema=document_schema,
            document_prompt=document_prompt,
            image_schema=image_schema,
            retries=retries,
            timeout_ms=timeout_ms,
        )

    return build


def transcription_request_factory(
    *,
    model: str,
    language: str | None = None,
    temperature: float | None = None,
    diarize: bool = False,
    context_bias: tuple[str, ...] = (),
    timestamps: tuple[TimestampGranularity, ...] = (),
    retries: int = DEFAULT_RETRIES,
    timeout_seconds: float = 300,
    speaker_references: tuple[SpeakerReference, ...] = (),
) -> Callable[[InputSource], TranscriptionRequest]:
    """Validate the transcription options once and return a builder that adds the source."""
    _validate_model(model)
    if speaker_references:
        if model not in SPEAKER_REFERENCE_MODELS:
            raise InputError(
                "--speaker requires --model to be one of: " + ", ".join(SPEAKER_REFERENCE_MODELS)
            )
        if len({reference.name for reference in speaker_references}) != len(speaker_references):
            raise InputError("--speaker names must be unique.")
        # Named speakers need diarized segments, as an explicit --diarize does.
        diarize = True

    if language is not None and not language.strip():
        raise InputError("--language must not be blank.")
    if temperature is not None and not math.isfinite(temperature):
        raise InputError("--temperature must be finite.")
    family = model_family(model)
    if family == "v2" and len(context_bias) > 100:
        raise InputError("--context-bias accepts at most 100 entries on Voxtral 2 models.")
    if any(not value.strip() for value in context_bias):
        raise InputError("--context-bias values must not be blank.")
    _validate_retries(retries)

    unique_timestamps: list[TimestampGranularity] = []
    seen_timestamps: set[TimestampGranularity] = set()
    for timestamp in timestamps:
        if timestamp not in _TIMESTAMP_VALUES:
            raise InputError("--timestamps values must be 'segment' or 'word'.")
        if timestamp not in seen_timestamps:
            seen_timestamps.add(timestamp)
            unique_timestamps.append(timestamp)

    if family == "v2" and language is not None and unique_timestamps:
        raise InputError("--language cannot be combined with --timestamps on Voxtral 2 models.")
    if family == "v3":
        if "word" in unique_timestamps:
            raise InputError("--timestamps word is not supported by Voxtral 3 models; use segment.")
        if diarize and "segment" not in unique_timestamps:
            unique_timestamps.append("segment")
    timeout_ms = _timeout_milliseconds(timeout_seconds)

    def build(source: InputSource) -> TranscriptionRequest:
        return TranscriptionRequest(
            source=source,
            model=model,
            language=language,
            temperature=temperature,
            diarize=diarize,
            context_bias=context_bias,
            timestamps=tuple(unique_timestamps),
            retries=retries,
            timeout_ms=timeout_ms,
            speaker_references=speaker_references,
        )

    return build
