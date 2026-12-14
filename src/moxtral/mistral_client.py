from __future__ import annotations

import base64
import json
import logging
import math
import mimetypes
import re
import warnings
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from io import BufferedReader
from threading import RLock
from types import TracebackType
from typing import Protocol, Self, cast

from mistralai.client import Mistral
from mistralai.client.errors import ResponseValidationError
from mistralai.client.models import TranscriptionResponse
from mistralai.client.utils.retries import BackoffStrategy, RetryConfig
from mistralai.extra.observability import configure_telemetry
from opentelemetry.trace import NoOpTracerProvider
from pydantic import ValidationError

from moxtral.errors import translate_private_exception
from moxtral.formatters import has_renderable_segments
from moxtral.models import (
    InputSource,
    JSONMapping,
    JSONValue,
    OcrRequest,
    OcrSourceKind,
    SourceKind,
    TranscriptionRequest,
)


class _OcrEndpoint(Protocol):
    def process(self, **kwargs: object) -> object: ...


class _TranscriptionEndpoint(Protocol):
    def complete(self, **kwargs: object) -> object: ...


class _AudioEndpoint(Protocol):
    transcriptions: _TranscriptionEndpoint


class _SdkClient(Protocol):
    ocr: _OcrEndpoint
    audio: _AudioEndpoint

    def __enter__(self) -> Self: ...

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> object: ...


class _DebugLogger(Protocol):
    def debug(self, msg: str, *args: object, **kwargs: object) -> None: ...


class _ClientFactory(Protocol):
    def __call__(self, *, api_key: str, debug_logger: _DebugLogger | None = None) -> object: ...


_DEFAULT_CLIENT_FACTORY = cast(_ClientFactory, Mistral)
_DIAGNOSTICS_LOCK = RLock()


class _SilentLogger:
    """Drops the request log of the SDK, which holds the whole body under MISTRAL_DEBUG."""

    def debug(self, msg: str, *args: object, **kwargs: object) -> None:
        pass


class _DumpableResponse(Protocol):
    def model_dump(self, *, mode: str, exclude_unset: bool) -> object: ...


def _sdk_response_mapping(response: object) -> dict[str, JSONValue]:
    model_dump = getattr(response, "model_dump", None)
    if not callable(model_dump):
        raise TypeError("SDK response must support model_dump and produce a JSON mapping.")
    dumped = cast(_DumpableResponse, response).model_dump(
        mode="json",
        exclude_unset=True,
    )

    if not isinstance(dumped, Mapping):
        raise TypeError("SDK response must produce a JSON mapping.")
    return _json_mapping(cast(Mapping[object, object], dumped))


def _json_mapping(value: Mapping[object, object]) -> dict[str, JSONValue]:
    converted: dict[str, JSONValue] = {}
    for key, item in value.items():
        if not isinstance(key, str):
            raise TypeError("SDK response must produce a JSON mapping with string keys.")
        converted[key] = _json_value(item)
    return converted


def _json_value(value: object) -> JSONValue:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if math.isfinite(value):
            return value
        raise TypeError("SDK response must produce a JSON mapping with finite numbers.")
    if isinstance(value, Mapping):
        return _json_mapping(cast(Mapping[object, object], value))
    if isinstance(value, (list, tuple)):
        values = cast(list[object] | tuple[object, ...], value)
        return [_json_value(item) for item in values]
    raise TypeError("SDK response must produce a JSON mapping containing only JSON values.")


_RETRY_INITIAL_INTERVAL_MS = 1_000
_RETRY_MAX_INTERVAL_MS = 10_000
_RETRY_EXPONENT = 2.0
_RETRY_JITTER_ALLOWANCE_MS = 1_000


def _retry_config(retries: int) -> RetryConfig | None:
    """Map a retry attempt count onto the SDK's time-budgeted backoff loop."""
    if retries <= 0:
        return None
    budget_ms = 0
    for attempt in range(retries):
        interval = _RETRY_INITIAL_INTERVAL_MS * _RETRY_EXPONENT**attempt
        if interval >= _RETRY_MAX_INTERVAL_MS:
            remaining = retries - attempt
            budget_ms += remaining * (_RETRY_MAX_INTERVAL_MS + _RETRY_JITTER_ALLOWANCE_MS)
            break
        budget_ms += int(interval) + _RETRY_JITTER_ALLOWANCE_MS
    return RetryConfig(
        strategy="backoff",
        backoff=BackoffStrategy(
            initial_interval=_RETRY_INITIAL_INTERVAL_MS,
            max_interval=_RETRY_MAX_INTERVAL_MS,
            exponent=_RETRY_EXPONENT,
            max_elapsed_time=budget_ms,
        ),
        retry_connection_errors=True,
    )


def _source_path(source: InputSource) -> BufferedReader:
    if source.kind is not SourceKind.FILE or source.path is None:
        raise ValueError("local source must include a filesystem path")
    return source.path.open("rb")


def _ocr_document(source: InputSource) -> dict[str, object]:
    location = source.value
    if source.kind is SourceKind.FILE:
        with _source_path(source) as stream:
            encoded = base64.b64encode(stream.read()).decode("ascii")
        mime_type = mimetypes.guess_type(source.filename)[0]
        if mime_type is None:
            mime_type = "application/octet-stream"
        location = f"data:{mime_type};base64,{encoded}"

    if source.ocr_kind is OcrSourceKind.IMAGE:
        return {"type": "image_url", "image_url": location}
    return {"type": "document_url", "document_url": location}


def _annotation_format(name: str, schema: str) -> dict[str, object]:
    return {
        "type": "json_schema",
        "json_schema": {"name": name, "schema": json.loads(schema), "strict": True},
    }


@contextmanager
def _suppressed_diagnostics() -> Generator[None]:
    """Stop logging and warnings in the whole process while voice samples are in use.

    The silent SDK logger covers only the request log. SDK hooks such as the deprecation
    notice log response content through module loggers, and they do so without MISTRAL_DEBUG.
    """
    # These settings are process-wide. Overlapping scopes must restore them in LIFO order.
    with _DIAGNOSTICS_LOCK, warnings.catch_warnings():
        previous = logging.root.manager.disable
        try:
            logging.disable(max(previous, logging.CRITICAL))
            warnings.simplefilter("ignore")
            yield
        finally:
            logging.disable(previous)


_JSON_NAME = r'"(?:[^"\\]++|\\.)*+"'
_QUOTED_JSON_NAME = r'\\"(?:[^"\\]++|\\\\(?:\\\\|\\"|[^"\\]))*+\\"'
_BASE64_PLAIN = str.maketrans("-_", "+/", "\\")
_BASE64_SYMBOLS = {"+": "[+-]", "/": r"\\{0,2}[/_]"}
_BREAK = r"(?:[\r\n]|\\{1,2}[rn])"
_BASE64_LINE = r"(?:[A-Za-z0-9+/_-]++|\\{1,2}/)*+={0,2}"
_CONTINUATION = re.compile(rf"{_BREAK}++({_BASE64_LINE})")
_HEADER_LENGTH = 16


def _strip_continuations(text: str, token: re.Pattern[str], clips: Mapping[str, str]) -> str:
    """Keep the first line for redaction. Only consume lines that continue this clip."""
    if not any(br in text for br in ("\n", "\r", r"\n", r"\r")):
        return text
    parts: list[str] = []
    start = end = 0
    while match := token.search(text, end):
        end = match.end()
        offset = _HEADER_LENGTH + len(match[1].translate(_BASE64_PLAIN))
        while line := _CONTINUATION.match(text, end):
            chunk = line[1].translate(_BASE64_PLAIN)
            if not chunk or not any(clip.startswith(chunk, offset) for clip in clips.values()):
                break
            offset += len(chunk)
            end = line.end()
        if end > match.end():
            parts.append(text[start : match.end()])
            start = end
    if not parts:
        return text
    parts.append(text[start:])
    return "".join(parts)


def _without_references(
    response: Mapping[str, JSONValue], clips: Mapping[str, str]
) -> dict[str, JSONValue]:
    """Drop every echo of the name-to-clip map and redact the clips everywhere else.

    Names outside such a map stay, because the transcript labels its segments with them.
    """
    # The first 16 base64 characters encode RIFF, the file size and WAVE. Match the rest
    # of that token even if truncated, without copying or scanning each clip per segment.
    prefixes = {clip[:_HEADER_LENGTH] for clip in clips.values()}
    alternatives = "|".join(
        rf"{_BREAK}*+".join(_BASE64_SYMBOLS.get(c, c) for c in prefix) for prefix in prefixes
    )
    token = re.compile(rf"(?:{alternatives})({_BASE64_LINE})")
    # A quoted JSON map escapes its delimiters too. A truncated one can end mid-value.
    name = rf"(?:{_JSON_NAME}|{_QUOTED_JSON_NAME})"
    space = r"(?:\s|\\{1,2}[rnt])*+"
    clip_value = re.compile(rf"{token.pattern}(?:\.\.\.|…)?")
    pair = rf'{name}{space}:{space}\\?"{clip_value.pattern}(?:{space}\\?")?'
    reference_map = rf'"?\{{{space}{pair}(?:{space},{space}{pair})*+(?:{space}\}}"?)?'
    echo = re.compile(rf"{reference_map}|{token.pattern}")

    def clean_text(text: str) -> str:
        return echo.sub("[REDACTED]", _strip_continuations(text, token, clips))

    def clean(value: JSONValue) -> JSONValue:
        if isinstance(value, str):
            return clean_text(value)
        if isinstance(value, dict):
            return clean_mapping(value)
        if isinstance(value, list):
            return [clean(item) for item in value]
        return value

    def clean_mapping(mapping: Mapping[str, JSONValue]) -> dict[str, JSONValue]:
        cleaned: dict[str, JSONValue] = {}
        collisions: dict[str, int] = {}
        for key, value in mapping.items():
            if key == "speaker_references":
                continue
            if (
                key in clips
                and isinstance(value, str)
                and clip_value.fullmatch(_strip_continuations(value.strip(), token, clips))
            ):
                continue
            base = safe_key = clean_text(key)
            while safe_key in cleaned:
                number = collisions.get(base, 0) + 1
                collisions[base] = number
                safe_key = f"{base}#" if number == 1 else f"{base}#{number}"
            cleaned[safe_key] = clean(value)
        return cleaned

    return clean_mapping(response)


def _recover_transcript(error: ResponseValidationError) -> dict[str, JSONValue]:
    """Keep a paid transcript only if omitting segments alone fixes SDK validation."""
    if error.status_code == 200 and isinstance(error.cause, ValidationError):
        try:
            body = error.raw_response.json()
            if isinstance(body, dict) and "segments" in body:
                transcript = TranscriptionResponse.model_validate({**body, "segments": None})
                response = _json_mapping(body)
                if transcript.text.strip() or has_renderable_segments(response):
                    return response
        except (ValueError, TypeError):
            pass
    raise error


def _complete_transcription(
    client: _SdkClient, request: TranscriptionRequest, **options: object
) -> dict[str, JSONValue]:
    kwargs: dict[str, object] = {
        "model": request.model,
        "timeout_ms": request.timeout_ms,
        **options,
    }
    if request.language is not None:
        kwargs["language"] = request.language
    if request.temperature is not None:
        kwargs["temperature"] = request.temperature
    if request.diarize:
        kwargs["diarize"] = True
    if request.context_bias:
        kwargs["context_bias"] = list(request.context_bias)
    if request.timestamps:
        kwargs["timestamp_granularities"] = list(request.timestamps)
    retry_config = _retry_config(request.retries)
    if retry_config is not None:
        kwargs["retries"] = retry_config

    if request.source.kind is SourceKind.FILE:
        with _source_path(request.source) as stream:
            kwargs["file"] = {
                "content": stream,
                "file_name": request.source.filename,
            }
            response = client.audio.transcriptions.complete(**kwargs)
    else:
        kwargs["file_url"] = request.source.value
        response = client.audio.transcriptions.complete(**kwargs)
    return _sdk_response_mapping(response)


class MistralGateway:
    def __init__(
        self,
        api_key: str,
        client_factory: _ClientFactory | None = None,
    ) -> None:
        factory = _DEFAULT_CLIENT_FACTORY if client_factory is None else client_factory

        def new_client(**options: _DebugLogger) -> _SdkClient:
            return cast(_SdkClient, factory(api_key=api_key, **options))

        self._new_client = new_client

    def ocr(self, request: OcrRequest) -> JSONMapping:
        kwargs: dict[str, object] = {
            "model": request.model,
            "document": _ocr_document(request.source),
            "timeout_ms": request.timeout_ms,
            # Always sent: the SDK default is true since mistralai 2.7.2.
            "include_blocks": request.include_blocks,
        }
        if request.pages is not None:
            kwargs["pages"] = request.pages
        if request.table_format is not None:
            kwargs["table_format"] = request.table_format
        if request.extract_header:
            kwargs["extract_header"] = True
        if request.extract_footer:
            kwargs["extract_footer"] = True
        if request.include_images:
            kwargs["include_image_base64"] = True
        if request.image_limit is not None:
            kwargs["image_limit"] = request.image_limit
        if request.image_min_size is not None:
            kwargs["image_min_size"] = request.image_min_size
        if request.confidence is not None:
            kwargs["confidence_scores_granularity"] = request.confidence
        if request.document_schema is not None:
            kwargs["document_annotation_format"] = _annotation_format(
                "document_annotation", request.document_schema
            )
        if request.document_prompt is not None:
            kwargs["document_annotation_prompt"] = request.document_prompt
        if request.image_schema is not None:
            kwargs["bbox_annotation_format"] = _annotation_format(
                "image_annotation", request.image_schema
            )
        retry_config = _retry_config(request.retries)
        if retry_config is not None:
            kwargs["retries"] = retry_config

        with self._new_client() as client:
            response = client.ocr.process(**kwargs)
            return _sdk_response_mapping(response)

    def transcribe(self, request: TranscriptionRequest) -> JSONMapping:
        if request.speaker_references:
            return self._transcribe_with_references(request)
        with self._new_client() as client:
            return _complete_transcription(client, request)

    def _transcribe_with_references(self, request: TranscriptionRequest) -> JSONMapping:
        """Send the clips inline and let neither an error nor the response repeat them."""
        try:
            with _suppressed_diagnostics():
                clips = {
                    reference.name: base64.b64encode(reference.wav).decode("ascii")
                    for reference in request.speaker_references
                }
                with self._new_client(debug_logger=_SilentLogger()) as client:
                    if isinstance(client, Mistral):
                        configure_telemetry(client, provider=NoOpTracerProvider())
                    try:
                        response = _complete_transcription(
                            client, request, speaker_references=clips
                        )
                    except ResponseValidationError as error:
                        response = _recover_transcript(error)
                return _without_references(response, clips)
        except Exception as error:
            failure = translate_private_exception(error)
        # Outside the except block, so that the new error does not refer to the original.
        raise failure
