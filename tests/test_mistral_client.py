from __future__ import annotations

import base64
import inspect
import json
import logging
import selectors
import traceback
import warnings
from collections.abc import Callable, Generator, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractContextManager, contextmanager
from dataclasses import replace
from email import policy
from email.message import MIMEPart
from email.parser import BytesParser
from io import BufferedReader
from pathlib import Path
from threading import Event
from types import TracebackType
from typing import Self, cast
from unittest.mock import Mock
from urllib.parse import parse_qs

import httpx2
import pytest
from conftest import ANNOTATED_OCR_RESPONSE, make_audio, make_wav, wav_bytes
from mistralai.client import Mistral
from mistralai.client.errors import SDKError
from mistralai.client.utils.retries import RetryConfig
from opentelemetry import trace

from moxtral.errors import (
    ApiError,
    MoxtralError,
    error_code,
    format_debug_exception,
    translate_exception,
)
from moxtral.mistral_client import (
    MistralGateway,
    _DebugLogger,
    _retry_config,
)
from moxtral.models import (
    InputSource,
    OcrRequest,
    OcrSourceKind,
    SourceKind,
    SpeakerReference,
    TranscriptionRequest,
    ocr_request_factory,
    transcription_request_factory,
)
from moxtral.speakers import read_speakers


class FakeResponse:
    def __init__(self, payload: object) -> None:
        self.payload = payload
        self.dump_calls: list[dict[str, object]] = []

    def model_dump(self, **kwargs: object) -> object:
        self.dump_calls.append(kwargs)
        return self.payload


class FakeOcrEndpoint:
    def __init__(
        self,
        response: FakeResponse,
        error: Exception | None = None,
    ) -> None:
        self.response = response
        self.error = error
        self.calls: list[dict[str, object]] = []

    def process(self, **kwargs: object) -> FakeResponse:
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return self.response


class FakeTranscriptionEndpoint:
    def __init__(
        self,
        response: FakeResponse,
        error: Exception | None = None,
    ) -> None:
        self.response = response
        self.error = error
        self.calls: list[dict[str, object]] = []
        self.upload_content: bytes | None = None
        self.upload_stream: object | None = None

    def complete(self, **kwargs: object) -> FakeResponse:
        self.calls.append(kwargs)
        upload = kwargs.get("file")
        if isinstance(upload, Mapping):
            stream = cast(BufferedReader, upload["content"])
            self.upload_stream = stream
            self.upload_content = stream.read()
        if self.error is not None:
            raise self.error
        return self.response


class FakeAudio:
    def __init__(self, transcriptions: FakeTranscriptionEndpoint) -> None:
        self.transcriptions = transcriptions


class FakeClient(AbstractContextManager["FakeClient"]):
    def __init__(
        self,
        *,
        response_payload: object,
        ocr_error: Exception | None = None,
        transcription_error: Exception | None = None,
    ) -> None:
        response = FakeResponse(response_payload)
        self.response = response
        self.ocr = FakeOcrEndpoint(response, ocr_error)
        self.audio = FakeAudio(
            FakeTranscriptionEndpoint(response, transcription_error),
        )
        self.entered = False
        self.exited = False

    def __enter__(self) -> Self:
        self.entered = True
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.exited = True


class FakeFactory:
    def __init__(self, clients: list[FakeClient]) -> None:
        self.clients = clients
        self.calls: list[dict[str, object]] = []

    def __call__(self, **kwargs: object) -> FakeClient:
        self.calls.append(kwargs)
        return self.clients[len(self.calls) - 1]


def local_source(
    path: Path,
    *,
    ocr_kind: OcrSourceKind = OcrSourceKind.DOCUMENT,
) -> InputSource:
    return InputSource(
        kind=SourceKind.FILE,
        value=str(path),
        filename=path.name,
        path=path,
        ocr_kind=ocr_kind,
    )


def url_source(
    url: str,
    *,
    filename: str,
    ocr_kind: OcrSourceKind = OcrSourceKind.DOCUMENT,
) -> InputSource:
    return InputSource(
        kind=SourceKind.URL,
        value=url,
        filename=filename,
        ocr_kind=ocr_kind,
    )


def test_ocr_local_document_maps_all_options_and_converts_response(
    tmp_path: Path,
) -> None:
    path = tmp_path / "report.pdf"
    path.write_bytes(b"pdf")
    payload = {
        "pages": [{"index": 0, "markdown": "# Report"}],
        "unknown": {"items": (1, "two")},
    }
    client = FakeClient(response_payload=payload)
    factory = FakeFactory([client])
    gateway = MistralGateway(api_key="top-secret", client_factory=factory)
    request = OcrRequest(
        source=local_source(path),
        model="mistral-ocr-latest",
        pages="0,2-4",
        table_format="markdown",
        extract_header=True,
        extract_footer=True,
        include_images=True,
        image_limit=7,
        image_min_size=0,
        include_blocks=True,
        confidence="word",
        retries=0,
        timeout_ms=42_000,
    )

    result = gateway.ocr(request)

    assert client.ocr.calls == [
        {
            "model": "mistral-ocr-latest",
            "document": {
                "type": "document_url",
                "document_url": "data:application/pdf;base64,cGRm",
            },
            "timeout_ms": 42_000,
            "pages": "0,2-4",
            "table_format": "markdown",
            "extract_header": True,
            "extract_footer": True,
            "include_image_base64": True,
            "image_limit": 7,
            "image_min_size": 0,
            "include_blocks": True,
            "confidence_scores_granularity": "word",
        }
    ]
    assert result == {
        "pages": [{"index": 0, "markdown": "# Report"}],
        "unknown": {"items": [1, "two"]},
    }
    assert type(result) is dict
    assert type(cast(dict[str, object], result)["unknown"]) is dict
    assert client.response.dump_calls == [
        {"mode": "json", "exclude_unset": True},
    ]
    assert factory.calls == [{"api_key": "top-secret"}]
    assert client.entered
    assert client.exited
    assert "top-secret" not in repr(gateway)
    assert not hasattr(gateway, "api_key")


def test_ocr_local_image_uses_image_data_url(tmp_path: Path) -> None:
    path = tmp_path / "scan.png"
    path.write_bytes(b"png")
    client = FakeClient(response_payload={"pages": []})
    gateway = MistralGateway("key", client_factory=FakeFactory([client]))

    gateway.ocr(
        OcrRequest(
            source=local_source(path, ocr_kind=OcrSourceKind.IMAGE),
            model="ocr",
            retries=0,
            timeout_ms=1,
        )
    )

    assert client.ocr.calls == [
        {
            "model": "ocr",
            "document": {
                "type": "image_url",
                "image_url": "data:image/png;base64,cG5n",
            },
            "timeout_ms": 1,
            "include_blocks": False,
        }
    ]


@pytest.mark.parametrize(
    ("ocr_kind", "expected_document"),
    [
        (
            OcrSourceKind.DOCUMENT,
            {
                "type": "document_url",
                "document_url": "https://example.test/report.pdf",
            },
        ),
        (
            OcrSourceKind.IMAGE,
            {
                "type": "image_url",
                "image_url": "https://example.test/report.pdf",
            },
        ),
    ],
)
def test_ocr_url_uses_original_url_and_omits_unset_options(
    ocr_kind: OcrSourceKind,
    expected_document: dict[str, str],
) -> None:
    client = FakeClient(response_payload={"pages": []})
    gateway = MistralGateway("key", client_factory=FakeFactory([client]))
    request = OcrRequest(
        source=url_source(
            "https://example.test/report.pdf",
            filename="report.pdf",
            ocr_kind=ocr_kind,
        ),
        model="ocr",
        retries=0,
        timeout_ms=300_000,
    )

    gateway.ocr(request)

    assert client.ocr.calls == [
        {
            "model": "ocr",
            "document": expected_document,
            "timeout_ms": 300_000,
            "include_blocks": False,
        }
    ]


def test_ocr_preserves_zero_image_controls(tmp_path: Path) -> None:
    path = tmp_path / "report.bin"
    path.write_bytes(b"contents")
    client = FakeClient(response_payload={"pages": []})
    gateway = MistralGateway("key", client_factory=FakeFactory([client]))

    gateway.ocr(
        OcrRequest(
            source=local_source(path),
            model="ocr",
            include_images=True,
            image_limit=0,
            image_min_size=0,
        )
    )

    assert client.ocr.calls[0]["image_limit"] == 0
    assert client.ocr.calls[0]["image_min_size"] == 0
    assert client.ocr.calls[0]["include_image_base64"] is True


def test_local_transcription_stream_is_open_only_during_sdk_call(
    tmp_path: Path,
) -> None:
    path = tmp_path / "interview.wav"
    path.write_bytes(b"audio bytes")
    client = FakeClient(response_payload={"text": "hello"})
    gateway = MistralGateway("key", client_factory=FakeFactory([client]))

    result = gateway.transcribe(
        TranscriptionRequest(
            source=local_source(path),
            model="voxtral-mini-latest",
            retries=0,
            timeout_ms=8_000,
        )
    )

    endpoint = client.audio.transcriptions
    call = endpoint.calls[0]
    upload = cast(Mapping[str, object], call["file"])
    assert set(upload) == {"content", "file_name"}
    assert upload["file_name"] == "interview.wav"
    assert endpoint.upload_content == b"audio bytes"
    assert endpoint.upload_stream is upload["content"]
    assert cast(BufferedReader, upload["content"]).closed
    assert call == {
        "model": "voxtral-mini-latest",
        "file": upload,
        "timeout_ms": 8_000,
    }
    assert result == {"text": "hello"}
    assert client.exited


def test_url_transcription_maps_all_options_including_zero_temperature() -> None:
    client = FakeClient(response_payload={"text": "hello", "extra": {"value": 1}})
    gateway = MistralGateway("key", client_factory=FakeFactory([client]))
    request = TranscriptionRequest(
        source=url_source(
            "https://example.test/interview.mp3?signature=secret",
            filename="interview.mp3",
        ),
        model="voxtral",
        language="de",
        temperature=0.0,
        diarize=True,
        context_bias=("Mistral", "Berlin"),
        timestamps=("segment", "word"),
        retries=0,
        timeout_ms=9_000,
    )

    result = gateway.transcribe(request)

    assert client.audio.transcriptions.calls == [
        {
            "model": "voxtral",
            "file_url": "https://example.test/interview.mp3?signature=secret",
            "language": "de",
            "temperature": 0.0,
            "diarize": True,
            "context_bias": ["Mistral", "Berlin"],
            "timestamp_granularities": ["segment", "word"],
            "timeout_ms": 9_000,
        }
    ]
    assert result == {"text": "hello", "extra": {"value": 1}}


def test_transcription_omits_false_empty_and_unset_options() -> None:
    client = FakeClient(response_payload={"text": ""})
    gateway = MistralGateway("key", client_factory=FakeFactory([client]))

    gateway.transcribe(
        TranscriptionRequest(
            source=url_source(
                "https://example.test/audio.wav",
                filename="audio.wav",
            ),
            model="voxtral",
            language=None,
            temperature=None,
            diarize=False,
            context_bias=(),
            timestamps=(),
            retries=0,
            timeout_ms=2,
        )
    )

    assert client.audio.transcriptions.calls == [
        {
            "model": "voxtral",
            "file_url": "https://example.test/audio.wav",
            "timeout_ms": 2,
        }
    ]


@pytest.mark.parametrize("operation", ["ocr", "transcription"])
def test_sdk_exceptions_propagate_unchanged_and_client_closes(
    tmp_path: Path,
    operation: str,
) -> None:
    error = RuntimeError("network failed")
    client = FakeClient(
        response_payload={},
        ocr_error=error if operation == "ocr" else None,
        transcription_error=error if operation == "transcription" else None,
    )
    gateway = MistralGateway("key", client_factory=FakeFactory([client]))
    path = tmp_path / "input.bin"
    path.write_bytes(b"input")

    with pytest.raises(RuntimeError) as raised:
        if operation == "ocr":
            gateway.ocr(OcrRequest(source=local_source(path), model="ocr"))
        else:
            gateway.transcribe(TranscriptionRequest(source=local_source(path), model="audio"))

    assert raised.value is error
    assert client.exited
    if operation == "transcription":
        stream = client.audio.transcriptions.upload_stream
        assert stream is not None
        assert cast(BufferedReader, stream).closed


@pytest.mark.parametrize(
    "payload",
    [
        ["not", "a", "mapping"],
        {"bad": object()},
        {1: "non-string key"},
    ],
)
def test_unexpected_sdk_response_shape_raises_actionable_type_error(
    payload: object,
) -> None:
    client = FakeClient(response_payload=payload)
    gateway = MistralGateway("key", client_factory=FakeFactory([client]))

    with pytest.raises(TypeError, match=r"SDK response.*JSON mapping"):
        gateway.ocr(
            OcrRequest(
                source=url_source(
                    "https://example.test/report.pdf",
                    filename="report.pdf",
                ),
                model="ocr",
            )
        )

    assert client.exited


def test_installed_sdk_signatures_cover_adapter_contract() -> None:
    from mistralai.client import Mistral

    with Mistral(api_key="contract-test-only") as client:
        ocr_parameters = inspect.signature(client.ocr.process).parameters
        transcription_parameters = inspect.signature(
            client.audio.transcriptions.complete
        ).parameters

    assert {
        "model",
        "document",
        "pages",
        "include_image_base64",
        "image_limit",
        "image_min_size",
        "table_format",
        "extract_header",
        "extract_footer",
        "include_blocks",
        "confidence_scores_granularity",
        "timeout_ms",
    } <= ocr_parameters.keys()
    assert {
        "model",
        "file",
        "file_url",
        "language",
        "temperature",
        "diarize",
        "context_bias",
        "timestamp_granularities",
        "timeout_ms",
        "speaker_references",
    } <= transcription_parameters.keys()


def test_ocr_passes_backoff_retry_config_for_positive_retries() -> None:
    client = FakeClient(response_payload={"pages": []})
    gateway = MistralGateway("key", client_factory=FakeFactory([client]))

    gateway.ocr(
        OcrRequest(
            source=url_source(
                "https://example.test/report.pdf",
                filename="report.pdf",
            ),
            model="ocr",
            retries=3,
        )
    )

    (call,) = client.ocr.calls
    config = call["retries"]
    assert isinstance(config, RetryConfig)
    assert config.strategy == "backoff"
    assert config.retry_connection_errors is True
    # 1s + 2s + 4s of backoff plus 1s jitter allowance per retry = 10s budget
    assert config.backoff.max_elapsed_time == 10_000


def test_ocr_omits_retry_config_when_retries_is_zero() -> None:
    client = FakeClient(response_payload={"pages": []})
    gateway = MistralGateway("key", client_factory=FakeFactory([client]))

    gateway.ocr(
        OcrRequest(
            source=url_source(
                "https://example.test/report.pdf",
                filename="report.pdf",
            ),
            model="ocr",
            retries=0,
        )
    )

    (call,) = client.ocr.calls
    assert "retries" not in call


def test_transcribe_passes_backoff_retry_config_for_positive_retries() -> None:
    client = FakeClient(response_payload={"text": "hello"})
    gateway = MistralGateway("key", client_factory=FakeFactory([client]))

    gateway.transcribe(
        TranscriptionRequest(
            source=url_source(
                "https://example.test/interview.mp3",
                filename="interview.mp3",
            ),
            model="voxtral",
            retries=3,
        )
    )

    (call,) = client.audio.transcriptions.calls
    config = call["retries"]
    assert isinstance(config, RetryConfig)
    assert config.strategy == "backoff"
    assert config.retry_connection_errors is True
    assert config.backoff.max_elapsed_time == 10_000


def test_transcribe_omits_retry_config_when_retries_is_zero() -> None:
    client = FakeClient(response_payload={"text": "hello"})
    gateway = MistralGateway("key", client_factory=FakeFactory([client]))

    gateway.transcribe(
        TranscriptionRequest(
            source=url_source(
                "https://example.test/interview.mp3",
                filename="interview.mp3",
            ),
            model="voxtral",
            retries=0,
        )
    )

    (call,) = client.audio.transcriptions.calls
    assert "retries" not in call


def test_retry_config_budget_is_finite_for_huge_retry_counts() -> None:
    config = _retry_config(100_000)

    assert config is not None
    # Intervals (ms): attempt 0..3 -> 1000, 2000, 4000, 8000 (each below the
    # 10_000 max, so they contribute interval + 1000 jitter): (1000+1000) +
    # (2000+1000) + (4000+1000) + (8000+1000) = 19_000. Attempt 4's interval
    # (16_000) saturates at the 10_000 max, so every remaining attempt
    # (100_000 - 4 = 99_996 of them) contributes a constant
    # 10_000 + 1_000 = 11_000.
    expected = 19_000 + (100_000 - 4) * 11_000
    assert config.backoff.max_elapsed_time == expected


def _transport_gateway(
    handle: Callable[[httpx2.Request], httpx2.Response],
) -> MistralGateway:
    """Run the real SDK offline. The caller owns an injected HTTP client."""

    @contextmanager
    def factory(
        *, api_key: str, debug_logger: _DebugLogger | None = None
    ) -> Generator[Mistral, None, None]:
        with (
            httpx2.Client(transport=httpx2.MockTransport(handle)) as http_client,
            Mistral(api_key=api_key, client=http_client, debug_logger=debug_logger) as client,
        ):
            yield client

    return MistralGateway("contract-test-only", client_factory=factory)


def _wire_gateway(
    payload: dict[str, object],
    bodies: list[dict[str, object]],
    *,
    decode_body: Callable[[httpx2.Request], dict[str, object]] | None = None,
) -> MistralGateway:
    """Build a gateway on the real SDK client whose HTTP requests never leave the process."""

    def handle(http_request: httpx2.Request) -> httpx2.Response:
        body = (
            json.loads(http_request.content) if decode_body is None else decode_body(http_request)
        )
        bodies.append(body)
        return httpx2.Response(200, json=payload)

    return _transport_gateway(handle)


def _multipart_parts(request: httpx2.Request, name: str) -> list[MIMEPart]:
    content_type = request.headers["content-type"]
    message = BytesParser(policy=policy.default).parsebytes(
        f"Content-Type: {content_type}\r\n\r\n".encode("ascii") + request.content
    )
    return [
        part
        for part in message.iter_parts()
        if part.get_param("name", header="content-disposition") == name
    ]


def _decode_transcription_http_body(request: httpx2.Request) -> dict[str, object]:
    content_type = request.headers["content-type"]
    media_type, _, _ = content_type.partition(";")
    if media_type == "application/x-www-form-urlencoded":
        entries = parse_qs(request.content.decode("ascii"))["context_bias"]
    else:
        assert media_type == "multipart/form-data"
        entries = [part.get_content() for part in _multipart_parts(request, "context_bias")]
    return {"media_type": media_type, "context_bias": entries}


@pytest.mark.parametrize(
    "failure", [httpx2.ReadTimeout, httpx2.ConnectError], ids=["read", "connect"]
)
def test_transport_failure_classification(failure: type[httpx2.TransportError]) -> None:
    def handle(request: httpx2.Request) -> httpx2.Response:
        raise failure("private detail", request=request)

    with pytest.raises(failure) as raised:
        _transport_gateway(handle).ocr(_wire_request())

    translated = translate_exception(raised.value)
    assert error_code(translated) == "api_error"
    assert "private detail" not in str(translated)


@pytest.mark.parametrize("status", [401, 422, 429, 503])
def test_sdk_http_error_without_retries(tmp_path: Path, status: int) -> None:
    audio = tmp_path / "call.mp3"
    audio.write_bytes(b"audio")
    requests: list[httpx2.Request] = []

    def handle(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return httpx2.Response(status, json={"detail": "private body: contract-test-only"})

    with pytest.raises(SDKError) as raised:
        _transport_gateway(handle).transcribe(
            TranscriptionRequest(source=local_source(audio), model="voxtral", retries=0)
        )

    assert len(requests) == 1
    translated = translate_exception(raised.value)
    assert isinstance(translated, ApiError)
    assert translated.status_code == status
    assert "private body" not in str(translated)
    assert "contract-test-only" not in str(translated)
    debug = format_debug_exception(raised.value, secrets=["contract-test-only"])
    assert "private body: [REDACTED]" in debug
    assert "contract-test-only" not in debug


def test_transcription_retry_preserves_file_and_timeout(tmp_path: Path) -> None:
    audio = tmp_path / "call.mp3"
    audio.write_bytes(b"audio\x00\xff")
    requests: list[httpx2.Request] = []

    def handle(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        if len(requests) == 1:
            return httpx2.Response(503, headers={"Retry-After": "0"})
        return httpx2.Response(
            200, json={"model": "voxtral", "text": "hello", "usage": {}, "language": "en"}
        )

    result = _transport_gateway(handle).transcribe(
        TranscriptionRequest(
            source=local_source(audio), model="voxtral", retries=1, timeout_ms=8_500
        )
    )

    assert result["text"] == "hello"
    assert len(requests) == 2
    for request in requests:
        (part,) = _multipart_parts(request, "file")
        assert part.get_filename() == "call.mp3"
        assert part.get_payload(decode=True) == b"audio\x00\xff"
        assert request.extensions["timeout"] == {
            "connect": 8.5,
            "read": 8.5,
            "write": 8.5,
            "pool": 8.5,
        }


@pytest.mark.parametrize("count", [101, 1000])
@pytest.mark.parametrize(
    ("source_kind", "media_type"),
    [
        (SourceKind.FILE, "multipart/form-data"),
        (SourceKind.URL, "application/x-www-form-urlencoded"),
    ],
)
def test_voxtral_3_sends_all_context_bias_entries_in_order(
    tmp_path: Path, count: int, source_kind: SourceKind, media_type: str
) -> None:
    if source_kind is SourceKind.FILE:
        audio = tmp_path / "call.mp3"
        audio.write_bytes(b"audio")
        source = local_source(audio)
    else:
        source = url_source("https://example.test/call.mp3", filename="call.mp3")
    entries = tuple(f"Entry {index}, with punctuation." for index in range(count))
    payload: dict[str, object] = {
        "model": "voxtral-mini-transcribe-3",
        "text": "Transcribed text.",
        "usage": {},
        "language": "en",
    }
    bodies: list[dict[str, object]] = []
    gateway = _wire_gateway(payload, bodies, decode_body=_decode_transcription_http_body)
    request = transcription_request_factory(
        model="voxtral-mini-transcribe-3", context_bias=entries, retries=0
    )(source)

    gateway.transcribe(request)

    assert bodies == [{"media_type": media_type, "context_bias": list(entries)}]


def _wire_payload(pages: Sequence[object]) -> dict[str, object]:
    return {"model": "ocr", "pages": list(pages), "usage_info": {"pages_processed": len(pages)}}


def _wire_request(**options: object) -> OcrRequest:
    source = url_source("https://example.test/report.pdf", filename="report.pdf")
    return ocr_request_factory(model="ocr", retries=0, **options)(source)  # ty: ignore[invalid-argument-type]


@pytest.mark.parametrize(
    ("options", "include_blocks", "granularity"),
    [
        ({}, False, None),
        ({"include_blocks": True}, True, None),
        ({"confidence": "word"}, False, "word"),
        ({"confidence": "block"}, True, "block"),
    ],
)
def test_ocr_http_body_always_states_include_blocks(
    options: dict[str, object],
    include_blocks: bool,
    granularity: str | None,
) -> None:
    bodies: list[dict[str, object]] = []
    gateway = _wire_gateway(_wire_payload([]), bodies)

    gateway.ocr(_wire_request(**options))

    (body,) = bodies
    assert body["include_blocks"] is include_blocks
    assert body.get("confidence_scores_granularity") == granularity


def test_block_confidence_scores_survive_the_sdk_response_mapping() -> None:
    box = {"top_left_x": 1, "top_left_y": 2, "bottom_right_x": 3, "bottom_right_y": 4}
    blocks = [
        {
            **box,
            "type": "text",
            "content": "Total",
            "confidence_scores": {
                "average_content_confidence_score": 0.98,
                "minimum_content_confidence_score": 0.71,
                "block_type_confidence_score": 0.99,
            },
        },
        {
            **box,
            "type": "image",
            "content": "![img-0.jpeg](img-0.jpeg)",
            "image_id": "img-0.jpeg",
            "confidence_scores": {
                "average_content_confidence_score": None,
                "minimum_content_confidence_score": None,
                "block_type_confidence_score": 0.87,
            },
        },
    ]
    page = {
        "index": 0,
        "markdown": "Total",
        "images": [],
        "dimensions": {"dpi": 200, "height": 100, "width": 100},
        "confidence_scores": {
            "average_page_confidence_score": 0.95,
            "minimum_page_confidence_score": 0.71,
        },
        "blocks": blocks,
    }
    gateway = _wire_gateway(_wire_payload([page]), [])

    result = gateway.ocr(_wire_request(confidence="block"))

    assert result == _wire_payload([page])


_INVOICE_SCHEMA = """{
  "type": "object",
  "title": "Invoice",
  "required": ["number", "lines"],
  "properties": {
    "number": {"type": "string", "description": "The invoice number, e.g. Größe-1"},
    "currency": {"enum": ["EUR", "USD", null], "default": null},
    "due_date": {"anyOf": [{"type": "string"}, {"type": "null"}]},
    "lines": {"type": "array", "items": {"$ref": "#/$defs/line"}}
  },
  "additionalProperties": false,
  "$defs": {
    "line": {
      "type": "object",
      "properties": {"amount": {"type": "number", "minimum": 0.5}},
      "additionalProperties": false
    }
  }
}"""
_CHART_SCHEMA = '{"type": "object", "properties": {"summary": {"type": "string"}}}'


def _response_format(name: str, schema: str) -> dict[str, object]:
    return {
        "type": "json_schema",
        "json_schema": {"name": name, "schema": json.loads(schema), "strict": True},
    }


def test_both_schemas_reach_the_http_body_unchanged_next_to_other_options() -> None:
    bodies: list[dict[str, object]] = []
    gateway = _wire_gateway(_wire_payload([]), bodies)

    gateway.ocr(
        _wire_request(
            document_schema=_INVOICE_SCHEMA,
            document_prompt=" Amounts are in EUR.\n",
            image_schema=_CHART_SCHEMA,
            image_min_size=200,
            confidence="block",
            table_format="html",
            extract_header=True,
        )
    )

    (body,) = bodies
    assert body == {
        "model": "ocr",
        "document": {"type": "document_url", "document_url": "https://example.test/report.pdf"},
        "table_format": "html",
        "extract_header": True,
        "include_blocks": True,
        "confidence_scores_granularity": "block",
        "image_min_size": 200,
        "document_annotation_format": _response_format("document_annotation", _INVOICE_SCHEMA),
        "document_annotation_prompt": " Amounts are in EUR.\n",
        "bbox_annotation_format": _response_format("image_annotation", _CHART_SCHEMA),
    }
    # Dictionary equality ignores the key order, which can change what the model returns.
    sent = cast("dict[str, dict[str, object]]", body["document_annotation_format"])
    assert json.dumps(sent["json_schema"]["schema"]) == json.dumps(json.loads(_INVOICE_SCHEMA))


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        ({}, {}),
        (
            {"document_schema": _CHART_SCHEMA},
            {"document_annotation_format": _response_format("document_annotation", _CHART_SCHEMA)},
        ),
        (
            {"image_schema": _CHART_SCHEMA},
            {"bbox_annotation_format": _response_format("image_annotation", _CHART_SCHEMA)},
        ),
    ],
)
def test_unused_annotation_options_send_nothing(
    options: dict[str, object], expected: dict[str, object]
) -> None:
    client = FakeClient(response_payload={"pages": []})

    MistralGateway("key", client_factory=FakeFactory([client])).ocr(_wire_request(**options))

    (call,) = client.ocr.calls
    assert {key: value for key, value in call.items() if "annotation" in key} == expected
    assert "include_image_base64" not in call


def test_annotations_survive_the_sdk_response_mapping_as_raw_json_text() -> None:
    gateway = _wire_gateway(dict(ANNOTATED_OCR_RESPONSE), [])

    result = gateway.ocr(_wire_request(document_schema=_CHART_SCHEMA, image_schema=_CHART_SCHEMA))

    assert result == ANNOTATED_OCR_RESPONSE


_ALICE_WAV = wav_bytes(fill=1)
_SAM_WAV = wav_bytes(fill=2)
_ALICE_CLIP = base64.b64encode(_ALICE_WAV).decode("ascii")
_SAM_CLIP = base64.b64encode(_SAM_WAV).decode("ascii")
_REFERENCES = (SpeakerReference("Alice", _ALICE_WAV), SpeakerReference("Sam Lee", _SAM_WAV))
# Stands for anything the SDK or the server may quote. A clip is too long for some messages.
_PRIVATE = "private-detail"


def _segment(speaker_id: str, start: float) -> dict[str, object]:
    return {
        "type": "transcription_segment",
        "text": f"Hello from {speaker_id}.",
        "start": start,
        "end": start + 1.5,
        "speaker_id": speaker_id,
    }


def _speaker_payload(**extra: object) -> dict[str, object]:
    return {
        "model": "voxtral-mini-transcribe-3",
        "text": "Hello.",
        "usage": {},
        "language": None,
        "segments": [
            _segment("Alice", 0.0),
            _segment("Sam Lee", 1.0),
            _segment("speaker_3", 2.0),
        ],
        **extra,
    }


def _speaker_request(
    tmp_path: Path,
    references: tuple[SpeakerReference, ...] = _REFERENCES,
    retries: int = 0,
    language: str | None = None,
) -> TranscriptionRequest:
    build = transcription_request_factory(
        model="voxtral-mini-transcribe-3",
        diarize=True,
        retries=retries,
        speaker_references=references,
    )
    return replace(build(local_source(make_audio(tmp_path, "call.mp3"))), language=language)


def test_named_speakers_reach_the_wire_as_one_json_part(tmp_path: Path) -> None:
    requests: list[httpx2.Request] = []

    def handle(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return httpx2.Response(200, json=_speaker_payload())

    result = _transport_gateway(handle).transcribe(_speaker_request(tmp_path))

    (request,) = requests
    (part,) = _multipart_parts(request, "speaker_references")
    assert part.get_content_type() == "application/json"
    assert part.get_filename() is None
    sent = json.loads(cast(bytes, part.get_payload(decode=True)))
    assert sent == {"Alice": _ALICE_CLIP, "Sam Lee": _SAM_CLIP}
    (audio,) = _multipart_parts(request, "file")
    assert audio.get_filename() == "call.mp3"
    assert audio.get_payload(decode=True) == (tmp_path / "call.mp3").read_bytes()
    for name, value in (("diarize", "true"), ("timestamp_granularities", "segment")):
        (option,) = _multipart_parts(request, name)
        assert option.get_content().strip() == value
    # The names of the recognized speakers belong to the transcript.
    assert result == _speaker_payload()


def test_calls_without_references_omit_the_field(tmp_path: Path) -> None:
    requests: list[httpx2.Request] = []

    def handle(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return httpx2.Response(200, json=_speaker_payload(speaker_references={"kept": "as is"}))

    result = _transport_gateway(handle).transcribe(_speaker_request(tmp_path, ()))

    (request,) = requests
    assert b"speaker_references" not in request.content
    assert result == _speaker_payload(speaker_references={"kept": "as is"})


def test_retries_send_the_clips_read_before_the_file_changed(tmp_path: Path) -> None:
    clip = make_wav(tmp_path, fill=1)
    references = read_speakers((f"Alice={clip}",))
    bodies: list[object] = []

    def handle(request: httpx2.Request) -> httpx2.Response:
        (part,) = _multipart_parts(request, "speaker_references")
        (audio,) = _multipart_parts(request, "file")
        bodies.append((part.get_payload(decode=True), audio.get_payload(decode=True)))
        if len(bodies) == 1:
            make_wav(tmp_path, fill=9)
            return httpx2.Response(503, headers={"Retry-After-Ms": "0"})
        return httpx2.Response(200, json=_speaker_payload())

    _transport_gateway(handle).transcribe(_speaker_request(tmp_path, references, retries=1))

    encoded = base64.b64encode(references[0].wav).decode("ascii")
    expected = json.dumps({"Alice": encoded}, separators=(",", ":")).encode("ascii")
    assert bodies == [(expected, (tmp_path / "call.mp3").read_bytes())] * 2


class _IgnoreAsyncioStartup(logging.Filter):
    _announcements = (
        ("selector_events.py", f"Using selector: {selectors.DefaultSelector.__name__}"),
        ("proactor_events.py", "Using proactor: IocpProactor"),
    )

    def filter(self, record: logging.LogRecord) -> bool:
        return not (
            record.name == "asyncio"
            and record.levelno == logging.DEBUG
            and (record.filename, record.getMessage()) in self._announcements
            and not record.exc_info
            and not record.exc_text
            and not record.stack_info
        )


@pytest.fixture
def diagnostics(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> Iterator[Callable[[], str]]:
    """Capture all warnings and all logs except asyncio's event loop startup announcements."""
    monkeypatch.setenv("MISTRAL_DEBUG", "1")
    caplog.set_level(logging.DEBUG)
    with (
        caplog.filtering(_IgnoreAsyncioStartup()),
        warnings.catch_warnings(record=True) as caught,
    ):
        warnings.simplefilter("always")
        yield lambda: caplog.text + "".join(str(warning.message) for warning in caught)


@pytest.mark.parametrize(
    ("source", "message", "other_source"),
    [
        (
            "selector_events.py",
            f"Using selector: {selectors.DefaultSelector.__name__}",
            "proactor_events.py",
        ),
        ("proactor_events.py", "Using proactor: IocpProactor", "selector_events.py"),
    ],
)
def test_diagnostics_ignore_only_asyncio_startup(
    diagnostics: Callable[[], str], source: str, message: str, other_source: str
) -> None:
    record = logging.LogRecord("asyncio", logging.DEBUG, source, 633, message, (), None)
    logging.getLogger(record.name).handle(record)
    assert diagnostics() == ""

    for change in (
        {"msg": f"{message} {_PRIVATE}"},
        {"filename": other_source},
        {"levelno": logging.INFO},
        {"name": "other"},
        {"exc_info": (ValueError, ValueError(_PRIVATE), None)},
        {"exc_text": _PRIVATE},
        {"stack_info": _PRIVATE},
    ):
        near_miss = logging.makeLogRecord(vars(record) | change)
        before = diagnostics()
        logging.getLogger(near_miss.name).handle(near_miss)
        assert diagnostics() != before, change


def _assert_private(text: str) -> None:
    for private in (_PRIVATE, _ALICE_CLIP[:64], _SAM_CLIP[:64], "speaker_references", "Sam Lee"):
        assert private not in text


def _refuse(status: int) -> Callable[[httpx2.Request], httpx2.Response]:
    def handle(request: httpx2.Request) -> httpx2.Response:
        body = request.content + _PRIVATE.encode()
        return httpx2.Response(status, content=body, headers={"x-echo": _PRIVATE})

    return handle


def _disconnect(failure: type[Exception]) -> Callable[[httpx2.Request], httpx2.Response]:
    def handle(request: httpx2.Request) -> httpx2.Response:
        try:
            raise ValueError(request.content, _PRIVATE)
        except ValueError as cause:
            raise failure(f"{_PRIVATE} {_ALICE_CLIP}") from cause

    return handle


def _malformed(request: httpx2.Request) -> httpx2.Response:
    return httpx2.Response(200, json=_speaker_payload(text=[_PRIVATE, _ALICE_CLIP]))


_TIMED_OUT = "The Mistral request timed out. Try again."
_NO_CONNECTION = "Could not connect to Mistral. Check your network and try again."


@pytest.mark.parametrize(
    ("handle", "language", "code", "status", "message"),
    [
        (_refuse(401), None, "api_error", 401, "Authentication failed."),
        (_refuse(413), None, "api_error", 413, "Mistral rejected the request (HTTP 413)."),
        (_refuse(422), None, "api_error", 422, "Invalid API request."),
        (_refuse(429), None, "api_error", 429, "Mistral rate limit reached."),
        (_refuse(503), None, "api_error", 503, "Mistral server error (HTTP 503)."),
        (_disconnect(httpx2.ReadTimeout), None, "api_error", None, _TIMED_OUT),
        (_disconnect(httpx2.ConnectError), None, "api_error", None, _NO_CONNECTION),
        (_disconnect(RuntimeError), None, "unexpected_error", None, "Unexpected failure."),
        (_malformed, None, "api_error", 200, "The Mistral API request failed."),
        (_malformed, [_PRIVATE], "unexpected_error", None, "Unexpected failure."),
    ],
    ids=["401", "413", "422", "429", "503", "read", "connect", "other", "response", "request"],
)
def test_reference_failures_hide_private_detail(
    tmp_path: Path,
    diagnostics: Callable[[], str],
    handle: Callable[[httpx2.Request], httpx2.Response],
    language: object,
    code: str,
    status: int | None,
    message: str,
) -> None:
    # The SDK validates the request itself, so a wrong type fails before anything is sent.
    request = _speaker_request(tmp_path, language=cast("str | None", language))

    with pytest.raises(MoxtralError) as raised:
        _transport_gateway(handle).transcribe(request)

    error = raised.value
    assert translate_exception(error) is error
    assert error_code(error) == code
    assert getattr(error, "status_code", None) == status
    assert str(error).startswith(message)
    assert "--debug" not in str(error)
    assert error.__cause__ is None
    assert error.__context__ is None
    _assert_private(repr(error) + format_debug_exception(error) + diagnostics())


@pytest.mark.parametrize(
    "handle", [_refuse(422), _disconnect(RuntimeError), _malformed], ids=["422", "other", "200"]
)
def test_failures_without_references_keep_their_detail(
    tmp_path: Path,
    diagnostics: Callable[[], str],
    handle: Callable[[httpx2.Request], httpx2.Response],
) -> None:
    with pytest.raises(Exception, match=_PRIVATE) as raised:
        _transport_gateway(handle).transcribe(_speaker_request(tmp_path, ()))

    assert not isinstance(raised.value, MoxtralError)
    assert _PRIVATE in format_debug_exception(raised.value)
    assert "Body: " in diagnostics()


def test_reference_errors_never_reach_global_telemetry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, diagnostics: Callable[[], str]
) -> None:
    provider = Mock(spec=trace.TracerProvider)
    start_span = provider.get_tracer.return_value.start_span
    monkeypatch.setattr(trace, "get_tracer_provider", lambda: provider)
    monkeypatch.setenv("MISTRAL_SDK_TELEMETRY", "global")

    def handle(request: httpx2.Request) -> httpx2.Response:
        message = _ALICE_CLIP[:64] if b"speaker_references" in request.content else "ordinary"
        return httpx2.Response(422, json={"object": "error", "message": message})

    gateway = _transport_gateway(handle)
    with pytest.raises(ApiError) as raised:
        gateway.transcribe(_speaker_request(tmp_path))
    assert raised.value.status_code == 422
    _assert_private(str(start_span.return_value.method_calls) + diagnostics())
    assert not start_span.called

    with pytest.raises(SDKError):
        gateway.transcribe(_speaker_request(tmp_path, ()))
    assert "ordinary" in str(start_span.return_value.add_event.call_args)


@pytest.mark.parametrize(
    "case", ["syntax", "usage", "model", "language", "empty", "no-text", "partial", "silent"]
)
def test_recovery_rejects_bad_transcripts_even_with_invalid_segments(
    tmp_path: Path, diagnostics: Callable[[], str], case: str
) -> None:
    payload = _speaker_payload(segments=[{"text": _PRIVATE}], extra=_ALICE_CLIP)
    if case == "no-text":
        del payload["text"]
    elif case == "partial":
        payload.update(text="", segments=[_segment("Alice", 1), {"text": "No times"}])
    elif case == "silent":
        payload.update(text="", segments=[{**_segment("Alice", 1), "text": " ", "speaker_id": 1}])
    elif case == "empty":
        payload["text"] = "  "
    elif case != "syntax":
        payload[case] = [_PRIVATE]
    body = json.dumps(payload) + ("!" if case == "syntax" else "")
    calls = 0

    def handle(request: httpx2.Request) -> httpx2.Response:
        nonlocal calls
        calls += 1
        return httpx2.Response(200, text=body, headers={"content-type": "application/json"})

    with pytest.raises(ApiError) as raised:
        _transport_gateway(handle).transcribe(_speaker_request(tmp_path, retries=1))
    assert calls == 1
    assert raised.value.status_code == 200
    _assert_private(format_debug_exception(raised.value) + diagnostics())


@pytest.mark.parametrize("stage", ["create", "enter", "dump", "shape", "exit"])
def test_client_failures_with_references_are_private(tmp_path: Path, stage: str) -> None:
    def fail_at(current: str) -> None:
        if stage == current:
            raise RuntimeError(_PRIVATE) from ValueError(_ALICE_CLIP)

    class Response(FakeResponse):
        def model_dump(self, **kwargs: object) -> object:
            fail_at("dump")
            return {1: _PRIVATE} if stage == "shape" else {"text": ""}

    @contextmanager
    def client() -> Generator[FakeClient, None, None]:
        fail_at("enter")
        fake = FakeClient(response_payload={})
        fake.audio.transcriptions.response = Response({})
        yield fake
        fail_at("exit")

    def factory(**kwargs: object) -> AbstractContextManager[FakeClient]:
        fail_at("create")
        return client()

    with pytest.raises(MoxtralError) as raised:
        MistralGateway("key", client_factory=factory).transcribe(_speaker_request(tmp_path))

    error = raised.value
    assert error_code(error) == "unexpected_error"
    assert error.__cause__ is None
    assert error.__context__ is None
    _assert_private(str(error) + "".join(traceback.format_exception(error)))


def test_successful_reference_call_logs_nothing(
    tmp_path: Path, diagnostics: Callable[[], str]
) -> None:
    def handle(request: httpx2.Request) -> httpx2.Response:
        # The SDK logs the model and this header through a logger of its own.
        return httpx2.Response(
            200,
            json=_speaker_payload(model=_PRIVATE),
            headers={"x-model-deprecation-timestamp": _PRIVATE},
        )

    gateway = _transport_gateway(handle)
    gateway.transcribe(_speaker_request(tmp_path))
    assert diagnostics() == ""

    # The same call without references logs as before, also after a private one.
    gateway.transcribe(_speaker_request(tmp_path, ()))
    assert f"The model {_PRIVATE} is deprecated" in diagnostics()
    assert "Body: " in diagnostics()


def test_default_client_gets_a_silent_logger_for_references(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MISTRAL_DEBUG", "1")
    clients = [FakeClient(response_payload={"text": ""}) for _ in range(2)]
    factory = FakeFactory(clients)
    monkeypatch.setattr("moxtral.mistral_client._DEFAULT_CLIENT_FACTORY", factory)
    gateway = MistralGateway("key")

    gateway.transcribe(_speaker_request(tmp_path))
    gateway.transcribe(_speaker_request(tmp_path, ()))

    private, ordinary = factory.calls
    logger = private.pop("debug_logger")
    assert not isinstance(logger, logging.Logger)
    assert cast(_DebugLogger, logger).debug("%s", _PRIVATE) is None
    assert private == ordinary == {"api_key": "key"}
    assert all(client.exited for client in clients)


def test_echoed_references_are_removed_from_the_response(tmp_path: Path) -> None:
    def handle(request: httpx2.Request) -> httpx2.Response:
        (part,) = _multipart_parts(request, "speaker_references")
        sent = cast(bytes, part.get_payload(decode=True)).decode("ascii")
        echo = {
            "speaker_references": json.loads(sent),
            "request": {"speaker_references": json.loads(sent), "id": "r-1"},
            "known": json.loads(sent),
            "events": [json.loads(sent), {"audio": _ALICE_CLIP, "name": "Alice"}],
            "note": f"got {sent}",
            "clips": {
                f"a {_ALICE_CLIP}": 1,
                f"a {_SAM_CLIP}": [f"data:audio/wav;base64,{_SAM_CLIP}", None, 0.5, True],
            },
            "speakers": {"Alice": 1.5, "Sam Lee": "present"},
        }
        return httpx2.Response(200, json=_speaker_payload(**echo))

    result = _transport_gateway(handle).transcribe(_speaker_request(tmp_path))

    assert result == _speaker_payload(
        request={"id": "r-1"},
        known={},
        events=[{}, {"audio": "[REDACTED]", "name": "Alice"}],
        note="got [REDACTED]",
        clips={
            "a [REDACTED]": 1,
            "a [REDACTED]#": ["data:audio/wav;base64,[REDACTED]", None, 0.5, True],
        },
        speakers={"Alice": 1.5, "Sam Lee": "present"},
    )


def test_audio_data_uri_maps_hide_names_after_the_sdk(tmp_path: Path) -> None:
    references = (SpeakerReference("PrivateAlias", _SAM_WAV), _REFERENCES[0])
    unrelated = {"Alice": "data:audio/wav;base64,SGVsbG8="}

    def handle(request: httpx2.Request) -> httpx2.Response:
        (part,) = _multipart_parts(request, "speaker_references")
        clips = json.loads(cast(bytes, part.get_payload(decode=True)))
        echo = {"PrivateAlias": "data:audio/wav;base64," + clips["PrivateAlias"]}
        extra = [echo, json.dumps(echo), json.dumps(json.dumps(echo)), unrelated]
        return httpx2.Response(200, json=_speaker_payload(extra=extra))

    result = _transport_gateway(handle).transcribe(_speaker_request(tmp_path, references))
    assert result == _speaker_payload(extra=[{}, "[REDACTED]", "[REDACTED]", unrelated])


def test_formatted_maps_and_clip_fragments_are_private(tmp_path: Path) -> None:
    hidden = 'Jörg "{青}"'
    wav = wav_bytes(fill=255)
    encoded = base64.b64encode(wav).decode()
    urlsafe = base64.urlsafe_b64encode(wav).decode().rstrip("=")
    references = (SpeakerReference(hidden, wav), _REFERENCES[0])

    def handle(request: httpx2.Request) -> httpx2.Response:
        (part,) = _multipart_parts(request, "speaker_references")
        clips = json.loads(cast(bytes, part.get_payload(decode=True)))
        pretty = json.dumps(clips, sort_keys=True, indent=2, ensure_ascii=False)
        spaced = json.dumps({hidden: urlsafe, "Alice": _ALICE_CLIP[:64]})
        escaped = json.dumps({hidden: encoded}).replace("/", r"\/")
        truncated = json.dumps({hidden: encoded[:64] + "..."})
        return httpx2.Response(
            200,
            json=_speaker_payload(
                text=f"Alice said {pretty}, then {spaced}.",
                extra=[
                    {pretty: f"prefix {encoded[:24]}..."},
                    {hidden: urlsafe, "Alice": _ALICE_CLIP[:64], "id": "keep"},
                    {f"key {urlsafe[:83]}": f"full {urlsafe}!"},
                    f"unpadded {encoded.rstrip('=')}, short {urlsafe[:96]}",
                    'Alice said {"Alice": "present"} and UklGR is a short string.',
                    f'keep {{"status": "[REDACTED]"}} beside {encoded[:16]}',
                    f"maps {escaped} and {truncated}",
                ],
            ),
        )

    result = _transport_gateway(handle).transcribe(_speaker_request(tmp_path, references))
    assert result == _speaker_payload(
        text="Alice said [REDACTED], then [REDACTED].",
        extra=[
            {"[REDACTED]": "prefix [REDACTED]..."},
            {"id": "keep"},
            {"key [REDACTED]": "full [REDACTED]!"},
            "unpadded [REDACTED], short [REDACTED]",
            'Alice said {"Alice": "present"} and UklGR is a short string.',
            'keep {"status": "[REDACTED]"} beside [REDACTED]',
            "maps [REDACTED] and [REDACTED]",
        ],
    )


@pytest.mark.parametrize("case", ["mime", "url", "escaped", "double", "cut", "cut-pair", "short"])
def test_wrapped_clips_and_incomplete_maps_are_private(tmp_path: Path, case: str) -> None:
    hidden = 'Jörg "{青}"'
    wav = wav_bytes(fill=255)
    references = (SpeakerReference(hidden, wav), _REFERENCES[0])
    encoded = base64.b64encode(wav).decode()
    wrapped = base64.encodebytes(wav).decode().rstrip()
    if case == "mime":
        echo = wrapped
    elif case == "url":
        echo = wrapped.replace("/", "_").replace("+", "-").replace("\n", "\r\n").rstrip("=")
    elif case == "escaped":
        echo = json.dumps({hidden: wrapped + "\n"}).replace("/", r"\/")
    elif case == "double":
        echo = json.dumps(json.dumps({hidden: wrapped}, indent=2).replace("/", r"\/"))
    elif case == "short":
        echo = "\r".join(encoded[i : i + 8] for i in range(0, len(encoded), 8))
    elif case == "cut":
        echo = json.dumps({hidden: encoded[:64]})[:-2]
    else:
        echo = json.dumps({"Alice": _ALICE_CLIP, hidden: encoded[:64]})[:-1]

    def handle(request: httpx2.Request) -> httpx2.Response:
        clips = {hidden: wrapped + "\n", "Alice": _ALICE_CLIP[:64] + "…"}
        return httpx2.Response(
            200,
            json=_speaker_payload(
                text=f"Before {echo}\nAfter this.",
                extra=[{f"key {echo}": [echo, clips]}],
            ),
        )

    result = _transport_gateway(handle).transcribe(_speaker_request(tmp_path, references))
    assert result == _speaker_payload(
        text="Before [REDACTED]\nAfter this.",
        extra=[{"key [REDACTED]": ["[REDACTED]", {}]}],
    )


def test_speaker_named_text_preserves_speech_after_a_clip_fragment(tmp_path: Path) -> None:
    segment = {**_segment("text", 0), "text": _ALICE_CLIP[:64] + " then more."}

    def handle(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            200,
            json=_speaker_payload(
                text=f"{_ALICE_CLIP[:64]} then speech.",
                segments=[segment],
                extra=[
                    {"text": _ALICE_CLIP[:64]},
                    {"text": _ALICE_CLIP[:64] + " (truncated)", "id": 7},
                    {"text": "ordinary", "other": _ALICE_CLIP[:64] + " (truncated)"},
                    json.dumps({"text": _ALICE_CLIP[:64] + " (truncated)"}),
                ],
            ),
        )

    references = (SpeakerReference("text", _ALICE_WAV),)
    result = _transport_gateway(handle).transcribe(_speaker_request(tmp_path, references))
    assert result == _speaker_payload(
        text="[REDACTED] then speech.",
        segments=[{**segment, "text": "[REDACTED] then more."}],
        extra=[
            {},
            {"id": 7},
            {"text": "ordinary", "other": "[REDACTED] (truncated)"},
            "[REDACTED]",
        ],
    )


@pytest.mark.parametrize(
    "fold", ["\r\n  ", "\n\t", r"\n  ", r"\r\n\t"], ids=["crlf", "tab", "esc", "both"]
)
def test_folded_clip_ends_before_speech(tmp_path: Path, fold: str) -> None:
    wav = wav_bytes(fill=0)
    encoded = base64.b64encode(wav).decode()
    assert encoded[80] == "A"
    wrapped = fold.join([encoded[:7], encoded[7:70], encoded[70:80]])
    speech = fold + "A caller speaks."

    def handle(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            200,
            json=_speaker_payload(
                text=f"Before {wrapped}{speech}",
                extra=[
                    f"{encoded[:80]}\nA caller speaks.",
                    f"{wrapped}{fold}{encoded[80:]} then more.",
                    f"{wrapped}{fold}{encoded[80:156]}\nAfter this.",
                    f"{wrapped}{fold}{encoded[80:156]} then speech.",
                ],
            ),
        )

    references = (SpeakerReference("X", wav),)
    result = _transport_gateway(handle).transcribe(_speaker_request(tmp_path, references))
    assert result == _speaker_payload(
        text="Before [REDACTED]" + speech,
        extra=[
            "[REDACTED]\nA caller speaks.",
            "[REDACTED] then more.",
            "[REDACTED]\nAfter this.",
            "[REDACTED] then speech.",
        ],
    )


def test_serialized_echo_preserves_unrelated_fields(tmp_path: Path) -> None:
    hidden = 'Jörg "{青}"'
    references = (SpeakerReference(hidden, _SAM_WAV),)
    mixed = {"id": 7, hidden: _SAM_CLIP[:64] + " (truncated)", "status": "ok"}

    def handle(request: httpx2.Request) -> httpx2.Response:
        echo = json.dumps(json.dumps(mixed, ensure_ascii=False))
        return httpx2.Response(200, json=_speaker_payload(extra=[echo]))

    result = _transport_gateway(handle).transcribe(_speaker_request(tmp_path, references))
    assert result["extra"] == [r'"{\"id\": 7, [REDACTED], \"status\": \"ok\"}"']


@pytest.mark.parametrize("case", ["plain", "quoted", "escaped"])
def test_map_cut_at_second_reference(tmp_path: Path, case: str) -> None:
    hidden = 'Jörg "{青}"'
    references = (_REFERENCES[0], SpeakerReference(hidden, _SAM_WAV))
    first = '{"Alice": "' + _ALICE_CLIP[:80] + '",\n  '
    second = json.dumps(hidden) + ': "' + _SAM_CLIP[:20]
    if case == "escaped":
        first = json.dumps(first)[:-1]
        second = json.dumps(second)[1:-1]
    cuts = [first + second[:i] for i in range(len(second) + 1)]
    if case == "quoted":
        cuts = [json.dumps(partial) for partial in cuts]

    def handle(request: httpx2.Request) -> httpx2.Response:
        echoes = [f"Before {echo}\nAfter this." for echo in cuts]
        return httpx2.Response(200, json=_speaker_payload(extra=echoes))

    result = _transport_gateway(handle).transcribe(_speaker_request(tmp_path, references))
    assert result["extra"] == ["Before [REDACTED]\nAfter this."] * len(cuts)


def test_reencoded_and_cut_echoes_are_private_after_the_sdk(tmp_path: Path) -> None:
    hidden = "J\u00f6rg/\U0001f600"
    references = (_REFERENCES[0], SpeakerReference(hidden, _SAM_WAV))
    key = r'"J\u00F6rg\/\uD83D\ude00"'
    assert json.loads(key) == hidden
    whole = f'{{{key}: "{_SAM_CLIP}", "id": 7}}'
    cut = f'{{"Alice": "{_ALICE_CLIP[:64]}", {key}: "{_SAM_CLIP[:9]}...'
    folded = f"[{_SAM_CLIP[:76]}\n{_SAM_CLIP[76:88]}]\nA caller speaks."

    def handle(request: httpx2.Request) -> httpx2.Response:
        texts = [whole, json.dumps(whole), cut, json.dumps(cut), folded]
        return httpx2.Response(200, json=_speaker_payload(text=folded, extra=texts))

    result = _transport_gateway(handle).transcribe(_speaker_request(tmp_path, references))
    speech = "[[REDACTED]]\nA caller speaks."
    assert result == _speaker_payload(
        text=speech,
        extra=[
            '[REDACTED], "id": 7}',
            r'[REDACTED], \"id\": 7}"',
            "[REDACTED]...",
            '[REDACTED]..."',
            speech,
        ],
    )


def test_nested_folds_preserve_speech_and_labels_after_the_sdk(tmp_path: Path) -> None:
    wav = _SAM_WAV[:57] + base64.b64decode("This") + _SAM_WAV[60:-30] + bytes(range(30))
    references = (SpeakerReference("PrivateAlias", wav), _REFERENCES[0])
    segment = {**_segment("Alice", 0), "text": "This call is over."}

    def handle(request: httpx2.Request) -> httpx2.Response:
        (part,) = _multipart_parts(request, "speaker_references")
        clip = json.loads(cast(bytes, part.get_payload(decode=True)))["PrivateAlias"]
        assert clip[76:80] == "This"
        nested = json.dumps({"PrivateAlias": clip[:76] + "..." + clip[-80:-40] + "\n" + clip[-40:]})
        middle = json.dumps(nested).replace(r"\"", r"\u0022")
        outer = json.dumps(middle).replace(r"\\u0022", r"\u005cu0022")
        mixed = json.dumps({"PrivateAlias": clip[:76], "Alice": [True]})
        return httpx2.Response(
            200,
            json=_speaker_payload(
                text=clip[:76] + "\nThis call is over.",
                segments=[segment],
                extra=[outer, mixed, clip[:76] + r"\u000A" + clip[76:88] + "]"],
            ),
        )

    result = _transport_gateway(handle).transcribe(_speaker_request(tmp_path, references))
    assert result == _speaker_payload(
        text="[REDACTED]\nThis call is over.",
        segments=[segment],
        extra=['"[REDACTED]"', '[REDACTED], "Alice": [true]}', "[REDACTED]]"],
    )


def test_redacted_keys_stay_distinct_without_growing_with_each_collision(tmp_path: Path) -> None:
    def handle(request: httpx2.Request) -> httpx2.Response:
        keys = {_ALICE_CLIP[:size]: size for size in range(32, 288)}
        return httpx2.Response(200, json=_speaker_payload(extra=keys))

    result = _transport_gateway(handle).transcribe(_speaker_request(tmp_path))
    extra = result["extra"]
    assert isinstance(extra, dict)
    assert list(extra.values()) == list(range(32, 288))
    assert all(len(key) < 32 for key in extra)


def test_overlapping_private_calls_restore_diagnostics_after_failures(
    tmp_path: Path, diagnostics: Callable[[], str]
) -> None:
    first_inside = Event()
    second_inside = Event()
    first_done = Event()
    request = _speaker_request(tmp_path)
    log = logging.getLogger("moxtral-test")
    previous = logging.root.manager.disable
    filters = warnings.filters

    def second(**kwargs: object) -> FakeClient:
        second_inside.set()
        assert first_done.wait(5)
        log.error(_PRIVATE)
        warnings.warn(_PRIVATE, stacklevel=1)
        raise RuntimeError(_PRIVATE)

    def first(**kwargs: object) -> FakeClient:
        # A serialized gateway may defer the second call until this one exits.
        first_inside.set()
        second_inside.wait(0.25)
        raise KeyboardInterrupt

    def run_first() -> None:
        try:
            with pytest.raises(KeyboardInterrupt):
                MistralGateway("key", client_factory=first).transcribe(request)
        finally:
            first_done.set()

    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(run_first)
            assert first_inside.wait(5)
            with pytest.raises(MoxtralError):
                MistralGateway("key", client_factory=second).transcribe(request)
            pending.result()
        assert diagnostics() == ""
        assert logging.root.manager.disable == previous
        assert warnings.filters is filters
    finally:
        logging.disable(previous)
        warnings.filters = filters


def test_interrupt_during_a_reference_call_propagates(
    tmp_path: Path, diagnostics: Callable[[], str]
) -> None:
    interrupt = KeyboardInterrupt()

    def handle(request: httpx2.Request) -> httpx2.Response:
        raise interrupt

    with pytest.raises(KeyboardInterrupt) as raised:
        _transport_gateway(handle).transcribe(_speaker_request(tmp_path))

    assert raised.value is interrupt
    assert diagnostics() == ""
    logging.getLogger("moxtral-test").warning("logging works again")
    assert "logging works again" in diagnostics()


def test_matching_word_in_an_echoed_pair_is_private(tmp_path: Path) -> None:
    word = "Thisdiagnose"  # Twelve clip symbols that also read as a word.
    silence = wav_bytes(fill=3)
    wav = silence[:57] + base64.b64decode(word) + silence[66:]
    references = (SpeakerReference("PrivateAlias", wav), _REFERENCES[0])

    def handle(request: httpx2.Request) -> httpx2.Response:
        (part,) = _multipart_parts(request, "speaker_references")
        clip = json.loads(cast(bytes, part.get_payload(decode=True)))["PrivateAlias"]
        assert clip[76:88] == word
        echo = {"PrivateAlias": f"{clip[:76]}\n{word}: see diagnostic"}
        extra = [echo, json.dumps(echo), json.dumps(json.dumps(echo))]
        return httpx2.Response(200, json=_speaker_payload(extra=extra))

    result = _transport_gateway(handle).transcribe(_speaker_request(tmp_path, references))
    cut = '[REDACTED]: see diagnostic"}'
    assert result == _speaker_payload(extra=[{}, cut, json.dumps(cut)[1:]])


def test_short_folds_and_successive_markers_in_echoed_pairs_are_private(tmp_path: Path) -> None:
    word = "Thisdiagnose"
    silence = wav_bytes(fill=3)
    wav = silence[:57] + base64.b64decode(word) + silence[66:]
    references = (SpeakerReference("PrivateAlias", wav), *_REFERENCES)

    def handle(request: httpx2.Request) -> httpx2.Response:
        (part,) = _multipart_parts(request, "speaker_references")
        clip = json.loads(cast(bytes, part.get_payload(decode=True)))["PrivateAlias"]
        short = json.dumps({"PrivateAlias": f"{clip[:76]}\n{word[:3]}: see diagnostic"})
        markers = f'{{"PrivateAlias": "{clip[:76]}", "Alice": [...], "Sam Lee": […]}}'
        extra = [short, json.dumps(short), markers, json.dumps(markers)]
        return httpx2.Response(200, json=_speaker_payload(extra=extra))

    result = _transport_gateway(handle).transcribe(_speaker_request(tmp_path, references))
    cut = '[REDACTED]: see diagnostic"}'
    kept = "[REDACTED] [...], [REDACTED] […]}"
    nested = [json.dumps(text)[1:] for text in (cut, kept)]
    assert result == _speaker_payload(extra=[cut, nested[0], kept, nested[1]])
