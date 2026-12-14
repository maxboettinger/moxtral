from __future__ import annotations

import inspect
import json
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager
from email import policy
from email.message import MIMEPart
from email.parser import BytesParser
from io import BufferedReader
from pathlib import Path
from types import TracebackType
from typing import Self, cast
from urllib.parse import parse_qs

import httpx2
import pytest
from conftest import ANNOTATED_OCR_RESPONSE
from mistralai.client import Mistral
from mistralai.client.errors import SDKError
from mistralai.client.utils.retries import RetryConfig

from moxtral.errors import ApiError, error_code, format_debug_exception, translate_exception
from moxtral.mistral_client import (
    MistralGateway,
    _retry_config,
)
from moxtral.models import (
    InputSource,
    OcrRequest,
    OcrSourceKind,
    SourceKind,
    TranscriptionRequest,
    ocr_request_factory,
    transcription_request_factory,
)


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
    def factory(*, api_key: str) -> Generator[Mistral, None, None]:
        with (
            httpx2.Client(transport=httpx2.MockTransport(handle)) as http_client,
            Mistral(api_key=api_key, client=http_client) as client,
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
