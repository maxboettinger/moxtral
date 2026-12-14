from __future__ import annotations

import json
import struct
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, cast

import pytest
from click.testing import CliRunner, Result

import moxtral.cli.ocr as ocr_cli
import moxtral.cli.transcribe as transcribe_cli
from moxtral.cli.main import cli
from moxtral.config import ConfigStore
from moxtral.models import JSONMapping, JSONValue, OcrRequest, TranscriptionRequest
from moxtral.storage import ResultStore

SAVE_TIME = datetime(2025, 1, 2, 3, 4, 5, 678901, tzinfo=UTC)
SAVE_STAMP = "20250102T030405.678901Z"
OCR_RESPONSE: JSONMapping = {
    "model": "mistral-ocr-latest",
    "pages": [
        {
            "index": 0,
            "header": "Header",
            "markdown": "# Readable OCR\n\nHello from OCR.",
            "footer": "Footer",
        }
    ],
}
# A real response to a synthetic invoice (mistral-ocr-latest, 14 December 2026), with the
# Markdown shortened and the third image, the scores and the blocks left out.
ANNOTATED_OCR_RESPONSE: JSONMapping = {
    "pages": [
        {
            "index": 0,
            "markdown": (
                "# Invoice SAMPLE-1042\n\nTotal: 59.90 EUR\n\n"
                "![img-0.jpeg](img-0.jpeg)\n\nQ1\n\n![img-1.jpeg](img-1.jpeg)\n\nQ2"
            ),
            "images": [
                {
                    "id": "img-0.jpeg",
                    "top_left_x": 128,
                    "top_left_y": 537,
                    "bottom_right_x": 204,
                    "bottom_right_y": 627,
                    "image_base64": None,
                    "image_annotation": (
                        '{"image_type": "solid color image", "summary": "The image is a '
                        "completely solid dark blue (navy) rectangle with no discernible "
                        'objects, text, patterns, or features."}'
                    ),
                },
                {
                    "id": "img-1.jpeg",
                    "top_left_x": 245,
                    "top_left_y": 465,
                    "bottom_right_x": 320,
                    "bottom_right_y": 627,
                    "image_base64": None,
                    "image_annotation": (
                        '{"image_type": "solid color", "summary": "A plain teal/turquoise '
                        'solid color image with no discernible objects, text, or features."}'
                    ),
                },
            ],
            "header": None,
            "footer": None,
            "dimensions": {"dpi": 87, "height": 1018, "width": 719},
        }
    ],
    "model": "mistral-ocr-latest",
    "document_annotation": (
        '{"invoice_number": "SAMPLE-1042", "total": 59.90, "currency": "EUR", "due_date": null}'
    ),
    "usage_info": {"pages_processed": 1, "doc_size_bytes": 9480},
}
TRANSCRIPTION_RESPONSE: JSONMapping = {
    "model": "voxtral-mini-latest",
    "text": "Hello from audio.",
}

CommandName = Literal["ocr", "transcribe"]


@dataclass
class FakeGateway:
    operation: CommandName
    response: JSONMapping
    failures: dict[str, BaseException] = field(default_factory=dict)
    requests: list[OcrRequest | TranscriptionRequest] = field(default_factory=list)

    def ocr(self, request: OcrRequest) -> JSONMapping:
        assert self.operation == "ocr"
        return self._respond(request)

    def transcribe(self, request: TranscriptionRequest) -> JSONMapping:
        assert self.operation == "transcribe"
        return self._respond(request)

    def _respond(self, request: OcrRequest | TranscriptionRequest) -> JSONMapping:
        self.requests.append(request)
        error = self.failures.get(request.source.value)
        if error is not None:
            raise error
        return self.response


class FakeSdkError(Exception):
    def __init__(self, status_code: int | None, secret: str) -> None:
        super().__init__(f"private response body containing {secret}")
        self.status_code = status_code
        self.message = f"private SDK message containing {secret}"
        self.body = {"detail": f"private body containing {secret}"}


@dataclass(frozen=True)
class Harness:
    operation: CommandName
    runner: CliRunner
    config_path: Path
    output_root: Path
    gateway: FakeGateway
    api_keys: list[str]

    def invoke(
        self,
        *arguments: str,
        env: dict[str, str] | None = None,
    ) -> Result:
        invocation_env = {"MISTRAL_API_KEY": ""}
        if env is not None:
            invocation_env.update(env)
        return self.runner.invoke(
            cli,
            ["--config", str(self.config_path), self.operation, *arguments],
            env=invocation_env,
        )


@pytest.fixture(autouse=True)
def isolated_home(
    request: pytest.FixtureRequest,
    tmp_path_factory: pytest.TempPathFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Point the home directory at a temporary one so no test touches the real ~/.moxtral.

    It is tmp_path for tests that use tmp_path. The others get a unique path that is only
    created if something writes there, because a directory per test slows the suite.
    """
    if "tmp_path" in request.fixturenames:
        home = request.getfixturevalue("tmp_path")
    else:
        home = tmp_path_factory.getbasetemp() / f"home-{uuid.uuid4().hex}"
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.delenv("MISTRAL_API_KEY", raising=False)
    monkeypatch.delenv("MOXTRAL_HOME", raising=False)


@pytest.fixture
def harness(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, operation: CommandName) -> Harness:
    config_path = tmp_path / "config.toml"
    ConfigStore(config_path).set("api-key", "config-secret")
    output_root = tmp_path / "results"
    module = ocr_cli if operation == "ocr" else transcribe_cli
    response = OCR_RESPONSE if operation == "ocr" else TRANSCRIPTION_RESPONSE
    gateway = FakeGateway(operation, response)
    api_keys: list[str] = []

    def gateway_factory(api_key: str) -> FakeGateway:
        api_keys.append(api_key)
        return gateway

    monkeypatch.setattr(module, "create_gateway", gateway_factory)
    monkeypatch.setattr(
        module,
        "create_result_store",
        lambda: ResultStore(base_dir=output_root, clock=lambda: SAVE_TIME),
    )
    return Harness(
        operation=operation,
        runner=CliRunner(),
        config_path=config_path,
        output_root=output_root,
        gateway=gateway,
        api_keys=api_keys,
    )


def parse_ndjson(output: str) -> list[dict[str, JSONValue]]:
    lines = output.splitlines()
    assert all(line == line.encode("ascii", "strict").decode("ascii") for line in lines)
    return [cast("dict[str, JSONValue]", json.loads(line)) for line in lines]


def make_pdf(tmp_path: Path, name: str = "sample.pdf") -> Path:
    path = tmp_path / name
    path.write_bytes(b"%PDF-1.7\n" + name.encode())
    return path


def make_audio(tmp_path: Path, name: str = "sample.mp3") -> Path:
    path = tmp_path / name
    path.write_bytes(b"ID3\x04\x00\x00" + name.encode())
    return path


def wav_chunk(chunk_id: bytes, body: bytes) -> bytes:
    """One RIFF chunk, padded to an even length."""
    pad = b"\x00" if len(body) % 2 else b""
    return chunk_id + struct.pack("<I", len(body)) + body + pad


def wav_bytes(
    frames: int = 24_000,
    *,
    rate: int = 8_000,
    channels: int = 1,
    width: int = 2,
    fill: int = 0,
    tag: int = 1,
    bits: int | None = None,
    before: tuple[bytes, ...] = (),
    after: tuple[bytes, ...] = (),
    data_size: int | None = None,
    trim: int = 0,
) -> bytes:
    """Build a synthetic WAV. The defaults give 3 seconds of PCM silence.

    `before` and `after` are ready-made chunks around the data chunk, `data_size` overrides
    the size the data chunk header claims and `trim` cuts bytes off the end of the file.
    """
    pcm = bytes([fill]) * (frames * channels * width)
    declared_bits = width * 8 if bits is None else bits
    fmt = struct.pack(
        "<HHIIHH",
        tag,
        channels,
        rate,
        (rate * channels * width) & 0xFFFFFFFF,
        (channels * width) & 0xFFFF,
        declared_bits,
    )
    size = len(pcm) if data_size is None else data_size
    data = b"data" + struct.pack("<I", size) + pcm + (b"\x00" if len(pcm) % 2 else b"")
    body = b"WAVE" + wav_chunk(b"fmt ", fmt) + b"".join(before) + data + b"".join(after)
    wav = b"RIFF" + struct.pack("<I", len(body)) + body
    return wav[: len(wav) - trim] if trim else wav


def make_wav(tmp_path: Path, name: str = "ref.wav", **options: Any) -> Path:
    path = tmp_path / name
    path.write_bytes(wav_bytes(**options))
    return path
