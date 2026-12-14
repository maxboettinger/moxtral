from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import pytest

from moxtral.cli.common import (
    candidate_secrets,
    read_option_file,
    redact_result,
    report_error,
    safe_terminal_text,
)
from moxtral.config import ConfigStore
from moxtral.errors import ConfigError, InputError
from moxtral.models import ApiResult, InputSource, Operation, SourceKind


def empty_strings() -> list[str]:
    return []


@dataclass
class RecordingConsoles:
    stdout: list[str] = field(default_factory=empty_strings)
    stderr: list[str] = field(default_factory=empty_strings)

    def write_stdout(self, payload: str) -> None:
        self.stdout.append(payload)

    def write_stderr(self, payload: str) -> None:
        self.stderr.append(payload)


@dataclass(frozen=True)
class FakeContext:
    config_path: Path
    debug: bool
    consoles: RecordingConsoles


def test_candidate_secrets_collects_environment_and_configured_keys(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "config.toml"
    ConfigStore(config_path).set("api-key", "configured-secret")
    monkeypatch.setenv("MISTRAL_API_KEY", "environment-secret")

    assert candidate_secrets(config_path) == (
        "environment-secret",
        "configured-secret",
    )


def test_candidate_secrets_ignores_config_error_during_input_reporting(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "config.toml"
    config_path.write_text("api_key = [", encoding="utf-8")
    monkeypatch.setenv("MISTRAL_API_KEY", "environment-secret")

    assert candidate_secrets(config_path) == ("environment-secret",)


@pytest.mark.parametrize("invalid", ["unknown = 1", "config_version = 2"])
def test_candidate_secrets_keeps_the_stored_key_of_an_invalid_config(
    tmp_path: Path, invalid: str
) -> None:
    config_path = tmp_path / "config.toml"
    config_path.write_text(f'api_key = "configured-secret"\n{invalid}\n', encoding="utf-8")

    assert candidate_secrets(config_path) == ("configured-secret",)


def test_safe_terminal_text_redacts_before_sanitizing_control_key() -> None:
    secret = "abc\rdef"

    result = safe_terminal_text(f"prefix {secret} suffix", (secret,))

    assert result == "prefix [REDACTED] suffix"
    assert "abcdef" not in result


def test_safe_terminal_text_redacts_secret_split_by_terminal_controls() -> None:
    secret = "mistral-secret-key"
    payload = "mistral-\x1b[31msecret-key"

    result = safe_terminal_text(f"prefix {payload} suffix", (secret,))

    assert result == "prefix [REDACTED] suffix"
    assert secret not in result


def test_report_error_redacts_secret_split_by_controls_in_source_and_error(
    tmp_path: Path,
) -> None:
    secret = "mistral-secret-key"
    payload = "mistral-\x1b[31msecret-key"
    consoles = RecordingConsoles()
    context = FakeContext(tmp_path / "config.toml", False, consoles)

    report_error(
        context,
        ConfigError(f"failed for {payload}"),
        secrets=(secret,),
        setup_debug_context="setting up test",
        source_debug_prefix="Test source",
        source=f"https://example.test/{payload}.mp3",
    )

    output = "".join(consoles.stderr)
    assert secret not in output
    assert output.count("[REDACTED]") == 2


def test_redact_result_recursively_cleans_source_keys_and_values() -> None:
    secret = "private-key"
    result = ApiResult(
        operation=Operation.TRANSCRIPTION,
        source=InputSource(
            kind=SourceKind.FILE,
            value=f"/audio/{secret}.mp3",
            filename=f"{secret}.mp3",
            path=Path(f"/audio/{secret}.mp3"),
        ),
        request_metadata={
            f"request-{secret}": [
                secret,
                {"nested": f"value-{secret}"},
            ],
        },
        response={
            secret: "first",
            f"{secret}{secret}": f"response-{secret}",
        },
        created_at=datetime(2025, 1, 2, tzinfo=UTC),
    )

    safe_result = redact_result(result, (secret,))

    assert secret not in repr(safe_result)
    assert safe_result.source.value == "/audio/[REDACTED].mp3"
    assert safe_result.source.path == Path("/audio/[REDACTED].mp3")
    assert safe_result.request_metadata == {
        "request-[REDACTED]": [
            "[REDACTED]",
            {"nested": "value-[REDACTED]"},
        ]
    }
    assert safe_result.response == {
        "[REDACTED]": "first",
        "[REDACTED][REDACTED]": "response-[REDACTED]",
    }


@pytest.mark.parametrize(("prefix", "offset"), [(b"", 8), (b"\xef\xbb\xbf", 11)])
def test_read_option_file_names_the_offset_of_invalid_utf8(
    tmp_path: Path, prefix: bytes, offset: int
) -> None:
    path = tmp_path / "schema.json"
    path.write_bytes(prefix + b"private \xff")

    with pytest.raises(InputError) as raised:
        read_option_file("--document-schema", path)

    assert str(raised.value) == (
        f"--document-schema requires a UTF-8 file, but byte offset {offset} is invalid."
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('{"a":  "caf\\u00e9", "n": 59.90}', '{"a":  "caf\\u00e9", "n": 59.90}'),
        ('{"n": 59.90,  "a": "k\\u0065y-1 \\ud800"}', '{"n": 59.90,  "a": "[REDACTED] \\ud800"}'),
        ('"\\\\\\"k\\u0065y-1\\\\"', '"\\\\\\"[REDACTED]\\\\"'),
        ('{"a": "key-1", "b": ', '{"a": "[REDACTED]", "b": '),
        ("[" * 100_000, "[" * 100_000),
    ],
    ids=["unchanged", "escaped", "quotes", "invalid", "nested"],
)
def test_redact_result_decodes_the_strings_of_an_annotation(text: str, expected: str) -> None:
    result = ApiResult(
        operation=Operation.OCR,
        source=InputSource(kind=SourceKind.URL, value="https://example.test/a", filename="a"),
        request_metadata={},
        response={
            "document_annotation": text,
            "pages": [{"images": [{"image_annotation": text}], "markdown": "k\\u0065y-1"}],
        },
        created_at=datetime(2025, 1, 2, tzinfo=UTC),
    )

    assert redact_result(result, ("key-1",)).response == {
        "document_annotation": expected,
        "pages": [{"images": [{"image_annotation": expected}], "markdown": "k\\u0065y-1"}],
    }


def test_read_option_file_names_the_cause_without_the_path(tmp_path: Path) -> None:
    with pytest.raises(InputError) as raised:
        read_option_file("--document-schema", tmp_path / "missing.json")

    assert str(raised.value) == (
        "--document-schema could not read the file: No such file or directory."
    )
