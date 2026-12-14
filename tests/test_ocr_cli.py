from __future__ import annotations

import copy
import json
import os
import signal
from pathlib import Path
from typing import cast

import pytest
from click.testing import CliRunner
from conftest import (
    ANNOTATED_OCR_RESPONSE,
    OCR_RESPONSE,
    SAVE_STAMP,
    CommandName,
    FakeGateway,
    FakeSdkError,
    Harness,
    make_pdf,
    parse_ndjson,
)

import moxtral.cli.ocr as ocr_cli
from moxtral.cli.main import cli
from moxtral.config import ConfigStore
from moxtral.errors import ConfigError
from moxtral.models import JSONMapping, JSONValue, OcrRequest
from moxtral.storage import ResultStore


@pytest.fixture
def operation() -> CommandName:
    return "ocr"


def test_help_describes_sources_options_and_defaults() -> None:
    result = CliRunner().invoke(cli, ["ocr", "--help"])

    assert result.exit_code == 0
    assert "SOURCE..." in result.stdout
    for option in (
        "--model",
        "--pages",
        "--table-format",
        "--extract-header",
        "--extract-footer",
        "--include-images",
        "--image-limit",
        "--image-min-size",
        "--include-blocks",
        "--confidence",
        "--document-schema",
        "--document-prompt",
        "--image-schema",
        "--output-dir",
        "--format",
        "--timeout",
        "--stdout",
    ):
        assert option in result.stdout
    assert "mistral-ocr-latest" in result.stdout
    assert "inline" in result.stdout
    assert "both" in result.stdout
    assert "300" in result.stdout


def test_ascii_stdout_replaces_unencodable_text_but_preserves_saved_markdown(
    harness: Harness, tmp_path: Path
) -> None:
    source = make_pdf(tmp_path)
    harness.gateway.response = {"pages": [{"index": 0, "markdown": "text é中"}]}

    result = CliRunner(charset="ascii").invoke(
        cli, ["--config", str(harness.config_path), "ocr", "--stdout", str(source)]
    )

    assert result.exit_code == 0, result.exception
    assert b"text ??" in result.stdout_bytes
    saved = next((harness.output_root / "ocr").glob("*.md"))
    assert "text é中" in saved.read_text(encoding="utf-8")


def test_local_pdf_defaults_save_both_readable_markdown_and_json(
    harness: Harness,
    tmp_path: Path,
) -> None:
    source = make_pdf(tmp_path)

    result = harness.invoke(str(source))

    assert result.exit_code == 0, result.output
    assert len(harness.gateway.requests) == 1
    request = harness.gateway.requests[0]
    assert request.source.path == source
    assert request.model == "mistral-ocr-latest"
    assert isinstance(request, OcrRequest)
    assert request.pages is None
    assert request.table_format is None
    assert request.extract_header is False
    assert request.extract_footer is False
    assert request.include_images is False
    assert request.image_limit is None
    assert request.image_min_size is None
    assert request.include_blocks is False
    assert request.confidence is None
    assert request.timeout_ms == 300_000

    markdown_path = harness.output_root / "ocr" / f"{SAVE_STAMP}-sample.pdf.md"
    json_path = harness.output_root / "ocr" / f"{SAVE_STAMP}-sample.pdf.json"
    assert markdown_path.exists()
    assert json_path.exists()
    markdown = markdown_path.read_text(encoding="utf-8")
    assert "# OCR Result" in markdown
    assert "# Readable OCR" in markdown
    envelope = cast(dict[str, object], json.loads(json_path.read_text("utf-8")))
    assert envelope["schema_version"] == 1
    assert cast(dict[str, object], envelope["source"])["kind"] == "file"
    assert cast(dict[str, object], envelope["request"])["model"] == ("mistral-ocr-latest")
    assert str(markdown_path) in result.stderr
    assert str(json_path) in result.stderr
    assert f"Processing: {source}" in result.stderr
    assert "1 succeeded, 0 failed" in result.stderr
    assert result.stdout == ""
    assert harness.api_keys == ["config-secret"]


@pytest.mark.parametrize(
    ("url", "expected_document"),
    [
        (
            "https://example.test/files/report.pdf?download=1",
            {"type": "document_url", "document_url": "unused"},
        ),
        (
            "https://example.test/files/scan.png",
            {"type": "image_url", "image_url": "unused"},
        ),
    ],
)
def test_url_source_kind_reaches_gateway_request(
    harness: Harness,
    url: str,
    expected_document: dict[str, str],
) -> None:
    result = harness.invoke(url)

    assert result.exit_code == 0
    request = harness.gateway.requests[0]
    assert request.source.value == url
    assert request.source.kind.value == "url"
    expected_type = expected_document["type"].removesuffix("_url")
    assert request.source.ocr_kind.value == expected_type


def test_every_ocr_api_option_maps_exactly(
    harness: Harness,
    tmp_path: Path,
) -> None:
    source = make_pdf(tmp_path)

    result = harness.invoke(
        str(source),
        "--model",
        "custom-ocr",
        "--pages",
        "0, 2-4",
        "--table-format",
        "html",
        "--extract-header",
        "--extract-footer",
        "--include-images",
        "--image-limit",
        "7",
        "--image-min-size",
        "128",
        "--include-blocks",
        "--confidence",
        "word",
        "--timeout",
        "1.2341",
    )

    assert result.exit_code == 0, result.output
    request = harness.gateway.requests[0]
    assert isinstance(request, OcrRequest)
    assert request.model == "custom-ocr"
    assert request.pages == "0,2-4"
    assert request.table_format == "html"
    assert request.extract_header is True
    assert request.extract_footer is True
    assert request.include_images is True
    assert request.image_limit == 7
    assert request.image_min_size == 128
    assert request.include_blocks is True
    assert request.confidence == "word"
    assert request.timeout_ms == 1235


def test_stdout_is_exact_nonwrapping_markdown_and_still_persists(
    harness: Harness,
    tmp_path: Path,
) -> None:
    long_line = "x" * 200
    harness.gateway.response = {
        "pages": [{"index": 0, "markdown": long_line}],
    }
    source = make_pdf(tmp_path)

    result = harness.invoke(str(source), "--stdout", "--format", "md")

    saved = next((harness.output_root / "ocr").glob("*.md"))
    assert result.exit_code == 0
    assert result.stdout == saved.read_text(encoding="utf-8")
    assert long_line in result.stdout
    assert result.stderr


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (("--pages", "3-1"), "ascending"),
        (("--image-limit", "-1"), "nonnegative"),
        (("--image-min-size", "-1"), "nonnegative"),
        (("--image-limit", "1"), "require --include-images or --image-schema"),
        (("--image-min-size", "1"), "require --include-images or --image-schema"),
        (("--timeout", "0"), "greater than zero"),
        (("--timeout", "nan"), "finite"),
        (("--timeout", "inf"), "finite"),
    ],
)
def test_invalid_options_fail_without_gateway_call(
    harness: Harness,
    tmp_path: Path,
    arguments: tuple[str, ...],
    message: str,
) -> None:
    source = make_pdf(tmp_path)

    result = harness.invoke(str(source), *arguments)

    assert result.exit_code != 0
    assert message in result.stderr
    assert harness.gateway.requests == []
    assert harness.api_keys == []


@pytest.mark.parametrize(
    ("source", "message"),
    [
        ("missing.pdf", "does not exist"),
        ("ftp://example.test/file.pdf", "unsupported"),
        ("https://", "valid authority"),
        ("https://example.test:bad/file.pdf", "invalid"),
    ],
)
def test_invalid_source_fails_without_gateway_call(
    harness: Harness,
    source: str,
    message: str,
) -> None:
    result = harness.invoke(source)

    assert result.exit_code == 1
    assert message in result.stderr
    assert harness.gateway.requests == []
    assert harness.api_keys == []
    assert "0 succeeded, 1 failed" in result.stderr


@pytest.mark.parametrize(
    ("source_exists", "arguments", "message", "exit_code"),
    [
        (False, (), "does not exist", 1),
        (True, ("--pages", "4-2"), "ascending", 2),
    ],
)
def test_invalid_input_is_reported_before_missing_api_key_or_runtime_creation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    source_exists: bool,
    arguments: tuple[str, ...],
    message: str,
    exit_code: int,
) -> None:
    source = tmp_path / "source.pdf"
    if source_exists:
        source.write_bytes(b"%PDF-1.7\n")
    gateway_factory_called = False

    def gateway_factory(api_key: str) -> FakeGateway:
        nonlocal gateway_factory_called
        gateway_factory_called = True
        pytest.fail(f"unexpected runtime creation for {len(api_key)} byte key")

    monkeypatch.setattr(ocr_cli, "create_gateway", gateway_factory)

    result = CliRunner().invoke(
        cli,
        [
            "--config",
            str(tmp_path / "missing-config.toml"),
            "ocr",
            str(source),
            *arguments,
        ],
        env={"MISTRAL_API_KEY": ""},
    )

    assert result.exit_code == exit_code
    assert message in result.stderr
    assert "No API key configured" not in result.stderr
    assert gateway_factory_called is False


@pytest.mark.parametrize("debug", [False, True])
def test_pre_runtime_invalid_source_redacts_environment_api_key(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    debug: bool,
) -> None:
    secret = "environment-invalid-source-secret"
    source = tmp_path / f"missing-{secret}.pdf"

    def fail_gateway_factory(api_key: str) -> FakeGateway:
        pytest.fail(f"unexpected runtime creation for {len(api_key)} byte key")

    monkeypatch.setattr(ocr_cli, "create_gateway", fail_gateway_factory)
    arguments = ["--debug"] if debug else []
    result = CliRunner().invoke(
        cli,
        [
            *arguments,
            "--config",
            str(tmp_path / "missing-config.toml"),
            "ocr",
            str(source),
        ],
        env={"MISTRAL_API_KEY": secret},
    )

    assert result.exit_code == 1
    assert "does not exist" in result.stderr
    assert secret not in result.stderr
    assert "[REDACTED]" in result.stderr
    assert ("Traceback" in result.stderr) is debug


@pytest.mark.parametrize("debug", [False, True])
def test_pre_runtime_invalid_source_redacts_configured_api_key(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    debug: bool,
) -> None:
    secret = "configured-invalid-source-secret"
    config_path = tmp_path / "config.toml"
    ConfigStore(config_path).set("api-key", secret)
    source = tmp_path / f"missing-{secret}.pdf"

    def fail_gateway_factory(api_key: str) -> FakeGateway:
        pytest.fail(f"unexpected runtime creation for {len(api_key)} byte key")

    monkeypatch.setattr(ocr_cli, "create_gateway", fail_gateway_factory)
    arguments = ["--debug"] if debug else []
    result = CliRunner().invoke(
        cli,
        [
            *arguments,
            "--config",
            str(config_path),
            "ocr",
            str(source),
        ],
        env={"MISTRAL_API_KEY": ""},
    )

    assert result.exit_code == 1
    assert "does not exist" in result.stderr
    assert secret not in result.stderr
    assert "[REDACTED]" in result.stderr
    assert ("Traceback" in result.stderr) is debug


def test_redaction_precedes_terminal_sanitization_for_control_character_key(
    tmp_path: Path,
) -> None:
    secret = "abc\rdef"
    normalized_secret = "abcdef"
    source = tmp_path / f"missing-{secret}.pdf"

    result = CliRunner().invoke(
        cli,
        [
            "--debug",
            "--config",
            str(tmp_path / "missing-config.toml"),
            "ocr",
            str(source),
        ],
        env={"MISTRAL_API_KEY": secret},
    )

    assert result.exit_code == 1
    assert "does not exist" in result.stderr
    assert secret not in result.stderr
    assert normalized_secret not in result.stderr
    assert "[REDACTED]" in result.stderr


def test_malformed_config_does_not_mask_pre_runtime_input_error(
    tmp_path: Path,
) -> None:
    config_path = tmp_path / "bad.toml"
    config_path.write_text("api_key = [", encoding="utf-8")
    source = tmp_path / "missing.pdf"

    result = CliRunner().invoke(
        cli,
        ["--config", str(config_path), "ocr", str(source)],
        env={"MISTRAL_API_KEY": ""},
    )

    assert result.exit_code == 1
    assert "does not exist" in result.stderr
    assert "Could not parse configuration" not in result.stderr


def test_missing_api_key_is_clean_setup_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = make_pdf(tmp_path)
    called = False

    def gateway_factory(api_key: str) -> FakeGateway:
        nonlocal called
        called = True
        return FakeGateway("ocr", OCR_RESPONSE)

    monkeypatch.setattr(ocr_cli, "create_gateway", gateway_factory)
    result = CliRunner().invoke(
        cli,
        ["--config", str(tmp_path / "missing.toml"), "ocr", str(source)],
        env={"MISTRAL_API_KEY": ""},
    )

    assert result.exit_code == 3
    assert "No API key configured" in result.stderr
    assert "moxtral config set api-key" in result.stderr
    assert "Traceback" not in result.stderr
    assert called is False


def test_malformed_config_is_clean_setup_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "bad.toml"
    config_path.write_text("api_key = [", encoding="utf-8")
    source = make_pdf(tmp_path)

    def fail_gateway_factory(api_key: str) -> FakeGateway:
        pytest.fail(f"gateway must not be constructed for {len(api_key)} byte key")

    monkeypatch.setattr(
        ocr_cli,
        "create_gateway",
        fail_gateway_factory,
    )

    result = CliRunner().invoke(
        cli,
        ["--config", str(config_path), "ocr", str(source)],
        env={"MISTRAL_API_KEY": ""},
    )

    assert result.exit_code == 3
    assert "Could not parse configuration" in result.stderr
    assert "Traceback" not in result.stderr


def test_api_key_is_redacted_if_it_appears_in_source_text(
    harness: Harness,
) -> None:
    secret = "source-query-secret"
    source = f"https://example.test/report.pdf?token={secret}"

    result = harness.invoke(source, env={"MISTRAL_API_KEY": secret})

    assert result.exit_code == 0
    assert secret not in result.stdout + result.stderr
    assert "[REDACTED]" in result.stderr


def test_api_key_is_redacted_from_entire_translated_error_line(
    harness: Harness,
    tmp_path: Path,
) -> None:
    secret = "config-secret"
    source = make_pdf(tmp_path)
    harness.gateway.failures[str(source)] = ConfigError(f"upstream accidentally included {secret}")

    result = harness.invoke(str(source))

    assert result.exit_code == 1
    assert secret not in result.stderr
    assert "upstream accidentally included [REDACTED]" in result.stderr


def test_api_key_is_recursively_redacted_from_all_persisted_and_stdout_data(
    harness: Harness,
) -> None:
    secret = "config-secret"
    source = f"https://example.test/{secret}.pdf?token={secret}"
    harness.gateway.response = {
        f"response-{secret}": {
            "nested": [
                secret,
                {"message": f"response leaked {secret}"},
            ]
        },
        "model": f"model-{secret}",
        "pages": [
            {
                "index": 0,
                "header": f"header {secret}",
                "markdown": f"body {secret}",
                "footer": f"footer {secret}",
            }
        ],
    }

    result = harness.invoke(source, "--stdout")

    assert result.exit_code == 0
    saved_files = list((harness.output_root / "ocr").iterdir())
    assert {path.suffix for path in saved_files} == {".md", ".json"}
    markdown_path = next(path for path in saved_files if path.suffix == ".md")
    json_path = next(path for path in saved_files if path.suffix == ".json")
    persisted_markdown = markdown_path.read_text(encoding="utf-8")
    persisted_json = json_path.read_text(encoding="utf-8")
    assert result.stdout == persisted_markdown
    assert secret not in result.stdout
    assert secret not in persisted_markdown
    assert secret not in persisted_json
    assert all(secret not in str(path) for path in saved_files)
    assert persisted_json.count("[REDACTED]") >= 6


def test_terminal_sanitized_markdown_is_identical_in_stdout_and_storage(
    harness: Harness,
    tmp_path: Path,
) -> None:
    source = make_pdf(tmp_path)
    harness.gateway.response = {
        "pages": [
            {
                "index": 0,
                "markdown": ("before\x1b[31mred\x1b[0m\x1b]0;stolen-title\x07after\rreturn\x00"),
            }
        ]
    }

    result = harness.invoke(str(source), "--stdout", "--format", "md")

    saved = next((harness.output_root / "ocr").glob("*.md"))
    persisted = saved.read_text(encoding="utf-8")
    assert result.exit_code == 0
    assert result.stdout == persisted
    assert "\x1b" not in persisted
    assert "\r" not in persisted
    assert "\x00" not in persisted
    assert "beforeredafterreturn" in persisted


def test_debug_prints_diagnostics_to_stderr_with_api_key_redacted(
    harness: Harness,
    tmp_path: Path,
) -> None:
    api_key = "debug-secret-key"
    source = make_pdf(tmp_path)
    harness.gateway.failures[str(source)] = FakeSdkError(401, api_key)

    result = harness.runner.invoke(
        cli,
        [
            "--debug",
            "--config",
            str(harness.config_path),
            "ocr",
            str(source),
        ],
        env={"MISTRAL_API_KEY": api_key},
    )

    assert result.exit_code == 1
    assert result.stdout == ""
    assert "Traceback (most recent call last)" in result.stderr
    assert "FakeSdkError" in result.stderr
    assert str(source) in result.stderr
    assert "[REDACTED]" in result.stderr
    assert api_key not in result.stderr


def test_untrusted_source_names_are_sanitized_in_terminal_output(
    harness: Harness,
) -> None:
    source = "https://example.test/%5Bbold%5Devil%5B%2Fbold%5D%1B%5B2J.pdf"

    result = harness.invoke(source)

    assert result.exit_code == 0
    assert "\x1b" not in result.stdout + result.stderr
    assert "[bold]evil" in result.stderr
    assert "[2J.pdf" in result.stderr
    assert result.stdout == ""


def test_json_emits_one_record_per_source_and_summary(
    harness: Harness,
    tmp_path: Path,
) -> None:
    first = make_pdf(tmp_path, "first.pdf")
    second = make_pdf(tmp_path, "second.pdf")

    result = harness.invoke("--json", str(first), str(second))

    assert result.exit_code == 0
    records = parse_ndjson(result.stdout)
    assert [record["status"] for record in records] == ["ok", "ok", "summary"]

    first_record = records[0]
    assert first_record["schema_version"] == 2
    assert first_record["source"] == str(first)
    envelope = cast("dict[str, JSONValue]", first_record["envelope"])
    assert envelope["schema_version"] == 1
    assert envelope["response"] == OCR_RESPONSE
    saved = cast("dict[str, JSONValue]", first_record["saved"])
    assert Path(cast(str, saved["markdown"])).is_file()
    assert Path(cast(str, saved["json"])).is_file()

    assert records[-1] == {
        "schema_version": 2,
        "status": "summary",
        "succeeded": 2,
        "failed": 0,
        "skipped": 0,
        "not_processed": 0,
    }


def test_json_reports_failures_in_band_and_exits_1(
    harness: Harness,
    tmp_path: Path,
) -> None:
    good = make_pdf(tmp_path, "good.pdf")

    result = harness.invoke("--json", str(tmp_path / "missing.pdf"), str(good))

    assert result.exit_code == 1
    records = parse_ndjson(result.stdout)
    assert [record["status"] for record in records] == ["error", "ok", "summary"]
    error = cast("dict[str, JSONValue]", records[0]["error"])
    assert error["code"] == "input_error"
    assert isinstance(error["message"], str) and error["message"]
    assert error["status_code"] is None
    assert records[-1] == {
        "schema_version": 2,
        "status": "summary",
        "succeeded": 1,
        "failed": 1,
        "skipped": 0,
        "not_processed": 0,
    }


def test_json_api_error_record_carries_status_code(
    harness: Harness,
    tmp_path: Path,
) -> None:
    source = make_pdf(tmp_path)
    harness.gateway.failures[str(source)] = FakeSdkError(429, "secret")

    result = harness.invoke("--json", str(source))

    assert result.exit_code == 1
    records = parse_ndjson(result.stdout)
    error = cast("dict[str, JSONValue]", records[0]["error"])
    assert error["code"] == "api_error"
    assert error["status_code"] == 429


def test_json_missing_api_key_emits_setup_error_record(
    tmp_path: Path,
) -> None:
    source = make_pdf(tmp_path)

    result = CliRunner().invoke(
        cli,
        ["--config", str(tmp_path / "missing.toml"), "ocr", "--json", str(source)],
        env={"MISTRAL_API_KEY": ""},
    )

    assert result.exit_code == 3
    records = parse_ndjson(result.stdout)
    assert [record["status"] for record in records] == ["error", "not_processed", "summary"]
    assert records[0]["source"] is None
    assert records[1]["reason"] == "setup_error"
    assert records[2]["not_processed"] == 1
    error = cast("dict[str, JSONValue]", records[0]["error"])
    assert error["code"] == "config_error"


def test_json_and_stdout_are_mutually_exclusive(
    harness: Harness,
    tmp_path: Path,
) -> None:
    source = make_pdf(tmp_path)

    result = harness.invoke("--json", "--stdout", str(source))

    assert result.exit_code == 2
    assert "--json cannot be combined with --stdout." in result.stderr
    assert harness.gateway.requests == []


def test_quiet_suppresses_progress_but_not_errors(
    harness: Harness,
    tmp_path: Path,
) -> None:
    good = make_pdf(tmp_path, "good.pdf")

    result = harness.invoke("--quiet", str(tmp_path / "missing.pdf"), str(good))

    assert result.exit_code == 1
    assert "Processing:" not in result.stderr
    assert "Saved:" not in result.stderr
    assert "Summary:" not in result.stderr
    assert "missing.pdf" in result.stderr


def test_no_save_writes_no_files_and_reports_null_paths(
    harness: Harness,
    tmp_path: Path,
) -> None:
    source = make_pdf(tmp_path)

    result = harness.invoke("--no-save", "--json", str(source))

    assert result.exit_code == 0
    records = parse_ndjson(result.stdout)
    assert records[0]["saved"] == {"markdown": None, "json": None}
    assert not harness.output_root.exists()


def test_no_save_requires_a_stdout_mode(harness: Harness, tmp_path: Path) -> None:
    source = make_pdf(tmp_path)

    result = harness.invoke("--no-save", str(source))

    assert result.exit_code == 2
    assert "--no-save requires --json or --stdout." in result.stderr


def test_no_save_conflicts_with_output_dir(
    harness: Harness,
    tmp_path: Path,
) -> None:
    source = make_pdf(tmp_path)

    result = harness.invoke(
        "--no-save", "--json", "--output-dir", str(tmp_path / "out"), str(source)
    )

    assert result.exit_code == 2
    assert "--no-save cannot be combined with --output-dir." in result.stderr


def test_dry_run_validates_without_api_key_or_gateway(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = make_pdf(tmp_path)

    def fail_gateway_factory(api_key: str) -> FakeGateway:
        pytest.fail("gateway must not be constructed during --dry-run")

    monkeypatch.setattr(ocr_cli, "create_gateway", fail_gateway_factory)
    result = CliRunner().invoke(
        cli,
        ["--config", str(tmp_path / "missing.toml"), "ocr", "--dry-run", str(source)],
        env={"MISTRAL_API_KEY": ""},
    )

    assert result.exit_code == 0
    assert "Would process:" in result.stderr
    assert "mistral-ocr-latest" in result.stderr
    assert result.stdout == ""


def test_dry_run_json_emits_request_records(
    harness: Harness,
    tmp_path: Path,
) -> None:
    source = make_pdf(tmp_path)

    result = harness.invoke("--dry-run", "--json", "--pages", "0,2-4", str(source))

    assert result.exit_code == 0
    records = parse_ndjson(result.stdout)
    assert [record["status"] for record in records] == ["dry_run", "summary"]
    request = cast("dict[str, JSONValue]", records[0]["request"])
    assert request["model"] == "mistral-ocr-latest"
    assert request["pages"] == "0,2-4"
    assert harness.gateway.requests == []
    assert harness.api_keys == []


@pytest.mark.parametrize("flags", [(), ("--include-blocks",)])
def test_dry_run_block_confidence_reports_blocks_on(
    harness: Harness,
    tmp_path: Path,
    flags: tuple[str, ...],
) -> None:
    source = make_pdf(tmp_path)

    result = harness.invoke("--dry-run", "--json", "--confidence", "block", *flags, str(source))

    assert result.exit_code == 0, result.output
    request = cast("dict[str, JSONValue]", parse_ndjson(result.stdout)[0]["request"])
    assert request["confidence"] == "block"
    assert request["include_blocks"] is True


def test_help_says_block_confidence_needs_ocr_4_1_and_turns_blocks_on() -> None:
    result = CliRunner().invoke(cli, ["ocr", "--help"])

    text = " ".join(result.stdout.split())
    assert "[none|page|word|block]" in text
    assert "block needs OCR 4.1 and turns on --include-blocks" in text


def test_retries_defaults_to_three_and_is_tunable(harness: Harness, tmp_path: Path) -> None:
    source = make_pdf(tmp_path)

    default_run = harness.invoke("--dry-run", "--json", "--quiet", str(source))
    tuned_run = harness.invoke("--dry-run", "--json", "--quiet", "--retries", "0", str(source))
    rejected = harness.invoke("--retries", "-1", str(source))

    default_record = json.loads(default_run.stdout.splitlines()[0])
    tuned_record = json.loads(tuned_run.stdout.splitlines()[0])
    assert default_record["request"]["retries"] == 3
    assert tuned_record["request"]["retries"] == 0
    assert rejected.exit_code == 2


def test_dry_run_reports_invalid_sources_and_exits_1(
    harness: Harness,
    tmp_path: Path,
) -> None:
    good = make_pdf(tmp_path)

    result = harness.invoke("--dry-run", str(tmp_path / "missing.pdf"), str(good))

    assert result.exit_code == 1
    assert "Would process:" in result.stderr
    assert harness.gateway.requests == []


def test_json_output_survives_control_character_injection(
    harness: Harness,
    tmp_path: Path,
) -> None:
    hostile = "\x1b]0;evil\x07 \x9b31m plain café"
    harness.gateway.response = {
        "model": "mistral-ocr-latest",
        "pages": [{"index": 0, "markdown": hostile}],
    }
    source = make_pdf(tmp_path)

    result = harness.invoke("--json", "--no-save", str(source))

    assert result.exit_code == 0
    records = parse_ndjson(result.stdout)
    envelope = cast("dict[str, JSONValue]", records[0]["envelope"])
    response = cast("dict[str, JSONValue]", envelope["response"])
    pages = cast("list[JSONValue]", response["pages"])
    page = cast("dict[str, JSONValue]", pages[0])
    assert page["markdown"] == hostile


def test_differently_named_sources_have_distinct_content_and_are_not_duplicates(
    harness: Harness, tmp_path: Path
) -> None:
    first = make_pdf(tmp_path, "first.pdf")
    second = make_pdf(tmp_path, "second.pdf")
    assert first.read_bytes() != second.read_bytes()

    harness.invoke(str(first))
    result = harness.invoke(str(second))

    assert result.exit_code == 0
    assert len(harness.gateway.requests) == 2
    assert "Skipping duplicate:" not in result.stderr


@pytest.mark.skipif(os.name != "posix", reason="POSIX directory modes")
@pytest.mark.parametrize("use_output_dir", [False, True], ids=["default", "output-dir"])
def test_denied_chmod_on_new_data_directory_keeps_the_paid_result_and_index(
    harness: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, use_output_dir: bool
) -> None:
    source = make_pdf(tmp_path)
    monkeypatch.setattr(ocr_cli, "create_result_store", ResultStore)

    def deny(path: Path, mode: int) -> None:
        raise PermissionError("chmod denied")

    monkeypatch.setattr(Path, "chmod", deny)
    output = ["--output-dir", str(tmp_path / "out")] if use_output_dir else []

    result = harness.invoke(*output, str(source))

    assert result.exit_code == 0, result.stderr
    saved_dir = tmp_path / "out" if use_output_dir else tmp_path / ".moxtral" / "ocr"
    assert len(list(saved_dir.glob("*.json"))) == 1
    assert (tmp_path / ".moxtral" / "index.ndjson").read_text(encoding="utf-8").count("\n") == 1


@pytest.mark.skipif(os.name != "posix", reason="POSIX directory modes")
@pytest.mark.parametrize("deny_chmod", [False, True])
def test_output_dir_inside_default_base_creates_base_privately(
    harness: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, deny_chmod: bool
) -> None:
    base = tmp_path / ".moxtral"
    output = base / "custom" / "results"
    source = make_pdf(tmp_path)
    monkeypatch.setattr(ocr_cli, "create_result_store", ResultStore)
    real_mkdir = Path.mkdir
    real_chmod = Path.chmod
    base_modes = []

    def observe_mkdir(
        path: Path, mode: int = 0o777, parents: bool = False, exist_ok: bool = False
    ) -> None:
        real_mkdir(path, mode=mode, parents=parents, exist_ok=exist_ok)
        if path == base:
            base_modes.append(path.stat().st_mode & 0o777)

    def maybe_deny_chmod(path: Path, mode: int) -> None:
        if path == base and deny_chmod:
            raise PermissionError("chmod denied")
        real_chmod(path, mode)

    monkeypatch.setattr(Path, "mkdir", observe_mkdir)
    monkeypatch.setattr(Path, "chmod", maybe_deny_chmod)
    previous_umask = os.umask(0o022)
    try:
        result = harness.invoke(str(source), "--output-dir", str(output))
    finally:
        os.umask(previous_umask)

    assert result.exit_code == 0, result.stderr
    assert base_modes == [0o700]
    assert output.stat().st_mode & 0o777 == 0o755
    assert list(output.glob("*.json"))
    assert (base / "index.ndjson").is_file()


# Text that must stay out of every file, index line, stdout record and stderr line.
_SCHEMA_MARKER = "marker-schema-5d1f"
_PROMPT_MARKER = "marker-prompt-9c3e"
_SCHEMA = f'''{{
  "type": "object",
  "properties": {{"total": {{"type": "number", "description": "{_SCHEMA_MARKER}"}}}}
}}'''


def _write_schema(tmp_path: Path, text: str = _SCHEMA, name: str = "fields.json") -> str:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return str(path)


def _annotated_response(**changes: JSONValue) -> dict[str, JSONValue]:
    """Return the annotated response with `document` or `image` (the second one) replaced."""
    response = copy.deepcopy(dict(ANNOTATED_OCR_RESPONSE))
    if "document" in changes:
        response["document_annotation"] = changes["document"]
    if "image" in changes:
        pages = cast("list[dict[str, list[dict[str, JSONValue]]]]", response["pages"])
        pages[0]["images"][1]["image_annotation"] = changes["image"]
    return response


def test_help_describes_the_annotation_options() -> None:
    result = CliRunner().invoke(cli, ["ocr", "--help"])

    text = " ".join(result.stdout.split())
    assert "--document-schema FILE" in text
    assert "--image-schema FILE" in text
    assert text.count("JSON Schema file") == 2
    assert text.count("Annotated pages cost more.") == 2
    assert "requires --document-schema" in text
    assert text.count("(requires --include-images or --image-schema)") == 2


def test_annotation_options_reach_the_request_and_the_saved_result(
    harness: Harness, tmp_path: Path
) -> None:
    source = make_pdf(tmp_path)
    harness.gateway.response = ANNOTATED_OCR_RESPONSE
    image_schema = _write_schema(tmp_path, '\ufeff{"type": "object"}', "image.json")

    result = harness.invoke(
        str(source),
        "--json",
        "--document-schema",
        _write_schema(tmp_path),
        "--document-prompt",
        " Amounts in EUR ",
        "--image-schema",
        image_schema,
        "--image-limit",
        "2",
        "--confidence",
        "block",
        "--table-format",
        "html",
        "--extract-header",
    )

    assert result.exit_code == 0, result.output
    (request,) = harness.gateway.requests
    assert isinstance(request, OcrRequest)
    assert request.document_schema == json.dumps(json.loads(_SCHEMA), separators=(",", ":"))
    assert request.document_prompt == " Amounts in EUR "
    assert request.image_schema == '{"type":"object"}'
    assert request.include_images is False
    assert request.image_limit == 2
    assert (request.confidence, request.table_format, request.extract_header) == (
        "block",
        "html",
        True,
    )
    assert "Warning" not in result.stderr
    record = parse_ndjson(result.stdout)[0]
    saved_json = next((harness.output_root / "ocr").glob("*.json"))
    envelope = json.loads(saved_json.read_text("utf-8"))
    assert record["envelope"] == envelope
    assert envelope["response"] == ANNOTATED_OCR_RESPONSE
    assert envelope["request"]["document_annotation"].keys() == {"schema_sha256", "prompt_sha256"}
    assert envelope["request"]["image_annotation"].keys() == {"schema_sha256"}
    markdown = next((harness.output_root / "ocr").glob("*.md")).read_text("utf-8")
    assert "## Document annotation\n\n```json\n" in markdown
    assert "### Image annotation: img-1.jpeg\n\n```json\n" in markdown


def test_dry_run_reports_annotation_digests(harness: Harness, tmp_path: Path) -> None:
    schema = _write_schema(tmp_path)

    result = harness.invoke(
        str(make_pdf(tmp_path)), "--dry-run", "--json", "--document-schema", schema
    )

    assert result.exit_code == 0, result.output
    request = cast("dict[str, JSONValue]", parse_ndjson(result.stdout)[0]["request"])
    annotation = cast("dict[str, JSONValue]", request["document_annotation"])
    assert len(cast(str, annotation["schema_sha256"])) == 64
    assert annotation["prompt_sha256"] is None
    assert "image_annotation" not in request


@pytest.mark.parametrize("mode", [(), ("--dry-run",)])
@pytest.mark.parametrize("option", ["--document-schema", "--image-schema"])
@pytest.mark.parametrize(
    ("content", "message"),
    [
        (None, "could not read the file: No such file or directory."),
        (b"private-text \xff", "requires a UTF-8 file, but byte offset 13 is invalid."),
        (b'{"type": "object",\n"private-text"}', "not valid JSON (line 2, column 15)"),
        (b'{"type": "object", "private-text": NaN}', "NaN"),
        (b"[" * 100_000, "nested too deeply"),
        (b'{"private-text": 1}', '"type": "object" at the top level'),
        (b'{"type": "json_schema", "json_schema": {"name": "private-text"}}', "bare JSON Schema"),
    ],
    ids=["missing", "utf8", "syntax", "nan", "nested", "sample", "wrapper"],
)
def test_unusable_schema_file_is_one_usage_error(
    harness: Harness,
    tmp_path: Path,
    mode: tuple[str, ...],
    option: str,
    content: bytes | None,
    message: str,
) -> None:
    schema = tmp_path / "schema.json"
    if content is not None:
        schema.write_bytes(content)
    sources = [str(make_pdf(tmp_path, name)) for name in ("a.pdf", "b.pdf")]

    result = harness.invoke(*sources, "--json", option, str(schema), *mode)

    assert result.exit_code == 2, result.output
    assert result.stdout == ""
    assert result.stderr.count(f"{option} ") == 1
    assert message in result.stderr
    assert "private-text" not in result.stderr
    assert harness.gateway.requests == []
    assert harness.api_keys == []


@pytest.mark.parametrize("mode", [(), ("--dry-run",)])
@pytest.mark.parametrize(
    ("with_schema", "prompt", "message"),
    [
        (False, _PROMPT_MARKER, "--document-prompt requires --document-schema."),
        (True, " ", "--document-prompt must not be blank."),
    ],
)
def test_unusable_document_prompt_is_one_usage_error(
    harness: Harness,
    tmp_path: Path,
    mode: tuple[str, ...],
    with_schema: bool,
    prompt: str,
    message: str,
) -> None:
    schema = ("--document-schema", _write_schema(tmp_path)) if with_schema else ()
    sources = [str(make_pdf(tmp_path, name)) for name in ("a.pdf", "b.pdf")]

    result = harness.invoke(*sources, "--json", *schema, "--document-prompt", prompt, *mode)

    assert result.exit_code == 2, result.output
    assert result.stdout == ""
    assert result.stderr.count(message) == 1
    assert _PROMPT_MARKER not in result.stderr
    assert harness.gateway.requests == []
    assert harness.api_keys == []


def test_identical_annotation_run_is_skipped_and_another_schema_is_not(
    harness: Harness, tmp_path: Path
) -> None:
    harness.gateway.response = ANNOTATED_OCR_RESPONSE
    source = str(make_pdf(tmp_path))
    schema = _write_schema(tmp_path)
    reformatted = _write_schema(tmp_path, json.dumps(json.loads(_SCHEMA), indent=8), "again.json")
    other = _write_schema(tmp_path, '{"type": "object"}', "other.json")

    runs = [
        harness.invoke(source, "--document-schema", path)
        for path in (schema, schema, reformatted, other)
    ]

    assert [run.exit_code for run in runs] == [0, 0, 0, 0]
    assert ["Skipping duplicate:" in run.stderr for run in runs] == [False, True, True, False]
    assert len(harness.gateway.requests) == 2


_DOCUMENT_WARNING = "document annotation missing or not valid JSON; use --force to request it again"
_IMAGE_WARNING = "image annotation missing or not valid JSON; use --force to request it again"
_BOTH_WARNING = (
    "document annotation and image annotation missing or not valid JSON; "
    "use --force to request it again"
)


@pytest.mark.parametrize(
    ("response", "options", "warning"),
    [
        (_annotated_response(document=None), ("document",), _DOCUMENT_WARNING),
        (_annotated_response(document=" "), ("document",), _DOCUMENT_WARNING),
        (_annotated_response(document='{"total": '), ("document",), _DOCUMENT_WARNING),
        (_annotated_response(document='{"a": 1e400, "b": "\\ud800"}'), ("document",), None),
        (_annotated_response(image="7" * 5000), ("image",), None),
        (_annotated_response(image=None), ("image",), _IMAGE_WARNING),
        (_annotated_response(image="NaN"), ("image",), _IMAGE_WARNING),
        (_annotated_response(document=None, image="x"), ("document", "image"), _BOTH_WARNING),
        (OCR_RESPONSE, ("document", "image"), _DOCUMENT_WARNING),
        (_annotated_response(document=None), ("image",), None),
        (_annotated_response(image=None), ("document",), None),
        (OCR_RESPONSE, ("image",), None),
        (OCR_RESPONSE, (), None),
    ],
)
def test_one_warning_names_the_source_and_the_unusable_annotations(
    harness: Harness,
    tmp_path: Path,
    response: JSONMapping,
    options: tuple[str, ...],
    warning: str | None,
) -> None:
    harness.gateway.response = response
    source = str(make_pdf(tmp_path))
    schema = _write_schema(tmp_path)
    arguments = [value for kind in options for value in (f"--{kind}-schema", schema)]

    result = harness.invoke(source, "--json", *arguments)

    assert result.exit_code == 0, result.output
    warnings = [line for line in result.stderr.splitlines() if line.startswith("Warning")]
    assert warnings == ([] if warning is None else [f"Warning: {source}: {warning}."])
    ok, summary = parse_ndjson(result.stdout)
    assert ok["status"] == "ok"
    assert cast("dict[str, JSONValue]", ok["envelope"])["response"] == response
    assert summary["succeeded"] == 1
    assert len(list((harness.output_root / "ocr").iterdir())) == 2
    rerun = harness.invoke(source, *arguments)
    assert "Skipping duplicate:" in rerun.stderr
    assert "Warning" not in rerun.stderr
    assert len(harness.gateway.requests) == 1


def test_quiet_hides_the_annotation_warning(harness: Harness, tmp_path: Path) -> None:
    result = harness.invoke(
        str(make_pdf(tmp_path)), "--quiet", "--document-schema", _write_schema(tmp_path)
    )

    assert result.exit_code == 0, result.output
    assert result.stderr == ""


def test_annotation_warning_sanitizes_and_redacts_the_source(harness: Harness) -> None:
    harness.gateway.response = _annotated_response(document=None)
    schema = harness.config_path.with_name("schema.json")
    schema.write_text(_SCHEMA, encoding="utf-8")

    result = harness.invoke(
        "https://example.test/config-secret\x1b[31m.pdf", "--document-schema", str(schema)
    )

    assert result.exit_code == 0, result.output
    (warning,) = [line for line in result.stderr.splitlines() if line.startswith("Warning")]
    assert warning.startswith("Warning: https://example.test/[REDACTED].pdf: document annotation")


def test_ctrl_c_before_the_annotation_warning_keeps_the_saved_and_indexed_result(
    harness: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, later = str(make_pdf(tmp_path)), str(make_pdf(tmp_path, "later.pdf"))
    schema = _write_schema(tmp_path)
    original = ocr_cli._annotation_warning
    saved: list[bool] = []

    def interrupted(*arguments: object) -> str | None:
        saved.append((harness.output_root / "index.ndjson").exists())
        signal.raise_signal(signal.SIGINT)
        return original(*arguments)  # ty: ignore[invalid-argument-type]

    with monkeypatch.context() as patch:
        patch.setattr(ocr_cli, "_annotation_warning", interrupted)
        result = harness.invoke(source, later, "--json", "--document-schema", schema)

    assert result.exit_code == 130
    assert saved == [True]
    assert _DOCUMENT_WARNING in result.stderr
    assert [record["status"] for record in parse_ndjson(result.stdout)] == [
        "ok",
        "not_processed",
        "summary",
    ]
    assert "Skipping duplicate:" in harness.invoke(source, "--document-schema", schema).stderr


@pytest.mark.parametrize(
    "mode",
    [("--json",), ("--stdout",), ("--json", "--dry-run"), ("--dry-run",), ("--json", "fail")],
)
def test_schema_and_prompt_text_reach_no_file_and_no_stream(
    harness: Harness, tmp_path: Path, mode: tuple[str, ...]
) -> None:
    source = str(make_pdf(tmp_path))
    harness.gateway.response = _annotated_response(document=None)
    if "fail" in mode:
        harness.gateway.failures[source] = FakeSdkError(422, f"{_SCHEMA_MARKER} {_PROMPT_MARKER}")
    schema = _write_schema(tmp_path, name="marker-name-71aa.json")

    result = harness.invoke(
        source,
        "--document-schema",
        schema,
        "--document-prompt",
        _PROMPT_MARKER,
        "--image-schema",
        schema,
        *(argument for argument in mode if argument != "fail"),
    )

    assert result.exit_code == (1 if "fail" in mode else 0), result.output
    files = [path for path in harness.output_root.rglob("*") if path.is_file()]
    assert len(files) == (3 if mode in (("--json",), ("--stdout",)) else 0)
    texts = [result.stdout, result.stderr, *(path.read_text("utf-8") for path in files)]
    assert all("marker-" not in text for text in (*texts, *map(str, files)))


def test_api_key_in_an_annotation_is_redacted_everywhere(harness: Harness, tmp_path: Path) -> None:
    leak = '{"note": "key config-secret"}'
    harness.gateway.response = _annotated_response(document=leak, image=f"broken {leak}")
    schema = _write_schema(tmp_path)

    result = harness.invoke(
        str(make_pdf(tmp_path)), "--json", "--document-schema", schema, "--image-schema", schema
    )

    assert result.exit_code == 0, result.output
    saved = {
        path.suffix: path.read_text("utf-8") for path in (harness.output_root / "ocr").iterdir()
    }
    for text in (result.stdout, result.stderr, *saved.values()):
        assert "config-secret" not in text
    assert '"note": "key [REDACTED]"' in saved[".md"]
    assert 'broken {"note": "key [REDACTED]"}' in saved[".md"]
    response = json.loads(saved[".json"])["response"]
    assert json.loads(response["document_annotation"]) == {"note": "key [REDACTED]"}
    assert result.stdout.count("[REDACTED]") == 2


def test_api_key_with_json_escapes_in_an_annotation_is_redacted_everywhere(
    harness: Harness, tmp_path: Path
) -> None:
    key = "config\\u002dsecret"
    document = f'{{"{key}": [59.90, "a {key} b"],  "x": "{key}", "x": "\\u00e9"}}'
    image = f'{{"total": {"7" * 5000}, "note": "{key}"}}'
    assert "config-secret" not in document + image
    harness.gateway.response = _annotated_response(document=document, image=image)
    schema = _write_schema(tmp_path)

    result = harness.invoke(
        str(make_pdf(tmp_path)), "--json", "--document-schema", schema, "--image-schema", schema
    )

    assert result.exit_code == 0, result.output
    assert "Warning" not in result.stderr
    saved = {
        path.suffix: path.read_text("utf-8") for path in (harness.output_root / "ocr").iterdir()
    }
    envelope = json.loads(saved[".json"])
    assert parse_ndjson(result.stdout)[0]["envelope"] == envelope
    response = envelope["response"]
    assert response["document_annotation"] == document.replace(key, "[REDACTED]")
    images = response["pages"][0]["images"]
    assert images[1]["image_annotation"] == image.replace(key, "[REDACTED]")
    pages = cast("list[dict[str, list[JSONMapping]]]", ANNOTATED_OCR_RESPONSE["pages"])
    assert images[0] == pages[0]["images"][0]
    for text in (result.stdout, result.stderr, *saved.values()):
        assert "config-secret" not in text
        assert "u002d" not in text
    assert '"[REDACTED]": [\n    59.90,\n    "a [REDACTED] b"\n  ]' in saved[".md"]
    assert '"note": "[REDACTED]"' in saved[".md"]
