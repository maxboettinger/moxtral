from __future__ import annotations

import base64
import json
import logging
import os
import subprocess
import sys
from collections.abc import Callable, Generator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import cast

import httpx2
import pytest
from click.testing import CliRunner
from conftest import (
    SAVE_STAMP,
    TRANSCRIPTION_RESPONSE,
    CommandName,
    FakeGateway,
    FakeSdkError,
    Harness,
    make_audio,
    make_wav,
    parse_ndjson,
    wav_bytes,
)
from mistralai.client import Mistral

import moxtral.cli.transcribe as transcribe_cli
from moxtral.cli.main import cli
from moxtral.config import ConfigStore
from moxtral.dedupe import request_fingerprint
from moxtral.errors import ConfigError
from moxtral.mistral_client import MistralGateway, _DebugLogger
from moxtral.models import JSONValue, TranscriptionRequest, transcription_request_metadata


@pytest.fixture
def operation() -> CommandName:
    return "transcribe"


def test_help_describes_sources_options_and_defaults() -> None:
    result = CliRunner().invoke(cli, ["transcribe", "--help"])

    assert result.exit_code == 0
    assert "SOURCE..." in result.stdout
    for option in (
        "--model",
        "--language",
        "--temperature",
        "--diarize",
        "--context-bias",
        "--timestamps",
        "--output-dir",
        "--format",
        "--timeout",
        "--stdout",
    ):
        assert option in result.stdout
    assert "voxtral-" in result.stdout
    assert "mini-transcribe-3" in result.stdout
    assert "both" in result.stdout
    assert "300" in result.stdout


def test_local_audio_defaults_save_both_markdown_and_full_json(
    harness: Harness,
    tmp_path: Path,
) -> None:
    source = make_audio(tmp_path)

    result = harness.invoke(str(source))

    assert result.exit_code == 0, result.output
    assert len(harness.gateway.requests) == 1
    request = harness.gateway.requests[0]
    assert request.source.path == source
    assert request.source.filename == "sample.mp3"
    assert request.model == "voxtral-mini-transcribe-3"
    assert isinstance(request, TranscriptionRequest)
    assert request.language is None
    assert request.temperature is None
    assert request.diarize is False
    assert request.context_bias == ()
    assert request.timestamps == ()
    assert request.timeout_ms == 300_000

    markdown_path = harness.output_root / "transcriptions" / f"{SAVE_STAMP}-sample.mp3.md"
    json_path = harness.output_root / "transcriptions" / f"{SAVE_STAMP}-sample.mp3.json"
    markdown = markdown_path.read_text(encoding="utf-8")
    envelope = cast(dict[str, object], json.loads(json_path.read_text("utf-8")))
    assert "# Transcription Result" in markdown
    assert "Hello from audio." in markdown
    assert envelope["schema_version"] == 1
    assert cast(dict[str, object], envelope["source"])["kind"] == "file"
    assert cast(dict[str, object], envelope["request"]) == {
        "model": "voxtral-mini-transcribe-3",
        "language": None,
        "temperature": None,
        "diarize": False,
        "context_bias": [],
        "timestamps": [],
        "retries": 3,
        "timeout_ms": 300000,
    }
    assert cast(dict[str, object], envelope["response"]) == TRANSCRIPTION_RESPONSE
    assert str(markdown_path) in result.stderr
    assert str(json_path) in result.stderr
    assert f"Processing: {source}" in result.stderr
    assert "1 succeeded, 0 failed" in result.stderr
    assert result.stdout == ""
    assert harness.api_keys == ["config-secret"]


def test_url_audio_reaches_gateway(harness: Harness) -> None:
    url = "https://example.test/files/interview.mp3?download=1"

    result = harness.invoke(url)

    assert result.exit_code == 0
    request = harness.gateway.requests[0]
    assert request.source.value == url
    assert request.source.path is None
    assert request.source.kind.value == "url"
    assert request.source.filename == "interview.mp3"


def test_every_transcription_api_option_maps_exactly(
    harness: Harness,
    tmp_path: Path,
) -> None:
    source = make_audio(tmp_path)

    result = harness.invoke(
        str(source),
        "--model",
        "custom-voxtral",
        "--temperature",
        "0",
        "--diarize",
        "--context-bias",
        "Mistral",
        "--context-bias",
        "CLI",
        "--timestamps",
        "segment",
        "--timestamps",
        "word",
        "--timeout",
        "1.2341",
    )

    assert result.exit_code == 0, result.output
    request = harness.gateway.requests[0]
    assert request.model == "custom-voxtral"
    assert isinstance(request, TranscriptionRequest)
    assert request.language is None
    assert request.temperature == 0
    assert request.diarize is True
    assert request.context_bias == ("Mistral", "CLI")
    assert request.timestamps == ("segment", "word")
    assert request.timeout_ms == 1235


def test_language_maps_exactly(harness: Harness, tmp_path: Path) -> None:
    source = make_audio(tmp_path)

    result = harness.invoke(str(source), "--language", "de")

    assert result.exit_code == 0
    request = harness.gateway.requests[0]
    assert isinstance(request, TranscriptionRequest)
    assert request.language == "de"


def test_timestamps_choice_is_case_insensitive(
    harness: Harness,
    tmp_path: Path,
) -> None:
    source = make_audio(tmp_path)

    result = harness.invoke(str(source), "--timestamps", "SEGMENT")

    assert result.exit_code == 0, result.output
    request = harness.gateway.requests[0]
    assert isinstance(request, TranscriptionRequest)
    assert request.timestamps == ("segment",)


def test_language_and_segment_timestamps_reach_gateway_on_default_model(
    harness: Harness,
    tmp_path: Path,
) -> None:
    source = make_audio(tmp_path)

    result = harness.invoke(
        str(source),
        "--language",
        "de",
        "--timestamps",
        "segment",
    )

    assert result.exit_code == 0, result.output
    request = harness.gateway.requests[0]
    assert isinstance(request, TranscriptionRequest)
    assert request.language == "de"
    assert request.timestamps == ("segment",)


def test_word_timestamps_on_default_model_fail_without_gateway_call(
    harness: Harness,
    tmp_path: Path,
) -> None:
    source = make_audio(tmp_path)

    result = harness.invoke(str(source), "--timestamps", "word")

    assert result.exit_code == 2
    assert "segment" in result.stderr
    assert harness.gateway.requests == []


def test_v2_model_keeps_language_timestamps_exclusion(
    harness: Harness,
    tmp_path: Path,
) -> None:
    source = make_audio(tmp_path)

    result = harness.invoke(
        str(source),
        "--model",
        "voxtral-mini-latest",
        "--language",
        "de",
        "--timestamps",
        "segment",
    )

    assert result.exit_code == 2
    assert "cannot be combined" in result.stderr
    assert harness.gateway.requests == []


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (("--context-bias", " "), "must not be blank"),
        (("--temperature", "nan"), "finite"),
        (("--temperature", "inf"), "finite"),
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
    source = make_audio(tmp_path)

    result = harness.invoke(str(source), *arguments)

    assert result.exit_code != 0
    assert message in result.stderr
    assert harness.gateway.requests == []
    assert harness.api_keys == []


@pytest.mark.parametrize("mode", [(), ("--dry-run",)])
def test_more_than_100_context_bias_values_fail_on_voxtral_2(
    harness: Harness,
    tmp_path: Path,
    mode: tuple[str, ...],
) -> None:
    source = make_audio(tmp_path)
    arguments = tuple(
        argument for number in range(101) for argument in ("--context-bias", f"term-{number}")
    )

    result = harness.invoke(
        str(source), "--model", "voxtral-mini-latest", "--json", *arguments, *mode
    )

    assert result.exit_code == 2
    assert result.stdout == ""
    assert "at most 100" in result.stderr
    assert "Voxtral 2" in result.stderr
    assert harness.gateway.requests == []
    assert harness.api_keys == []


def test_context_bias_help_describes_entries() -> None:
    result = CliRunner().invoke(cli, ["transcribe", "--help"])

    assert result.exit_code == 0
    help_text = " ".join(result.stdout.split())
    assert "--context-bias-file FILE" in help_text
    assert "one entry per line" in help_text
    assert "terms or sentences" in help_text
    assert "repeatable" in help_text
    assert "Voxtral 2 takes at most 100" in help_text


def test_context_bias_file_follows_flags_and_matches_the_same_entries_as_flags(
    harness: Harness, tmp_path: Path
) -> None:
    source = make_audio(tmp_path)
    context_file = tmp_path / "context.txt"
    sentence = "The call covers orders, delivery, and returns."
    entries = ("first", sentence, "# include this", "North\u2028South\u0085East", "last")
    context_file.write_bytes(
        f"\ufeff  {sentence} \r\n\t \r\n# include this\rNorth\u2028South\u0085East\nlast".encode()
    )
    arguments = (str(source), "--json", "--no-save")
    flag_arguments = tuple(value for entry in entries for value in ("--context-bias", entry))

    mixed = harness.invoke(
        *arguments, "--context-bias-file", str(context_file), "--context-bias", entries[0]
    )
    flags = harness.invoke(*arguments, *flag_arguments)

    assert mixed.exit_code == flags.exit_code == 0, (mixed.output, flags.output)
    mixed_request, flags_request = harness.gateway.requests
    assert isinstance(mixed_request, TranscriptionRequest)
    assert isinstance(flags_request, TranscriptionRequest)
    assert mixed_request.context_bias == entries
    assert mixed_request == flags_request
    mixed_metadata = transcription_request_metadata(mixed_request)
    flags_metadata = transcription_request_metadata(flags_request)
    assert mixed_metadata["context_bias"] == list(entries)
    assert mixed_metadata == flags_metadata
    assert request_fingerprint(mixed_metadata) == request_fingerprint(flags_metadata)


@pytest.mark.parametrize("file_entries", [99, 100])
def test_voxtral_2_counts_flags_and_file_together(
    harness: Harness, tmp_path: Path, file_entries: int
) -> None:
    source = make_audio(tmp_path)
    context_file = tmp_path / "context.txt"
    context_file.write_text("\n".join(f"term-{index}" for index in range(file_entries)), "utf-8")

    result = harness.invoke(
        str(source),
        "--model",
        "voxtral-mini-transcribe-26-02",
        "--json",
        "--no-save",
        "--context-bias",
        "first",
        "--context-bias-file",
        str(context_file),
    )

    if file_entries == 99:
        assert result.exit_code == 0, result.output
        (request,) = harness.gateway.requests
        assert isinstance(request, TranscriptionRequest)
        assert len(request.context_bias) == 100
    else:
        assert result.exit_code == 2, result.output
        assert result.stdout == ""
        assert "at most 100" in result.stderr
        assert "Voxtral 2" in result.stderr
        assert harness.gateway.requests == []
        assert harness.api_keys == []


@pytest.mark.parametrize("mode", [(), ("--dry-run",)])
@pytest.mark.parametrize("config_state", ["missing", "broken"])
@pytest.mark.parametrize(
    ("file_state", "message"),
    [
        ("missing", "could not read"),
        ("unreadable", "could not read"),
        ("invalid-utf8", "UTF-8"),
        ("no-entries", "at least one entry"),
    ],
)
def test_invalid_context_bias_file_is_a_usage_error_before_batch_setup(
    harness: Harness,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: tuple[str, ...],
    config_state: str,
    file_state: str,
    message: str,
) -> None:
    def unexpected_call(*args: object) -> None:
        pytest.fail("The command started source handling or key resolution.")

    monkeypatch.setattr(transcribe_cli, "resolve_source", unexpected_call)
    monkeypatch.setattr(ConfigStore, "resolve_api_key", unexpected_call)
    if config_state == "broken":
        harness.config_path.write_text("api_key = [", "utf-8")
    else:
        harness.config_path.unlink()
    context_file = tmp_path / "context.txt"
    if file_state == "unreadable":
        context_file.mkdir()
    elif file_state == "invalid-utf8":
        context_file.write_bytes(b"private-file-content\n\xff")
    elif file_state == "no-entries":
        context_file.write_bytes(b"\xef\xbb\xbf\r\n \t\r")

    result = harness.invoke(
        "missing.mp3", "--context-bias-file", str(context_file), "--json", *mode
    )

    assert result.exit_code == 2, result.output
    assert result.stdout == ""
    assert result.stderr.count("--context-bias-file") == 1
    assert message in result.stderr
    assert "private-file-content" not in result.stderr
    assert "Could not parse configuration" not in result.stderr
    assert harness.api_keys == []


@pytest.mark.parametrize(
    ("source", "message"),
    [
        ("missing.mp3", "does not exist"),
        ("ftp://example.test/file.mp3", "unsupported"),
        ("https://", "valid authority"),
        ("https://example.test:bad/file.mp3", "invalid"),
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


def test_invalid_source_precedes_missing_key_and_malformed_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "bad.toml"
    config_path.write_text("api_key = [", encoding="utf-8")
    called = False

    def gateway_factory(api_key: str) -> FakeGateway:
        nonlocal called
        called = True
        return FakeGateway("transcribe", TRANSCRIPTION_RESPONSE)

    monkeypatch.setattr(transcribe_cli, "create_gateway", gateway_factory)
    result = CliRunner().invoke(
        cli,
        [
            "--config",
            str(config_path),
            "transcribe",
            str(tmp_path / "missing.mp3"),
        ],
        env={"MISTRAL_API_KEY": ""},
    )

    assert result.exit_code == 1
    assert "does not exist" in result.stderr
    assert "Could not parse configuration" not in result.stderr
    assert called is False


def test_stdout_is_exact_saved_sanitized_markdown_and_still_persists(
    harness: Harness,
    tmp_path: Path,
) -> None:
    harness.gateway.response = {"text": "before\x1b[31mred\x1b[0m\x1b]0;title\x07after\rreturn\x00"}
    source = make_audio(tmp_path)

    result = harness.invoke(str(source), "--stdout", "--format", "md")

    saved = next((harness.output_root / "transcriptions").glob("*.md"))
    persisted = saved.read_text(encoding="utf-8")
    assert result.exit_code == 0
    assert result.stdout == persisted
    assert "\x1b" not in persisted
    assert "\r" not in persisted
    assert "\x00" not in persisted
    assert "beforeredafterreturn" in persisted


def test_diarized_timestamp_segments_render_readable_markdown(
    harness: Harness,
    tmp_path: Path,
) -> None:
    harness.gateway.response = {
        "text": "fallback",
        "segments": [
            {"start": 0.0, "end": 1.25, "speaker": "SPEAKER_00", "text": "Hello."},
            {
                "start_time": 1.25,
                "end_time": 2.5,
                "speaker_id": "SPEAKER_01",
                "text": "Hi.",
            },
        ],
    }
    source = make_audio(tmp_path)

    result = harness.invoke(
        str(source),
        "--diarize",
        "--timestamps",
        "segment",
        "--stdout",
        "--format",
        "md",
    )

    assert result.exit_code == 0
    separator = "\N{EN DASH}"
    assert f"**[00:00:00.000{separator}00:00:01.250] SPEAKER_00:** Hello." in result.stdout
    assert f"**[00:00:01.250{separator}00:00:02.500] SPEAKER_01:** Hi." in result.stdout
    assert "\nfallback\n" not in result.stdout


@pytest.mark.parametrize("debug", [False, True])
def test_pre_runtime_invalid_source_redacts_control_containing_environment_key(
    tmp_path: Path,
    debug: bool,
) -> None:
    secret = "abc\rdef"
    source = tmp_path / f"missing-{secret}.mp3"
    arguments = ["--debug"] if debug else []

    result = CliRunner().invoke(
        cli,
        [
            *arguments,
            "--config",
            str(tmp_path / "missing-config.toml"),
            "transcribe",
            str(source),
        ],
        env={"MISTRAL_API_KEY": secret},
    )

    assert result.exit_code == 1
    assert "does not exist" in result.stderr
    assert secret not in result.stderr
    assert "abcdef" not in result.stderr
    assert "[REDACTED]" in result.stderr
    assert ("Traceback" in result.stderr) is debug


def test_api_key_is_recursively_redacted_from_persistence_and_stdout(
    harness: Harness,
) -> None:
    secret = "config-secret"
    source = f"https://example.test/{secret}.mp3?token={secret}"
    harness.gateway.response = {
        f"response-{secret}": {"nested": [secret, {"message": f"leak {secret}"}]},
        "model": f"model-{secret}",
        "text": f"body {secret}",
    }

    result = harness.invoke(source, "--stdout")

    assert result.exit_code == 0
    saved_files = list((harness.output_root / "transcriptions").iterdir())
    markdown_path = next(path for path in saved_files if path.suffix == ".md")
    json_path = next(path for path in saved_files if path.suffix == ".json")
    persisted_markdown = markdown_path.read_text(encoding="utf-8")
    persisted_json = json_path.read_text(encoding="utf-8")
    assert result.stdout == persisted_markdown
    assert secret not in result.stdout + result.stderr
    assert secret not in persisted_markdown
    assert secret not in persisted_json
    assert all(secret not in str(path) for path in saved_files)
    assert persisted_json.count("[REDACTED]") >= 5


def test_config_error_message_is_redacted(
    harness: Harness,
    tmp_path: Path,
) -> None:
    source = make_audio(tmp_path)
    harness.gateway.failures[str(source)] = ConfigError(
        "upstream accidentally included config-secret"
    )

    result = harness.invoke(str(source))

    assert result.exit_code == 1
    assert "config-secret" not in result.stderr
    assert "upstream accidentally included [REDACTED]" in result.stderr


def test_debug_traceback_is_redacted_and_stays_on_stderr(
    harness: Harness,
    tmp_path: Path,
) -> None:
    api_key = "debug-secret-key"
    source = make_audio(tmp_path)
    harness.gateway.failures[str(source)] = FakeSdkError(401, api_key)

    result = harness.runner.invoke(
        cli,
        [
            "--debug",
            "--config",
            str(harness.config_path),
            "transcribe",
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


def test_json_emits_records_and_summary(harness: Harness, tmp_path: Path) -> None:
    source = make_audio(tmp_path)

    result = harness.invoke("--json", str(source))

    assert result.exit_code == 0
    records = parse_ndjson(result.stdout)
    assert [record["status"] for record in records] == ["ok", "summary"]
    envelope = cast("dict[str, JSONValue]", records[0]["envelope"])
    assert envelope["schema_version"] == 1
    assert envelope["response"] == TRANSCRIPTION_RESPONSE
    saved = cast("dict[str, JSONValue]", records[0]["saved"])
    assert Path(cast(str, saved["json"])).is_file()


def test_dry_run_json_needs_no_api_key(tmp_path: Path) -> None:
    source = make_audio(tmp_path)

    result = CliRunner().invoke(
        cli,
        [
            "--config",
            str(tmp_path / "missing.toml"),
            "transcribe",
            "--dry-run",
            "--json",
            "--diarize",
            str(source),
        ],
        env={"MISTRAL_API_KEY": ""},
    )

    assert result.exit_code == 0
    records = parse_ndjson(result.stdout)
    assert [record["status"] for record in records] == ["dry_run", "summary"]
    request = cast("dict[str, JSONValue]", records[0]["request"])
    assert request["model"] == "voxtral-mini-transcribe-3"
    assert request["diarize"] is True


def test_retries_option_is_passed_through_to_the_request(harness: Harness, tmp_path: Path) -> None:
    source = make_audio(tmp_path)

    result = harness.invoke("--dry-run", "--json", "--quiet", "--retries", "0", str(source))

    assert result.exit_code == 0
    records = parse_ndjson(result.stdout)
    assert [record["status"] for record in records] == ["dry_run", "summary"]
    request = cast("dict[str, JSONValue]", records[0]["request"])
    assert request["retries"] == 0


def test_quiet_suppresses_progress_lines(harness: Harness, tmp_path: Path) -> None:
    source = make_audio(tmp_path)

    result = harness.invoke("--quiet", str(source))

    assert result.exit_code == 0
    assert result.stderr == ""


def test_duplicate_skip_never_resolves_api_key(harness: Harness, tmp_path: Path) -> None:
    source = make_audio(tmp_path)
    first = harness.invoke(str(source))
    assert first.exit_code == 0
    assert harness.api_keys == ["config-secret"]
    ConfigStore(harness.config_path).unset("api-key")

    second = harness.invoke(str(source))

    assert second.exit_code == 0
    assert harness.api_keys == ["config-secret"]
    assert len(harness.gateway.requests) == 1


def test_same_filename_different_bytes_is_not_a_duplicate(harness: Harness, tmp_path: Path) -> None:
    first_dir = tmp_path / "a"
    second_dir = tmp_path / "b"
    first_dir.mkdir()
    second_dir.mkdir()
    first = first_dir / "clip.mp3"
    first.write_bytes(b"ID3\x04\x00\x00one")
    second = second_dir / "clip.mp3"
    second.write_bytes(b"ID3\x04\x00\x00two")
    harness.invoke(str(first))

    result = harness.invoke(str(second))

    assert result.exit_code == 0
    assert len(harness.gateway.requests) == 2
    assert "Skipping duplicate:" not in result.stderr


def test_different_request_options_is_not_a_duplicate(harness: Harness, tmp_path: Path) -> None:
    source = make_audio(tmp_path)
    harness.invoke(str(source))

    result = harness.invoke("--diarize", str(source))

    assert result.exit_code == 0
    assert len(harness.gateway.requests) == 2
    assert "Skipping duplicate:" not in result.stderr


def test_stdout_skip_reemits_the_saved_markdown_exactly(harness: Harness, tmp_path: Path) -> None:
    source = make_audio(tmp_path)
    first = harness.invoke(str(source), "--stdout")
    assert first.exit_code == 0
    saved_markdown = next((harness.output_root / "transcriptions").glob("*.md"))
    saved_content = saved_markdown.read_text(encoding="utf-8")

    second = harness.invoke(str(source), "--stdout")

    assert second.exit_code == 0
    assert len(harness.gateway.requests) == 1
    assert second.stdout == saved_content


def test_json_skip_record_shape_and_summary_skipped_count(harness: Harness, tmp_path: Path) -> None:
    source = make_audio(tmp_path)
    first = harness.invoke("--json", str(source))
    first_saved = cast("dict[str, JSONValue]", parse_ndjson(first.stdout)[0]["saved"])

    result = harness.invoke("--json", str(source))

    assert result.exit_code == 0
    records = parse_ndjson(result.stdout)
    assert [record["status"] for record in records] == ["skipped", "summary"]
    skipped = records[0]
    assert skipped["source"] == str(source)
    assert skipped["reason"] == "duplicate"
    existing = cast("dict[str, JSONValue]", skipped["existing"])
    assert existing["markdown"] == first_saved["markdown"]
    assert existing["json"] == first_saved["json"]
    assert existing["model"] == "voxtral-mini-transcribe-3"
    assert records[-1] == {
        "schema_version": 2,
        "status": "summary",
        "succeeded": 0,
        "failed": 0,
        "skipped": 1,
        "not_processed": 0,
    }


def test_dedupe_window_expiry_reprocesses_a_stale_entry(harness: Harness, tmp_path: Path) -> None:
    source = make_audio(tmp_path)
    harness.invoke(str(source))
    index_path = harness.output_root / "index.ndjson"
    entry = json.loads(index_path.read_text(encoding="utf-8").strip())
    stale = datetime.now(UTC) - timedelta(days=40)
    entry["saved_at"] = stale.isoformat().replace("+00:00", "Z")
    index_path.write_text(json.dumps(entry) + "\n", encoding="utf-8")

    result = harness.invoke(str(source))

    assert result.exit_code == 0
    assert len(harness.gateway.requests) == 2
    assert "Skipping duplicate:" not in result.stderr


def test_dedupe_window_override_treats_a_stale_entry_as_recent(
    harness: Harness, tmp_path: Path
) -> None:
    source = make_audio(tmp_path)
    harness.invoke(str(source))
    index_path = harness.output_root / "index.ndjson"
    entry = json.loads(index_path.read_text(encoding="utf-8").strip())
    stale = datetime.now(UTC) - timedelta(days=40)
    entry["saved_at"] = stale.isoformat().replace("+00:00", "Z")
    index_path.write_text(json.dumps(entry) + "\n", encoding="utf-8")

    result = harness.invoke("--dedupe-window", "3650", str(source))

    assert result.exit_code == 0
    assert len(harness.gateway.requests) == 1
    assert "Skipping duplicate:" in result.stderr


def test_dedupe_window_huge_value_skips_instead_of_raising_overflow_error(
    harness: Harness, tmp_path: Path
) -> None:
    """`--dedupe-window 1e9` exceeds timedelta's day limit; DedupeIndex.lookup
    must clamp it instead of letting OverflowError blow up the run."""
    source = make_audio(tmp_path)
    harness.invoke(str(source))

    result = harness.invoke("--dedupe-window", "1e9", str(source))

    assert result.exit_code == 0
    assert len(harness.gateway.requests) == 1
    assert "Skipping duplicate:" in result.stderr


def test_dedupe_window_tiny_value_forces_reprocessing(harness: Harness, tmp_path: Path) -> None:
    source = make_audio(tmp_path)
    harness.invoke(str(source))
    index_path = harness.output_root / "index.ndjson"
    entry = json.loads(index_path.read_text(encoding="utf-8").strip())
    recent_past = datetime.now(UTC) - timedelta(hours=1)
    entry["saved_at"] = recent_past.isoformat().replace("+00:00", "Z")
    index_path.write_text(json.dumps(entry) + "\n", encoding="utf-8")

    result = harness.invoke("--dedupe-window", "0.000001", str(source))

    assert result.exit_code == 0
    assert len(harness.gateway.requests) == 2
    assert "Skipping duplicate:" not in result.stderr


@pytest.mark.parametrize("window", ["0", "-1", "inf"])
def test_dedupe_window_rejects_non_positive_or_infinite_values(
    harness: Harness, tmp_path: Path, window: str
) -> None:
    source = make_audio(tmp_path)

    result = harness.invoke("--dedupe-window", window, str(source))

    assert result.exit_code == 2
    assert harness.gateway.requests == []


def test_dry_run_reports_would_skip_duplicate_and_counts_it_as_skipped(
    harness: Harness, tmp_path: Path
) -> None:
    source = make_audio(tmp_path)
    harness.invoke(str(source))

    result = harness.invoke("--dry-run", str(source))

    assert result.exit_code == 0
    assert len(harness.gateway.requests) == 1
    assert "Would skip (duplicate):" in result.stderr
    assert "0 succeeded, 0 failed, 1 skipped" in result.stderr


def test_dry_run_json_duplicate_record_carries_the_duplicate_object(
    harness: Harness, tmp_path: Path
) -> None:
    source = make_audio(tmp_path)
    first = harness.invoke("--json", str(source))
    first_saved = cast("dict[str, JSONValue]", parse_ndjson(first.stdout)[0]["saved"])

    result = harness.invoke("--dry-run", "--json", str(source))

    assert result.exit_code == 0
    records = parse_ndjson(result.stdout)
    assert [record["status"] for record in records] == ["dry_run", "summary"]
    duplicate = cast("dict[str, JSONValue]", records[0]["duplicate"])
    assert duplicate["markdown"] == first_saved["markdown"]
    assert duplicate["json"] == first_saved["json"]
    assert records[0]["status"] == "dry_run"
    assert records[-1]["succeeded"] == 0
    assert records[-1]["skipped"] == 1


def test_deleted_artifact_forces_reprocessing(harness: Harness, tmp_path: Path) -> None:
    source = make_audio(tmp_path)
    harness.invoke(str(source), "--format", "md")
    saved_markdown = next((harness.output_root / "transcriptions").glob("*.md"))
    saved_markdown.unlink()

    result = harness.invoke(str(source), "--format", "md")

    assert result.exit_code == 0
    assert len(harness.gateway.requests) == 2
    assert "Skipping duplicate:" not in result.stderr


def test_corrupt_index_line_does_not_block_processing(harness: Harness, tmp_path: Path) -> None:
    source = make_audio(tmp_path)
    index_path = harness.output_root / "index.ndjson"
    index_path.parent.mkdir(parents=True, exist_ok=True)
    index_path.write_text("not-json-at-all\n", encoding="utf-8")

    result = harness.invoke(str(source))

    assert result.exit_code == 0
    assert len(harness.gateway.requests) == 1
    lines = index_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2


def test_no_save_records_nothing_in_the_index(harness: Harness, tmp_path: Path) -> None:
    source = make_audio(tmp_path)

    result = harness.invoke("--no-save", "--json", str(source))

    assert result.exit_code == 0
    assert not (harness.output_root / "index.ndjson").exists()


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX file permissions")
def test_unreadable_stored_markdown_falls_through_to_processing(
    harness: Harness, tmp_path: Path
) -> None:
    if sys.platform != "win32" and os.geteuid() == 0:
        pytest.skip("root ignores file permission bits")
    source = make_audio(tmp_path)
    harness.invoke(str(source), "--stdout")
    saved_markdown = next((harness.output_root / "transcriptions").glob("*.md"))
    saved_markdown.chmod(0o000)

    try:
        result = harness.invoke(str(source), "--stdout")
    finally:
        saved_markdown.chmod(0o600)

    assert result.exit_code == 0
    assert len(harness.gateway.requests) == 2
    assert "Skipping duplicate:" not in result.stderr


def test_diarize_on_default_model_sends_segment_and_records_it(
    harness: Harness,
    tmp_path: Path,
) -> None:
    source = make_audio(tmp_path)

    result = harness.invoke(str(source), "--diarize", "--json")

    assert result.exit_code == 0, result.output
    request = harness.gateway.requests[0]
    assert isinstance(request, TranscriptionRequest)
    assert request.timestamps == ("segment",)


def test_speaker_help_discloses_privacy_before_example() -> None:
    result = CliRunner().invoke(cli, ["transcribe", "--help"])
    assert result.exit_code == 0
    help_text = " ".join(result.stdout.split())
    assert "--speaker NAME=FILE" in help_text
    for term in ("Public Preview", "zero data retention", "30", "shell history", "PCM WAV"):
        assert help_text.index(term) < help_text.index("--speaker Alice=")


def _use_mock_transport(
    monkeypatch: pytest.MonkeyPatch, handle: Callable[[httpx2.Request], httpx2.Response]
) -> None:
    @contextmanager
    def factory(
        *, api_key: str, debug_logger: _DebugLogger | None = None
    ) -> Generator[Mistral, None, None]:
        with (
            httpx2.Client(transport=httpx2.MockTransport(handle)) as transport,
            Mistral(api_key=api_key, client=transport, debug_logger=debug_logger) as client,
        ):
            yield client

    monkeypatch.setattr(
        transcribe_cli, "create_gateway", lambda key: MistralGateway(key, client_factory=factory)
    )


@pytest.mark.parametrize("status", [200, 422])
def test_speaker_cli_keeps_private_data_out_of_output(
    harness: Harness,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    status: int,
) -> None:
    source = make_audio(tmp_path)
    clip = make_wav(tmp_path, "private-voice.wav", fill=65)
    other = make_wav(tmp_path, "second-voice.wav", fill=66)
    clips = {
        "Ada": base64.b64encode(wav_bytes(fill=65)).decode(),
        "Unmatched": base64.b64encode(wav_bytes(fill=66)).decode(),
    }
    signed = "https://example.test/clip?signature=private-signature"
    bodies: list[bytes] = []

    def handle(request: httpx2.Request) -> httpx2.Response:
        bodies.append(request.content)
        if status != 200:
            return httpx2.Response(
                status,
                content=request.content + signed.encode() + b"config-secret",
                headers={"x-detail": "private-header"},
            )
        return httpx2.Response(
            200,
            json={
                "model": "voxtral-mini-transcribe-3",
                "usage": {},
                "language": None,
                "text": "config-secret",
                "segments": [
                    {
                        "type": "transcription_segment",
                        "start": 0,
                        "end": 1,
                        "speaker_id": "Ada",
                        "text": "Hi " + clips["Ada"],
                    }
                ],
                "speaker_references": clips,
                "extra": [
                    {"speaker_references": clips},
                    {clips["Unmatched"]: "config-secret"},
                    {"Unmatched": clips["Unmatched"][:64] + " (truncated)", "id": 7},
                ],
            },
        )

    _use_mock_transport(monkeypatch, handle)
    caplog.set_level(logging.DEBUG)
    result = harness.invoke(
        str(source),
        "--debug",
        "--json",
        "--speaker",
        f"Ada={clip}",
        "--speaker",
        f"Unmatched={other}",
        env={"MISTRAL_DEBUG": "1"},
    )
    assert result.exit_code == (0 if status == 200 else 1), result.stderr[:500]
    (body,) = bodies
    assert json.dumps(clips, separators=(",", ":")).encode() in body
    assert clip.name.encode() not in body and other.name.encode() not in body
    files = [path for path in harness.output_root.rglob("*") if path.is_file()]
    saved = "".join(path.read_text("utf-8") for path in files)
    diagnostics = result.stderr + caplog.text
    for private in (
        clip.name,
        other.name,
        "A" * 64,
        "B" * 64,
        "RIFF",
        clips["Ada"][:64],
        clips["Unmatched"][:64],
        "config-secret",
        "private-signature",
        "private-header",
        "Unmatched",
        '"speaker_references"',
    ):
        assert private not in diagnostics + result.stdout + saved
    assert "Ada" not in diagnostics
    record, summary = parse_ndjson(result.stdout)
    assert record["schema_version"] == summary["schema_version"] == 2
    if status == 200:
        assert record["status"] == "ok" and summary["succeeded"] == 1
        assert sorted(path.suffix for path in files) == [".json", ".md", ".ndjson"]
        envelope = json.loads(next(p for p in files if p.suffix == ".json").read_text("utf-8"))
        assert record["envelope"] == envelope
        assert envelope["schema_version"] == 1
        assert "Ada" not in json.dumps(envelope["request"])
        assert len(envelope["request"]["speaker_references_sha256"]) == 64
        assert envelope["response"]["extra"] == [{}, {"[REDACTED]": "[REDACTED]"}, {"id": 7}]
        assert envelope["response"]["segments"][0]["speaker_id"] == "Ada"
        assert "Ada:** Hi [REDACTED]" in saved
        index = (harness.output_root / "index.ndjson").read_text("utf-8")
        assert "Ada" not in index
        assert json.loads(index)["schema_version"] == 1
    else:
        assert record["status"] == "error" and summary["failed"] == 1
        error = cast("dict[str, JSONValue]", record["error"])
        assert error["code"] == "api_error" and error["status_code"] == 422
        assert "Ada" not in result.stdout
        assert not files


@pytest.mark.parametrize(
    "case", ["url", "bad-url", "late-url", "syntax", "clip", "empty", "model", "word"]
)
@pytest.mark.parametrize("mode", [(), ("--dry-run",)], ids=["run", "dry"])
def test_speaker_usage_errors_precede_runner(
    harness: Harness,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
    mode: tuple[str, ...],
) -> None:
    def unexpected(*args: object, **kwargs: object) -> None:
        pytest.fail("Invalid speaker invocation reached the runner")

    monkeypatch.setattr(transcribe_cli, "run_batch", unexpected)
    signed = "https://example.test/voice?signature=private-signature"
    args, message = {
        "url": ([signed], "source 2"),
        "bad-url": (["https://[bad?private-signature"], "source 2"),
        "late-url": (["", signed], "source 3"),
        "syntax": (["--speaker", "private-input"], "--speaker 2"),
        "clip": (["--speaker", f"Other={signed}"], "--speaker 2"),
        "empty": (["--speaker", "Other="], "--speaker 2"),
        "model": (["--model", "private-input"], "--model"),
        "word": (["--timestamps", "word"], "--timestamps"),
    }[case]
    result = harness.invoke(
        str(make_audio(tmp_path)),
        "--json",
        "--debug",
        "--speaker",
        f"HiddenName={make_wav(tmp_path, 'private-clip.wav')}",
        *args,
        *mode,
    )
    assert result.exit_code == 2 and result.stdout == ""
    assert message in result.stderr
    for value in ("private-", "HiddenName", "example.test", "https://"):
        assert value not in result.stderr
    assert not harness.output_root.exists()


def test_keyless_speaker_dry_run_does_not_load_sdk(harness: Harness, tmp_path: Path) -> None:
    harness.config_path.unlink()
    args = [
        "transcribe",
        "--dry-run",
        "--json",
        "--speaker",
        f"Hidden={make_wav(tmp_path)}",
        "--language",
        "en",
        "--context-bias",
        "test",
        str(make_audio(tmp_path)),
    ]
    script = """
import sys
from click.testing import CliRunner
from moxtral.cli.main import cli
result = CliRunner().invoke(cli, sys.argv[1:])
assert result.exit_code == 0, result.stderr
assert not {"httpx", "httpx2", "pydantic", "mistralai"}.intersection(sys.modules)
print(result.stdout, end="")
"""
    run = subprocess.run([sys.executable, "-c", script, *args], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    record, summary = parse_ndjson(run.stdout)
    assert record["status"] == "dry_run" and summary["succeeded"] == 1
    request = cast("dict[str, JSONValue]", record["request"])
    assert request["diarize"] is True and request["timestamps"] == ["segment"]
    assert request["language"] == "en" and request["context_bias"] == ["test"]
    assert "speaker_references_sha256" in request
    assert "Hidden" not in run.stdout and "ref.wav" not in run.stdout
    assert not (tmp_path / ".moxtral").exists()


def test_speaker_duplicate_identity_and_force(harness: Harness, tmp_path: Path) -> None:
    source = str(make_audio(tmp_path))
    a, b = make_wav(tmp_path), make_wav(tmp_path, "b.wav", fill=2)
    args = [source, "--json", "--speaker", f"A={a}", "--speaker", f"B={b}"]
    assert harness.invoke(*args).exit_code == 0
    harness.config_path.unlink()
    before = (harness.output_root / "index.ndjson").read_bytes()
    reordered = [source, "--json", "--speaker", f"B={b}", "--speaker", f"A={a}"]
    dry = harness.invoke(*reordered, "--dry-run")
    assert dry.exit_code == 0 and "duplicate" in parse_ndjson(dry.stdout)[0]
    skip = harness.invoke(*reordered)
    assert skip.exit_code == 0 and parse_ndjson(skip.stdout)[0]["status"] == "skipped"
    assert (harness.output_root / "index.ndjson").read_bytes() == before
    assert len(harness.gateway.requests) == 1
    assert harness.invoke(*args, "--force").exit_code == 3
    env = {"MISTRAL_API_KEY": "test-key"}
    assert harness.invoke(*args, "--force", env=env).exit_code == 0
    swapped = harness.invoke(source, "--speaker", f"A={b}", "--speaker", f"B={a}", env=env)
    assert swapped.exit_code == 0
    assert len(harness.gateway.requests) == 3
    assert len((harness.output_root / "index.ndjson").read_bytes().splitlines()) == 3


@pytest.mark.parametrize("case", ["missing", "blank", "bad-time", "none", "generic"])
def test_speaker_warnings_preserve_paid_results(
    harness: Harness, tmp_path: Path, case: str
) -> None:
    args = [str(make_audio(tmp_path)), "--speaker", f"Hidden={make_wav(tmp_path)}", "--stdout"]
    segment: dict[str, JSONValue] = {"start": 1, "end": 2, "text": "Hi"}
    if case != "missing":
        segment["speaker_id"] = "  " if case == "blank" else "speaker_1"
    if case == "bad-time":
        segment["end"] = 0
    harness.gateway.response = {
        "text": "fallback",
        "segments": [] if case == "none" else [segment, segment],
    }
    result = harness.invoke(*args)
    assert result.exit_code == 0
    assert result.stderr.count("Warning:") == (0 if case == "generic" else 1)
    assert "Hidden" not in result.output
    assert ("fallback" in result.stdout) == (case in {"none", "bad-time"})
    if case == "generic":
        assert "speaker_1:** Hi" in result.stdout
    if case in {"missing", "blank"}:
        assert result.stdout.count("]:** Hi") == 2
    saved = next(harness.output_root.rglob("*.json"))
    assert json.loads(saved.read_text("utf-8"))["response"] == harness.gateway.response
    rerun = harness.invoke(*args)
    assert rerun.exit_code == 0 and rerun.stdout == result.stdout
    assert "Skipping duplicate:" in rerun.stderr and len(harness.gateway.requests) == 1
    quiet = harness.invoke(*args, "--quiet", "--force")
    assert quiet.exit_code == 0 and quiet.stderr == ""


@pytest.mark.parametrize("case", ["missing-start", "numeric-speaker", "segments-only"])
def test_sdk_segment_failures_save_and_skip_the_private_paid_result(
    harness: Harness,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    case: str,
) -> None:
    clip = make_wav(tmp_path, "private-voice.wav", fill=255)
    encoded = base64.urlsafe_b64encode(clip.read_bytes()).decode().rstrip("=")
    segment: dict[str, JSONValue] = {
        "type": "transcription_segment",
        "end": 2,
        "text": "Hi",
        "speaker_id": "speaker_1",
    }
    if case != "missing-start":
        segment.update(start=1, speaker_id=17)
    payload = {
        "model": "voxtral-mini-transcribe-3",
        "usage": {},
        "language": None,
        "text": "" if case == "segments-only" else "fallback",
        "segments": [segment],
    }
    calls = 0

    def handle(request: httpx2.Request) -> httpx2.Response:
        nonlocal calls
        calls += 1
        return httpx2.Response(
            200,
            json={
                **payload,
                "speaker_references": {"Hidden": encoded},
                "echo": {encoded[:64]: json.dumps({"Hidden": encoded}, indent=2)},
                "extra": "config-secret",
            },
        )

    _use_mock_transport(monkeypatch, handle)
    monkeypatch.setenv("MISTRAL_DEBUG", "1")
    caplog.set_level(logging.DEBUG)
    args = [str(make_audio(tmp_path)), "--speaker", f"Hidden={clip}", "--stdout", "--debug"]
    result = harness.invoke(*args)
    assert result.exit_code == 0, result.stderr[:500]
    assert result.stderr.count("Warning:") == 1
    assert ("fallback" if case == "missing-start" else "]:** Hi") in result.stdout
    assert next(harness.output_root.rglob("*.md")).read_text("utf-8") == result.stdout
    saved = next(harness.output_root.rglob("*.json")).read_text("utf-8")
    assert json.loads(saved)["response"] == {
        **payload,
        "echo": {"[REDACTED]": "[REDACTED]"},
        "extra": "[REDACTED]",
    }
    index = (harness.output_root / "index.ndjson").read_text("utf-8")
    assert len(index.splitlines()) == 1
    rerun = harness.invoke(*args)
    assert rerun.exit_code == 0 and rerun.stdout == result.stdout
    assert "Skipping duplicate:" in rerun.stderr and calls == 1
    for private in (clip.name, "Hidden", "RIFF", encoded[:32], "config-secret"):
        assert private not in result.output + rerun.output + saved + index + caplog.text


@pytest.mark.parametrize("bad_source", ["missing.mp3", ""], ids=["missing", "empty"])
def test_speaker_mixed_local_sources_no_save(
    harness: Harness, tmp_path: Path, bad_source: str
) -> None:
    harness.gateway.response = {
        "segments": [{"start": 0, "end": 2, "text": "Hi", "speaker_id": "Ada"}],
    }
    result = harness.invoke(
        str(make_audio(tmp_path)),
        bad_source,
        str(make_audio(tmp_path, "last.mp3")),
        "--speaker",
        f"Ada={make_wav(tmp_path)}",
        "--json",
        "--no-save",
    )
    assert result.exit_code == 1
    records = parse_ndjson(result.stdout)
    assert [r["status"] for r in records] == ["ok", "error", "ok", "summary"]
    assert cast("dict[str, JSONValue]", records[1]["error"])["code"] == "input_error"
    assert records[-1]["succeeded"] == 2 and records[-1]["failed"] == 1
    first, last = harness.gateway.requests
    assert isinstance(first, TranscriptionRequest) and isinstance(last, TranscriptionRequest)
    assert first.speaker_references is last.speaker_references
    assert first.speaker_references[0].wav == wav_bytes()
    assert not harness.output_root.exists()
