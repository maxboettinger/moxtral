from __future__ import annotations

import errno
import json
import os
import select
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import pytest
from click.testing import _NamedTextIOWrapper
from conftest import (
    CommandName,
    FakeSdkError,
    Harness,
    make_audio,
    make_pdf,
    make_wav,
    parse_ndjson,
)

import moxtral.cli.runner as runner
from moxtral.config import ConfigStore
from moxtral.console import ConsoleBundle
from moxtral.dedupe import DedupeIndex, DedupeMatch
from moxtral.errors import PersistenceError
from moxtral.models import JSONValue, SavedResult
from moxtral.schema import record_schema
from moxtral.storage import ResultStore

SourceFactory = Callable[[str], Path]


@pytest.fixture(params=["ocr", "transcribe"])
def operation(request: pytest.FixtureRequest) -> CommandName:
    return cast(CommandName, request.param)


@pytest.fixture
def make_source(tmp_path: Path, operation: CommandName) -> SourceFactory:
    def write_source(stem: str) -> Path:
        if operation == "ocr":
            return make_pdf(tmp_path, f"{stem}.pdf")
        return make_audio(tmp_path, f"{stem}.mp3")

    return write_source


@pytest.fixture
def saved_dir(harness: Harness) -> Path:
    return harness.output_root / ("ocr" if harness.operation == "ocr" else "transcriptions")


@pytest.mark.parametrize(
    ("arguments", "extensions"),
    [
        (("--format", "md"), {".md"}),
        (("--format", "json"), {".json"}),
        (("--format", "both"), {".md", ".json"}),
    ],
)
def test_format_selects_persisted_files(
    harness: Harness,
    make_source: SourceFactory,
    saved_dir: Path,
    arguments: tuple[str, ...],
    extensions: set[str],
) -> None:
    source = make_source("sample")

    result = harness.invoke(str(source), *arguments)

    assert result.exit_code == 0
    files = set(saved_dir.iterdir())
    assert {path.suffix for path in files} == extensions


def test_custom_output_directory_is_used(
    harness: Harness, make_source: SourceFactory, saved_dir: Path, tmp_path: Path
) -> None:
    source = make_source("sample")
    output_dir = tmp_path / "custom-output"

    result = harness.invoke(str(source), "--output-dir", str(output_dir))

    assert result.exit_code == 0
    assert {path.suffix for path in output_dir.iterdir()} == {".md", ".json"}
    assert not saved_dir.exists()


def _dangling_symlink(tmp_path: Path) -> Path:
    link = tmp_path / "unmounted-disk"
    link.symlink_to(tmp_path / "missing-target")
    return link


def _read_only_directory(tmp_path: Path) -> Path:
    directory = tmp_path / "read-only"
    directory.mkdir(mode=0o500)
    return directory


@pytest.mark.skipif(os.name != "posix", reason="POSIX symlinks and directory modes")
@pytest.mark.parametrize("make_output_dir", [_dangling_symlink, _read_only_directory])
def test_unusable_output_directory_fails_before_the_paid_request(
    harness: Harness,
    make_source: SourceFactory,
    tmp_path: Path,
    make_output_dir: Callable[[Path], Path],
) -> None:
    if os.geteuid() == 0:
        pytest.skip("root can write to a read-only directory")
    source = make_source("sample")
    output_dir = make_output_dir(tmp_path)

    result = harness.invoke(str(source), "--output-dir", str(output_dir), "--json")

    assert result.exit_code == 1
    assert harness.gateway.requests == []
    error = cast("dict[str, JSONValue]", parse_ndjson(result.stdout)[0]["error"])
    assert error["code"] == "persistence_error"
    assert str(output_dir) in result.stderr
    assert not (tmp_path / "missing-target").exists()


def test_keyboard_interrupt_aborts_and_does_not_process_later_sources(
    harness: Harness,
    make_source: SourceFactory,
    saved_dir: Path,
) -> None:
    first = make_source("first")
    later = make_source("later")
    harness.gateway.failures[str(first)] = KeyboardInterrupt()

    result = harness.invoke(str(first), str(later))

    assert result.exit_code != 0
    assert "Aborted!" in result.stderr
    assert [request.source.path for request in harness.gateway.requests] == [first]
    assert list(saved_dir.iterdir()) == []


def test_multiple_stdout_documents_have_one_separator_between_successes(
    harness: Harness,
    make_source: SourceFactory,
    saved_dir: Path,
) -> None:
    sources = [
        make_source("first"),
        make_source("second"),
        make_source("third"),
    ]

    result = harness.invoke(*(str(source) for source in sources), "--stdout")

    assert result.exit_code == 0
    saved = sorted(saved_dir.glob("*.md"))
    expected = "\n\n---\n\n".join(path.read_text(encoding="utf-8") for path in saved)
    assert result.stdout == expected
    assert result.stdout.count("\n\n---\n\n") == 2
    assert not result.stdout.startswith("---")


def test_failed_middle_source_continues_saves_successes_and_separates_stdout(
    harness: Harness,
    make_source: SourceFactory,
    saved_dir: Path,
) -> None:
    first = make_source("first")
    middle = make_source("middle")
    third = make_source("third")
    harness.gateway.failures[str(middle)] = RuntimeError("private response body")

    result = harness.invoke(
        str(first),
        str(middle),
        str(third),
        "--stdout",
        "--format",
        "md",
    )

    assert result.exit_code == 1
    assert [request.source.path for request in harness.gateway.requests] == [
        first,
        middle,
        third,
    ]
    saved = sorted(saved_dir.glob("*.md"))
    assert [path.name.rsplit("-", maxsplit=1)[-1] for path in saved] == [
        f"{first.name}.md",
        f"{third.name}.md",
    ]
    expected = "\n\n---\n\n".join(path.read_text(encoding="utf-8") for path in saved)
    assert result.stdout == expected
    assert str(middle) in result.stderr
    assert "Unexpected failure" in result.stderr
    assert "2 succeeded, 1 failed" in result.stderr
    assert "private response body" not in result.stderr


def test_second_identical_invocation_skips_duplicate(
    harness: Harness, make_source: SourceFactory
) -> None:
    source = make_source("sample")

    first = harness.invoke(str(source))
    assert first.exit_code == 0

    second = harness.invoke(str(source))

    assert second.exit_code == 0
    assert len(harness.gateway.requests) == 1
    assert "Skipping duplicate:" in second.stderr
    assert "Existing:" in second.stderr
    assert "0 succeeded, 0 failed, 1 skipped" in second.stderr


@pytest.mark.parametrize(
    "damaged_line",
    [b"\xff\n", b'{"\\u0061":' + b"[" * 200_000 + b"\n"],
    ids=["invalid-utf-8", "deep-nesting"],
)
@pytest.mark.parametrize(
    ("arguments", "message"),
    [((), "Skipping duplicate:"), (("--dry-run",), "Would skip (duplicate):")],
    ids=["real-run", "dry-run"],
)
def test_damaged_index_line_does_not_hide_the_other_entries(
    harness: Harness,
    make_source: SourceFactory,
    damaged_line: bytes,
    arguments: tuple[str, ...],
    message: str,
) -> None:
    source = make_source("sample")
    harness.invoke(str(source))
    index_path = harness.output_root / "index.ndjson"
    index_path.write_bytes(damaged_line + index_path.read_bytes())

    result = harness.invoke(str(source), *arguments)

    assert result.exit_code == 0, result.stderr
    assert message in result.stderr
    assert len(harness.gateway.requests) == 1


_batch_modes = pytest.mark.parametrize(
    ("operation", "named"),
    [("ocr", False), ("transcribe", False), ("transcribe", True)],
    ids=["ocr", "transcribe", "named"],
)


@pytest.fixture
def speaker_flags(named: bool, tmp_path: Path) -> tuple[str, ...]:
    if named:
        return "--speaker", f"Ada={make_wav(tmp_path)}"
    return ()


@pytest.mark.parametrize("flag", ["--stdout", "--json"])
@_batch_modes
def test_failed_stdout_does_not_repeat_paid_request(
    speaker_flags: tuple[str, ...],
    harness: Harness,
    make_source: SourceFactory,
    monkeypatch: pytest.MonkeyPatch,
    flag: str,
) -> None:
    source = make_source("sample")

    def fail_write(self: ConsoleBundle, payload: str) -> None:
        raise BrokenPipeError("reader closed")

    with monkeypatch.context() as patch:
        patch.setattr(ConsoleBundle, "write_stdout", fail_write)
        first = harness.invoke(*speaker_flags, str(source), flag)

    assert isinstance(first.exception, BrokenPipeError)
    second = harness.invoke(*speaker_flags, str(source), flag)
    assert second.exit_code == 0
    assert "Skipping duplicate:" in second.stderr
    assert len(harness.gateway.requests) == 1


def test_force_reprocesses_and_records_a_second_index_entry(
    harness: Harness, make_source: SourceFactory
) -> None:
    source = make_source("sample")
    harness.invoke(str(source))

    result = harness.invoke("--force", str(source))

    assert result.exit_code == 0
    assert len(harness.gateway.requests) == 2
    index_lines = (
        (harness.output_root / "index.ndjson").read_text(encoding="utf-8").strip().splitlines()
    )
    assert len(index_lines) == 2


@pytest.mark.parametrize(
    "url",
    [
        "https://example.test/file.bin?token=config-secret",
        "https://example.test/config-secret/file.bin",
        "https://example.test/config-secret",
    ],
    ids=["query", "path", "last-path-segment"],
)
def test_known_key_in_a_url_or_model_never_reaches_the_index_or_a_file_name(
    harness: Harness, saved_dir: Path, url: str
) -> None:
    result = harness.invoke(url, "--model", "model-config-secret")

    assert result.exit_code == 0, result.stderr
    index_text = (harness.output_root / "index.ndjson").read_text(encoding="utf-8")
    assert "config-secret" not in index_text
    assert "model-[REDACTED]" in index_text
    assert [path.name for path in saved_dir.iterdir() if "config-secret" in path.name] == []


def test_output_dir_with_a_known_key_is_not_indexed(
    harness: Harness, make_source: SourceFactory, tmp_path: Path
) -> None:
    source = make_source("sample")
    output_dir = tmp_path / "config-secret"
    unrelated = tmp_path / "[REDACTED]"
    unrelated.mkdir()

    for _ in range(2):
        result = harness.invoke(str(source), "--output-dir", str(output_dir), "--stdout")
        assert result.exit_code == 0, result.stderr
        assert (
            "Warning: could not record result for duplicate detection: "
            "the result path contains an API key." in result.stderr
        )
        assert "config-secret" not in result.stderr
        for saved in output_dir.glob("*.md"):
            (unrelated / saved.name).write_text("unrelated content", encoding="utf-8")

    assert "unrelated content" not in result.stdout
    assert len(harness.gateway.requests) == 2
    assert not (harness.output_root / "index.ndjson").exists()


def test_url_with_a_known_key_is_the_same_source_wherever_the_key_comes_from(
    harness: Harness,
) -> None:
    url = "https://example.test/file.bin?token=config-secret"
    harness.invoke(url)
    ConfigStore(harness.config_path).unset("api-key")
    from_environment = {"MISTRAL_API_KEY": "config-secret"}

    same = harness.invoke(url, env=from_environment)
    preview = harness.invoke(url, "--dry-run", env=from_environment)
    other = harness.invoke(f"{url}&page=2", env=from_environment)

    assert "Skipping duplicate:" in same.stderr
    assert "Would skip (duplicate):" in preview.stderr
    assert "1 succeeded, 0 failed, 0 skipped" in other.stderr
    assert len(harness.gateway.requests) == 2


def test_environment_api_key_takes_precedence_without_leaking(
    harness: Harness,
    make_source: SourceFactory,
) -> None:
    source = make_source("sample")
    secret = "environment-secret-value"

    result = harness.invoke(
        str(source),
        env={"MISTRAL_API_KEY": secret},
    )

    assert result.exit_code == 0
    assert harness.api_keys == [secret]
    assert secret not in result.stdout + result.stderr
    assert "config-secret" not in result.stdout + result.stderr


@pytest.mark.parametrize(
    ("status_code", "message"),
    [
        (401, "Authentication failed"),
        (429, "rate limit"),
        (None, "Unexpected failure"),
    ],
)
def test_sdk_errors_are_safe_without_body_or_traceback(
    harness: Harness,
    make_source: SourceFactory,
    status_code: int | None,
    message: str,
) -> None:
    secret = "sdk-secret"
    source = make_source("sample")
    harness.gateway.failures[str(source)] = FakeSdkError(status_code, secret)

    result = harness.invoke(str(source))

    assert result.exit_code == 1
    assert message in result.stderr
    assert "private response body" not in result.stderr
    assert secret not in result.stderr
    assert "Traceback" not in result.stderr


def test_terminal_controls_cannot_split_secret_in_persisted_markdown_or_stdout(
    harness: Harness,
    make_source: SourceFactory,
    saved_dir: Path,
) -> None:
    secret = "mistral-secret-key"
    payload = "mistral-\x1b[31msecret-key"
    source = make_source("sample")
    text = f"before {payload} after"
    if harness.operation == "ocr":
        harness.gateway.response = {"pages": [{"index": 0, "markdown": text}]}
    else:
        harness.gateway.response = {"text": text}

    result = harness.invoke(
        str(source),
        "--stdout",
        "--format",
        "md",
        env={"MISTRAL_API_KEY": secret},
    )

    saved = next(saved_dir.glob("*.md"))
    persisted = saved.read_text(encoding="utf-8")
    assert result.exit_code == 0
    assert result.stdout == persisted
    assert secret not in result.stdout + result.stderr + persisted
    assert "[REDACTED]" in persisted


def _names(directory: Path) -> list[str]:
    return sorted(path.name for path in directory.iterdir())


def _index_lines(harness: Harness) -> int:
    return len((harness.output_root / "index.ndjson").read_text(encoding="utf-8").splitlines())


@pytest.mark.parametrize("extra", [(), ("--json",), ("--stdout",)])
def test_duplicate_skip_copies_the_saved_files_to_output_dir(
    harness: Harness,
    make_source: SourceFactory,
    saved_dir: Path,
    tmp_path: Path,
    extra: tuple[str, ...],
) -> None:
    source = make_source("sample")
    harness.invoke(str(source))
    output_dir = tmp_path / "custom-output"

    result = harness.invoke(str(source), "--output-dir", str(output_dir), *extra)

    assert result.exit_code == 0, result.stderr
    assert len(harness.gateway.requests) == 1
    assert len(harness.api_keys) == 1
    assert _index_lines(harness) == 1
    assert _names(output_dir) == _names(saved_dir)
    for copy in output_dir.iterdir():
        assert copy.read_bytes() == (saved_dir / copy.name).read_bytes()
        if os.name == "posix":
            assert copy.stat().st_mode & 0o777 == 0o600
        assert f"Saved: {copy}\n" in result.stderr
    assert "Skipping duplicate:" in result.stderr
    if extra == ("--json",):
        records = parse_ndjson(result.stdout)
        _assert_records_match_schema(records)
        existing = cast("dict[str, JSONValue]", records[0]["existing"])
        saved = cast("dict[str, JSONValue]", records[0]["saved"])
        assert Path(cast(str, existing["markdown"])).parent == saved_dir.resolve()
        assert saved == {
            "markdown": str(next(output_dir.glob("*.md"))),
            "json": str(next(output_dir.glob("*.json"))),
        }


def test_skipped_record_without_output_dir_has_null_saved_paths(
    harness: Harness, make_source: SourceFactory
) -> None:
    source = make_source("sample")
    harness.invoke(str(source))

    result = harness.invoke(str(source), "--json")

    records = parse_ndjson(result.stdout)
    _assert_records_match_schema(records)
    assert records[0]["saved"] == {"markdown": None, "json": None}


@pytest.mark.parametrize("first_format", ["md", "both"])
def test_copy_follows_format_when_the_match_covers_only_the_needed_files(
    harness: Harness, make_source: SourceFactory, tmp_path: Path, first_format: str
) -> None:
    source = make_source("sample")
    harness.invoke(str(source), "--format", first_format)
    output_dir = tmp_path / "custom-output"

    result = harness.invoke(
        str(source), "--format", "md", "--output-dir", str(output_dir), "--json"
    )

    assert result.exit_code == 0, result.stderr
    assert len(harness.gateway.requests) == 1
    assert [path.suffix for path in output_dir.iterdir()] == [".md"]
    saved = cast("dict[str, JSONValue]", parse_ndjson(result.stdout)[0]["saved"])
    assert saved["json"] is None
    assert saved["markdown"] == str(next(output_dir.glob("*.md")))


@pytest.mark.parametrize("where", ["other", "same"])
def test_repeated_copy_writes_nothing_new(
    harness: Harness, make_source: SourceFactory, saved_dir: Path, tmp_path: Path, where: str
) -> None:
    source = make_source("sample")
    output_dir = saved_dir if where == "same" else tmp_path / "custom-output"
    harness.invoke(str(source), "--output-dir", str(output_dir))
    first = harness.invoke(str(source), "--output-dir", str(output_dir), "--json")
    names = _names(output_dir)

    second = harness.invoke(str(source), "--output-dir", str(output_dir), "--json")

    assert second.exit_code == 0, second.stderr
    assert _names(output_dir) == names
    assert len(names) == 2
    assert parse_ndjson(second.stdout)[0]["saved"] == parse_ndjson(first.stdout)[0]["saved"]
    if where == "same":
        record = parse_ndjson(second.stdout)[0]
        existing = cast("dict[str, JSONValue]", record["existing"])
        saved = cast("dict[str, JSONValue]", record["saved"])
        assert Path(cast(str, saved["markdown"])).resolve() == Path(cast(str, existing["markdown"]))


def test_copy_with_other_content_at_the_name_uses_the_next_suffix_for_the_pair(
    harness: Harness, make_source: SourceFactory, saved_dir: Path, tmp_path: Path
) -> None:
    source = make_source("sample")
    harness.invoke(str(source))
    output_dir = tmp_path / "custom-output"
    output_dir.mkdir()
    (markdown,) = saved_dir.glob("*.md")
    (output_dir / markdown.name).write_text("other content", encoding="utf-8")

    result = harness.invoke(str(source), "--output-dir", str(output_dir))

    assert result.exit_code == 0, result.stderr
    assert (output_dir / markdown.name).read_text(encoding="utf-8") == "other content"
    stamp, rest = markdown.name.split("-", maxsplit=1)
    json_name = markdown.name.removesuffix(".md") + ".json"
    assert (output_dir / f"{stamp}-1-{rest}").read_bytes() == markdown.read_bytes()
    assert (output_dir / f"{stamp}-1-{json_name.split('-', maxsplit=1)[1]}").is_file()
    assert not (output_dir / json_name).exists()


def test_failed_copy_fails_its_source_without_an_api_call_and_later_sources_go_on(
    harness: Harness,
    make_source: SourceFactory,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    duplicate, later = make_source("duplicate"), make_source("later")
    harness.invoke(str(duplicate))
    output_dir = tmp_path / "custom-output"

    def fail_copy(*arguments: object) -> SavedResult:
        raise PersistenceError("Could not copy result: disk full.")

    monkeypatch.setattr(ResultStore, "copy", fail_copy)
    result = harness.invoke(str(duplicate), str(later), "--output-dir", str(output_dir), "--json")

    assert result.exit_code == 1
    records = parse_ndjson(result.stdout)
    _assert_records_match_schema(records)
    assert [record["status"] for record in records] == ["error", "ok", "summary"]
    error = cast("dict[str, JSONValue]", records[0]["error"])
    assert error["code"] == "persistence_error"
    assert [request.source.path for request in harness.gateway.requests] == [duplicate, later]
    assert "Skipping duplicate:" not in result.stderr


def test_dry_run_copies_nothing(
    harness: Harness, make_source: SourceFactory, tmp_path: Path
) -> None:
    source = make_source("sample")
    harness.invoke(str(source))
    output_dir = tmp_path / "custom-output"

    result = harness.invoke(str(source), "--output-dir", str(output_dir), "--dry-run")

    assert result.exit_code == 0, result.stderr
    assert not output_dir.exists()


def test_copy_redacts_a_known_key_in_the_output_dir(
    harness: Harness, make_source: SourceFactory, tmp_path: Path
) -> None:
    source = make_source("sample")
    harness.invoke(str(source))
    output_dir = tmp_path / "config-secret"

    result = harness.invoke(str(source), "--output-dir", str(output_dir), "--json")

    assert result.exit_code == 0, result.stderr
    assert len(list(output_dir.iterdir())) == 2
    assert "config-secret" not in result.stdout + result.stderr
    assert "Saved: " in result.stderr
    assert _index_lines(harness) == 1


def test_dry_run_accepts_no_save_without_an_output_stream(
    harness: Harness,
    make_source: SourceFactory,
    saved_dir: Path,
) -> None:
    source = make_source("sample")

    result = harness.invoke(str(source), "--dry-run", "--no-save")

    assert result.exit_code == 0, result.stderr
    assert "Would process:" in result.stderr
    assert harness.gateway.requests == []
    assert not saved_dir.exists()


def test_dry_run_json_redacts_a_known_key_in_the_request_like_a_real_run(
    harness: Harness, make_source: SourceFactory
) -> None:
    arguments = [str(make_source("sample")), "--json", "--model", "model-config-secret"]
    if harness.operation == "transcribe":
        arguments += ["--context-bias", "config-secret", "--context-bias", "plain"]

    new = harness.invoke(*arguments, "--dry-run")
    real = harness.invoke(*arguments)
    duplicate = harness.invoke(*arguments, "--dry-run")

    for result in (new, real, duplicate):
        assert result.exit_code == 0, result.stderr
        assert "config-secret" not in result.stdout
    new_record, real_record, duplicate_record = (
        parse_ndjson(result.stdout)[0] for result in (new, real, duplicate)
    )
    assert "duplicate" not in new_record
    assert "duplicate" in duplicate_record
    expected = cast("dict[str, JSONValue]", real_record["envelope"])["request"]
    assert new_record["request"] == duplicate_record["request"] == expected


@pytest.mark.parametrize("readable", [True, False])
def test_dry_run_with_stdout_predicts_the_skip_of_the_real_run(
    harness: Harness, make_source: SourceFactory, saved_dir: Path, readable: bool
) -> None:
    source = make_source("sample")
    harness.invoke(str(source))
    if not readable:
        (markdown,) = saved_dir.glob("*.md")
        markdown.write_bytes(b"\xff")

    preview = harness.invoke(str(source), "--stdout", "--dry-run")
    real = harness.invoke(str(source), "--stdout")

    assert preview.stdout == ""
    assert ("Would skip (duplicate):" in preview.stderr) is readable
    assert ("Would process:" in preview.stderr) is not readable
    assert ("Skipping duplicate:" in real.stderr) is readable
    assert len(harness.gateway.requests) == (1 if readable else 2)


@pytest.mark.parametrize("flags", [(), ("--dry-run",)], ids=["run", "dry-run"])
def test_unreadable_newest_markdown_falls_back_to_an_older_result(
    harness: Harness, make_source: SourceFactory, saved_dir: Path, flags: tuple[str, ...]
) -> None:
    source = make_source("sample")
    harness.invoke(str(source))
    (older,) = saved_dir.glob("*.md")
    harness.invoke(str(source), "--force")
    (newest,) = set(saved_dir.glob("*.md")) - {older}
    newest.write_bytes(b"\xff")

    result = harness.invoke(str(source), "--stdout", *flags)

    assert result.exit_code == 0, result.stderr
    assert len(harness.gateway.requests) == 2
    if not flags:
        assert result.stdout == older.read_text(encoding="utf-8")
        assert f"Existing: {older.resolve()}\n" in result.stderr


@pytest.mark.parametrize("dry_run", [(), ("--dry-run",)])
def test_empty_source_file_fails_and_later_sources_go_on(
    harness: Harness,
    make_source: SourceFactory,
    tmp_path: Path,
    dry_run: tuple[str, ...],
) -> None:
    empty = tmp_path / ("empty.pdf" if harness.operation == "ocr" else "empty.mp3")
    empty.touch()
    later = make_source("later")

    result = harness.invoke(str(empty), str(later), *dry_run)

    assert result.exit_code == 1
    assert "source file is empty" in result.stderr
    assert "1 succeeded, 1 failed, 0 skipped." in result.stderr
    sent = [request.source.path for request in harness.gateway.requests]
    assert sent == ([] if dry_run else [later])


@pytest.mark.parametrize("mode", [(), ("--json",), ("--dry-run", "--json")])
@pytest.mark.parametrize(
    ("operation", "arguments", "message"),
    [
        ("ocr", ("--pages", "abc"), "--pages must"),
        ("ocr", ("--timeout", "0"), "--timeout must"),
        ("ocr", ("--image-limit", "3"), "require --include-images"),
        ("ocr", ("--model", " "), "--model must not be blank"),
        ("transcribe", ("--language", " "), "--language must not be blank"),
        ("transcribe", ("--temperature", "nan"), "--temperature must be finite"),
        ("transcribe", ("--context-bias", " "), "--context-bias values must not be blank"),
        (
            "transcribe",
            ("--model", "voxtral-mini-latest", "--language", "de", "--timestamps", "segment"),
            "cannot be combined with --timestamps on Voxtral 2",
        ),
        ("transcribe", ("--timestamps", "word"), "not supported by Voxtral 3"),
    ],
)
def test_bad_option_value_fails_once_before_the_source_loop(
    harness: Harness,
    make_source: SourceFactory,
    arguments: tuple[str, ...],
    message: str,
    mode: tuple[str, ...],
) -> None:
    sources = [str(make_source("a")), str(make_source("b"))]

    result = harness.invoke(*sources, *arguments, *mode)

    assert result.exit_code == 2
    assert result.stdout == ""
    assert result.stderr.count(message) == 1
    assert harness.gateway.requests == []
    assert harness.api_keys == []


def test_input_error_names_the_source_once(harness: Harness, tmp_path: Path) -> None:
    source = str(tmp_path / "missing.pdf")

    result = harness.invoke(source, "--json")

    assert result.exit_code == 1
    assert f"{source}: source path does not exist\n" in result.stderr
    assert result.stderr.count(source) == 1
    record = parse_ndjson(result.stdout)[0]
    assert record["source"] == source
    assert record["error"] == {
        "code": "input_error",
        "message": "source path does not exist",
        "status_code": None,
    }


@pytest.mark.parametrize(
    ("stream", "prefix"),
    [("stderr", "Saved:"), ("stdout", "# "), ("stderr", "Summary:")],
)
def test_full_output_stream_preserves_saved_result_and_index(
    harness: Harness,
    make_source: SourceFactory,
    monkeypatch: pytest.MonkeyPatch,
    stream: str,
    prefix: str,
) -> None:
    source = make_source("sample")
    write = _NamedTextIOWrapper.write
    failures = 0

    def fail_write(output: _NamedTextIOWrapper, text: str) -> int:
        nonlocal failures
        if output.name == f"<{stream}>" and text.startswith(prefix):
            failures += 1
            raise OSError(errno.ENOSPC, "fake full disk")
        return write(output, text)

    with monkeypatch.context() as patch:
        patch.setattr(_NamedTextIOWrapper, "write", fail_write)
        failed = harness.invoke(str(source), "--stdout")

    assert failures == 1
    assert isinstance(failed.exception, SystemExit)
    assert failed.exit_code == 1
    assert failed.stderr.count(f"Error: Could not write to {stream}.\n") == 1
    assert "Traceback" not in failed.stderr
    assert list(harness.output_root.rglob("*.md"))
    assert (harness.output_root / "index.ndjson").is_file()
    retried = harness.invoke(str(source), "--stdout")
    assert retried.exit_code == 0
    assert "Skipping duplicate:" in retried.stderr
    assert len(harness.gateway.requests) == 1


@pytest.mark.parametrize("prefix", ["Processing:", "Warning: duplicate check unavailable"])
def test_failed_progress_output_is_not_a_source_failure(
    harness: Harness,
    make_source: SourceFactory,
    monkeypatch: pytest.MonkeyPatch,
    prefix: str,
) -> None:
    source = make_source("sample")
    (harness.output_root / "index.ndjson").mkdir(parents=True)
    write = _NamedTextIOWrapper.write

    def fail_write(output: _NamedTextIOWrapper, text: str) -> int:
        if text.startswith(prefix):
            raise OSError(errno.ENOSPC, "fake full disk")
        return write(output, text)

    monkeypatch.setattr(_NamedTextIOWrapper, "write", fail_write)
    result = harness.invoke(str(source), "--json")

    assert result.exit_code == 1
    assert result.stdout == ""
    assert result.stderr.endswith("Error: Could not write to stderr.\n")
    assert f"{source}: " not in result.stderr
    assert harness.gateway.requests == []


@pytest.mark.parametrize("flags", [(), ("--dry-run",)], ids=["run", "dry-run"])
def test_failed_duplicate_check_fails_only_its_source(
    harness: Harness,
    make_source: SourceFactory,
    monkeypatch: pytest.MonkeyPatch,
    flags: tuple[str, ...],
) -> None:
    first = make_source("first")
    second = make_source("second")
    lookup = DedupeIndex.lookup
    calls = 0

    def fail_once(index: DedupeIndex, **arguments: Any) -> DedupeMatch | None:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("fake lookup failure")
        return lookup(index, **arguments)

    monkeypatch.setattr(DedupeIndex, "lookup", fail_once)
    result = harness.invoke(str(first), str(second), "--json", *flags)

    assert result.exit_code == 1, result.exception
    records = parse_ndjson(result.stdout)
    assert [record.get("status") for record in records[:2]] == [
        "error",
        "dry_run" if flags else "ok",
    ]
    assert "Summary: 1 succeeded, 1 failed, 0 skipped." in result.stderr


def _assert_records_match_schema(records: list[dict[str, JSONValue]]) -> None:
    variants: dict[str, dict[str, JSONValue]] = {}
    for variant in cast("list[dict[str, JSONValue]]", record_schema()["oneOf"]):
        properties = cast("dict[str, dict[str, JSONValue]]", variant["properties"])
        variants[cast(str, properties["status"]["const"])] = variant
    for record in records:
        variant = variants[cast(str, record["status"])]
        properties = cast("dict[str, dict[str, JSONValue]]", variant["properties"])
        assert set(cast("list[str]", variant["required"])) <= set(record), record
        assert set(record) <= set(properties), record
        assert record["schema_version"] == properties["schema_version"]["const"]
        if "reason" in properties and "enum" in properties["reason"]:
            assert record["reason"] in cast("list[str]", properties["reason"]["enum"])


def _not_processed(source: Path | str, reason: str) -> dict[str, JSONValue]:
    return {
        "schema_version": 2,
        "status": "not_processed",
        "source": str(source),
        "reason": reason,
    }


def _summary(
    *, succeeded: int = 0, failed: int = 0, skipped: int = 0, not_processed: int = 0
) -> dict[str, JSONValue]:
    return {
        "schema_version": 2,
        "status": "summary",
        "succeeded": succeeded,
        "failed": failed,
        "skipped": skipped,
        "not_processed": not_processed,
    }


def test_completed_run_reports_zero_not_processed(
    harness: Harness, make_source: SourceFactory
) -> None:
    result = harness.invoke(str(make_source("a")), "--json")

    assert result.exit_code == 0, result.stderr
    records = parse_ndjson(result.stdout)
    _assert_records_match_schema(records)
    assert records[-1] == _summary(succeeded=1)
    assert "Summary: 1 succeeded, 0 failed, 0 skipped.\n" in result.stderr


def test_setup_failure_reports_the_triggering_and_every_later_source(
    harness: Harness, make_source: SourceFactory
) -> None:
    done = make_source("done")
    harness.invoke(str(done))
    harness.config_path.unlink()
    first, later = make_source("first"), make_source("later")

    result = harness.invoke(str(done), str(first), str(later), "--json")

    assert result.exit_code == 3
    records = parse_ndjson(result.stdout)
    _assert_records_match_schema(records)
    assert [record["status"] for record in records[:2]] == ["skipped", "error"]
    assert records[1]["source"] is None
    assert records[2:] == [
        _not_processed(first, "setup_error"),
        _not_processed(later, "setup_error"),
        _summary(skipped=1, not_processed=2),
    ]
    assert "Summary: 0 succeeded, 0 failed, 1 skipped, 2 not processed.\n" in result.stderr
    assert len(harness.gateway.requests) == 1


def test_interrupt_reports_the_running_and_every_later_source(
    harness: Harness, make_source: SourceFactory
) -> None:
    first, running, later = make_source("first"), make_source("running"), make_source("later")
    harness.gateway.failures[str(running)] = KeyboardInterrupt()

    result = harness.invoke(str(first), str(running), str(later), "--json")

    assert result.exit_code != 0
    records = parse_ndjson(result.stdout)
    _assert_records_match_schema(records)
    assert records[0]["status"] == "ok"
    assert records[1:] == [
        _not_processed(running, "interrupted"),
        _not_processed(later, "interrupted"),
        _summary(succeeded=1, not_processed=2),
    ]
    assert "Summary: 1 succeeded, 0 failed, 0 skipped, 2 not processed.\n" in result.stderr


@pytest.mark.parametrize("flags", [(), ("--dry-run",)], ids=["run", "dry-run"])
def test_interrupt_after_a_record_does_not_repeat_the_same_path(
    harness: Harness,
    make_source: SourceFactory,
    monkeypatch: pytest.MonkeyPatch,
    flags: tuple[str, ...],
) -> None:
    source = make_source("same")
    lookup = DedupeIndex.lookup
    calls = 0

    def interrupt_second(index: DedupeIndex, **arguments: Any) -> DedupeMatch | None:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise KeyboardInterrupt
        return lookup(index, **arguments)

    monkeypatch.setattr(DedupeIndex, "lookup", interrupt_second)
    result = harness.invoke(str(source), str(source), "--json", *flags)

    assert result.exit_code != 0
    records = parse_ndjson(result.stdout)
    _assert_records_match_schema(records)
    assert records[0]["status"] == ("dry_run" if flags else "ok")
    assert records[1:] == [
        _not_processed(source, "interrupted"),
        _summary(succeeded=1, not_processed=1),
    ]


def test_ctrl_c_while_writing_stdout_ends_the_stream_at_once(
    harness: Harness, make_source: SourceFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    first, later = make_source("first"), make_source("later")
    write = ConsoleBundle.write_stdout
    pressed = False

    def cut_off(bundle: ConsoleBundle, payload: str) -> None:
        nonlocal pressed
        write(bundle, payload[:10])
        if not pressed:
            pressed = True
            signal.raise_signal(signal.SIGINT)
        write(bundle, payload[10:])

    monkeypatch.setattr(ConsoleBundle, "write_stdout", cut_off)
    result = harness.invoke(str(first), str(later), "--json")

    assert result.exit_code == 130
    assert len(result.stdout) == 10
    assert "Summary: 1 succeeded, 0 failed, 0 skipped, 1 not processed.\n" in result.stderr
    assert len(harness.gateway.requests) == 1


def _pipe_is_full_and_still(read_end: int, write_end: int) -> bool:
    """Whether the pipe has no room and its content did not change for a moment."""
    import fcntl
    import termios

    def unread() -> int:
        buffer = bytearray(4)
        fcntl.ioctl(read_end, termios.FIONREAD, buffer)
        return int.from_bytes(buffer, sys.byteorder)

    before = unread()
    if select.select([], [write_end], [], 0)[1]:
        return False
    # A writer that just filled the pipe blocks within microseconds.
    time.sleep(0.02)
    return not select.select([], [write_end], [], 0)[1] and unread() == before


@pytest.mark.skipif(os.name != "posix", reason="POSIX pipes and signals")
def test_ctrl_c_while_stdout_is_full_exits_at_once_and_writes_nothing_more(
    tmp_path: Path,
) -> None:
    # A record longer than PIPE_BUF, so the blocked write can be cut inside a line.
    folder = tmp_path / ("d" * 200) / ("d" * 200)
    folder.mkdir(parents=True)
    source = str(make_pdf(folder))
    environment = {**os.environ, "MOXTRAL_HOME": str(tmp_path / "home")}
    environment.pop("MISTRAL_API_KEY", None)
    read_end, write_end = os.pipe()
    process = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "from moxtral.cli.main import cli; cli()",
            "ocr",
            "--json",
            "--dry-run",
            *[source] * 1000,
        ],
        stdout=write_end,
        stderr=subprocess.PIPE,
        env=environment,
    )
    try:
        deadline = time.monotonic() + 10
        while not _pipe_is_full_and_still(read_end, write_end):
            assert process.poll() is None, "the run ended before the pipe was full"
            assert time.monotonic() < deadline, "the pipe never filled"
        process.send_signal(signal.SIGINT)
        try:
            returncode: int | None = process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            returncode = None
    finally:
        process.kill()
        process.wait()
        os.close(write_end)
        with os.fdopen(read_end, "rb") as reader:
            output = reader.read()
        assert process.stderr is not None
        with process.stderr:
            errors = process.stderr.read().decode()

    assert returncode == 130, f"exit code {returncode}, stderr: {errors}"
    *lines, rest = output.split(b"\n")
    records = [json.loads(line) for line in lines]
    assert records
    assert {record["status"] for record in records} == {"dry_run"}
    # Every source is the same file, so the next line equals the first one.
    assert (lines[0] + b"\n").startswith(rest)


def test_quiet_interrupt_still_emits_the_records_but_no_summary_line(
    harness: Harness, make_source: SourceFactory
) -> None:
    running = make_source("running")
    harness.gateway.failures[str(running)] = KeyboardInterrupt()

    result = harness.invoke(str(running), "--json", "--quiet")

    assert result.exit_code != 0
    assert parse_ndjson(result.stdout) == [
        _not_processed(running, "interrupted"),
        _summary(not_processed=1),
    ]
    assert "Summary:" not in result.stderr


def test_interrupt_redacts_a_known_key_in_a_not_processed_source(
    harness: Harness, make_source: SourceFactory
) -> None:
    running = make_source("running")
    url = "https://example.test/file.bin?token=config-secret"
    harness.gateway.failures[str(running)] = KeyboardInterrupt()

    result = harness.invoke(str(running), url, "--json")

    assert "config-secret" not in result.stdout + result.stderr
    assert parse_ndjson(result.stdout)[1]["source"] == (
        "https://example.test/file.bin?token=[REDACTED]"
    )


def _replace_with_directory(path: Path) -> None:
    """Make a saved file unreadable on every platform while it still exists."""
    path.unlink()
    path.mkdir()


@pytest.mark.parametrize("flags", [(), ("--dry-run",)], ids=["run", "dry-run"])
def test_unreadable_newest_file_falls_back_to_an_older_result_for_output_dir(
    harness: Harness,
    make_source: SourceFactory,
    saved_dir: Path,
    tmp_path: Path,
    flags: tuple[str, ...],
) -> None:
    source = make_source("sample")
    harness.invoke(str(source))
    (older,) = saved_dir.glob("*.md")
    harness.invoke(str(source), "--force")
    (newest,) = set(saved_dir.glob("*.md")) - {older}
    _replace_with_directory(newest)
    output_dir = tmp_path / "custom-output"

    result = harness.invoke(str(source), "--output-dir", str(output_dir), "--json", *flags)

    assert result.exit_code == 0, result.stderr
    assert len(harness.gateway.requests) == 2
    records = parse_ndjson(result.stdout)
    _assert_records_match_schema(records)
    assert records[-1] == _summary(skipped=1)
    found = cast("dict[str, JSONValue]", records[0]["duplicate" if flags else "existing"])
    assert found["markdown"] == str(older.resolve())
    if not flags:
        (copy,) = output_dir.glob("*.md")
        assert copy.read_bytes() == older.read_bytes()


@pytest.mark.parametrize("flags", [(), ("--dry-run",)], ids=["run", "dry-run"])
def test_output_dir_without_a_readable_result_fails_the_source(
    harness: Harness,
    make_source: SourceFactory,
    saved_dir: Path,
    tmp_path: Path,
    flags: tuple[str, ...],
) -> None:
    source, later = make_source("sample"), make_source("later")
    harness.invoke(str(source))
    (saved,) = saved_dir.glob("*.md")
    _replace_with_directory(saved)
    output_dir = tmp_path / "custom-output"

    result = harness.invoke(
        str(source), str(later), "--output-dir", str(output_dir), "--json", *flags
    )

    assert result.exit_code == 1, result.stderr
    records = parse_ndjson(result.stdout)
    _assert_records_match_schema(records)
    assert [record["status"] for record in records] == [
        "error",
        "dry_run" if flags else "ok",
        "summary",
    ]
    error = cast("dict[str, JSONValue]", records[0]["error"])
    assert error["code"] == "persistence_error"
    assert "--force" in cast(str, error["message"])
    assert records[-1] == _summary(succeeded=1, failed=1)
    assert len(harness.gateway.requests) == (1 if flags else 2)
    assert [request.source.path for request in harness.gateway.requests[1:]] == (
        [] if flags else [later]
    )


@pytest.mark.skipif(
    os.name != "posix" or os.geteuid() == 0, reason="POSIX permissions, which root ignores"
)
@pytest.mark.parametrize("flags", [(), ("--dry-run",)], ids=["run", "dry-run"])
def test_output_dir_with_a_saved_folder_without_search_permission_fails_the_source(
    harness: Harness,
    make_source: SourceFactory,
    saved_dir: Path,
    tmp_path: Path,
    flags: tuple[str, ...],
) -> None:
    source = make_source("sample")
    harness.invoke(str(source))
    saved_dir.chmod(0o600)
    try:
        result = harness.invoke(
            str(source), "--output-dir", str(tmp_path / "custom-output"), "--json", *flags
        )
    finally:
        saved_dir.chmod(0o700)

    assert result.exit_code == 1, result.stderr
    records = parse_ndjson(result.stdout)
    _assert_records_match_schema(records)
    error = cast("dict[str, JSONValue]", records[0]["error"])
    assert error["code"] == "persistence_error"
    assert "--force" in cast(str, error["message"])
    assert records[1:] == [_summary(failed=1)]
    assert len(harness.gateway.requests) == 1


@pytest.mark.skipif(
    os.name != "posix" or os.geteuid() == 0, reason="POSIX permissions, which root ignores"
)
def test_an_entry_that_never_had_a_required_file_is_not_blamed_on_permissions(
    harness: Harness, make_source: SourceFactory, saved_dir: Path, tmp_path: Path
) -> None:
    source = make_source("sample")
    harness.invoke(str(source), "--format", "md")
    saved_dir.chmod(0o600)
    output_dir = tmp_path / "custom-output"
    try:
        result = harness.invoke(
            str(source), "--format", "both", "--output-dir", str(output_dir), "--json"
        )
    finally:
        saved_dir.chmod(0o700)

    assert result.exit_code == 0, result.stderr
    records = parse_ndjson(result.stdout)
    assert [record["status"] for record in records] == ["ok", "summary"]
    assert len(harness.gateway.requests) == 2
    assert {path.suffix for path in output_dir.iterdir()} == {".md", ".json"}


def _file_instead_of_folder(path: Path) -> None:
    path.write_text("not a folder", encoding="utf-8")


def _dangling_folder_link(path: Path) -> None:
    path.symlink_to(path.parent / "missing-target")


@pytest.mark.parametrize(
    "make_data_dir",
    [
        _file_instead_of_folder,
        pytest.param(
            _dangling_folder_link,
            marks=pytest.mark.skipif(os.name != "posix", reason="POSIX symlinks"),
        ),
    ],
)
def test_unusable_data_folder_is_a_setup_error_before_the_paid_request(
    harness: Harness,
    make_source: SourceFactory,
    tmp_path: Path,
    make_data_dir: Callable[[Path], None],
) -> None:
    make_data_dir(harness.output_root)
    source = make_source("sample")

    result = harness.invoke(str(source), "--output-dir", str(tmp_path / "out"), "--json")

    assert result.exit_code == 3, result.stderr
    assert harness.gateway.requests == []
    records = parse_ndjson(result.stdout)
    error = cast("dict[str, JSONValue]", records[0]["error"])
    assert error["code"] == "config_error"
    assert str(harness.output_root) in cast(str, error["message"])
    assert records[1:] == [_not_processed(source, "setup_error"), _summary(not_processed=1)]


def test_missing_data_folder_is_created(
    harness: Harness, make_source: SourceFactory, tmp_path: Path
) -> None:
    result = harness.invoke(str(make_source("sample")), "--output-dir", str(tmp_path / "out"))

    assert result.exit_code == 0, result.stderr
    assert (harness.output_root / "index.ndjson").is_file()


def _ctrl_c_then(function: Callable[..., Any]) -> Callable[..., Any]:
    """Wrap `function` so that a real SIGINT arrives right before it runs, once."""
    pressed = False

    def wrapper(*arguments: Any, **keywords: Any) -> Any:
        nonlocal pressed
        if not pressed:
            pressed = True
            signal.raise_signal(signal.SIGINT)
        return function(*arguments, **keywords)

    return wrapper


def _assert_summary_matches_records(
    records: list[dict[str, JSONValue]], sources: list[Path]
) -> None:
    counts = {"succeeded": 0, "failed": 0, "skipped": 0, "not_processed": 0}
    seen: list[JSONValue] = []
    for record in records[:-1]:
        status = record["status"]
        if status == "error" and record["source"] is None:
            continue
        seen.append(record["source"])
        if status in ("ok", "dry_run"):
            counts["skipped" if "duplicate" in record else "succeeded"] += 1
        elif status == "error":
            counts["failed"] += 1
        else:
            counts[cast(str, status)] += 1
    assert seen == [str(source) for source in sources]
    assert records[-1] == _summary(**counts)


@pytest.mark.parametrize(
    "target",
    [(ResultStore, "save"), (DedupeIndex, "record")],
    ids=["save", "index"],
)
@_batch_modes
def test_ctrl_c_after_the_paid_call_still_saves_and_indexes_the_result(
    speaker_flags: tuple[str, ...],
    harness: Harness,
    make_source: SourceFactory,
    monkeypatch: pytest.MonkeyPatch,
    target: tuple[type, str],
) -> None:
    paid, later = make_source("paid"), make_source("later")
    owner, name = target
    with monkeypatch.context() as patch:
        patch.setattr(owner, name, _ctrl_c_then(getattr(owner, name)))
        result = harness.invoke(*speaker_flags, str(paid), str(later), "--json")

    assert result.exit_code == 130
    records = parse_ndjson(result.stdout)
    _assert_records_match_schema(records)
    assert records[0]["status"] == "ok"
    assert records[1:] == [
        _not_processed(later, "interrupted"),
        _summary(succeeded=1, not_processed=1),
    ]
    assert [request.source.path for request in harness.gateway.requests] == [paid]
    rerun = harness.invoke(*speaker_flags, str(paid))
    assert "Skipping duplicate:" in rerun.stderr
    assert len(harness.gateway.requests) == 1


@_batch_modes
def test_ctrl_c_during_the_paid_call_stops_the_run_at_once(
    speaker_flags: tuple[str, ...],
    harness: Harness,
    make_source: SourceFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    running, later = make_source("running"), make_source("later")
    respond = harness.gateway._respond
    monkeypatch.setattr(harness.gateway, "_respond", _ctrl_c_then(respond))

    result = harness.invoke(*speaker_flags, str(running), str(later), "--json")

    assert result.exit_code == 130
    assert harness.gateway.requests == []
    assert parse_ndjson(result.stdout) == [
        _not_processed(running, "interrupted"),
        _not_processed(later, "interrupted"),
        _summary(not_processed=2),
    ]


@pytest.mark.parametrize(
    ("builder", "flags", "prepare"),
    [
        ("build_error_record", (), "fail"),
        ("build_ok_record", (), "none"),
        ("build_skipped_record", (), "save"),
        ("build_dry_run_record", ("--dry-run",), "none"),
        ("build_dry_run_record", ("--dry-run",), "save"),
    ],
    ids=["error", "ok", "skipped", "dry-run", "dry-run-skip"],
)
def test_ctrl_c_before_a_record_keeps_the_summary_and_the_records_in_step(
    harness: Harness,
    make_source: SourceFactory,
    monkeypatch: pytest.MonkeyPatch,
    builder: str,
    flags: tuple[str, ...],
    prepare: str,
) -> None:
    first, later = make_source("first"), make_source("later")
    if prepare == "save":
        harness.invoke(str(first))
    if prepare == "fail":
        harness.gateway.failures[str(first)] = FakeSdkError(500, "nothing")
    monkeypatch.setattr(runner, builder, _ctrl_c_then(getattr(runner, builder)))

    result = harness.invoke(str(first), str(later), "--json", *flags)

    assert result.exit_code == 130
    records = parse_ndjson(result.stdout)
    _assert_records_match_schema(records)
    _assert_summary_matches_records(records, [first, later])


@pytest.mark.parametrize("builder", ["build_not_processed_record", "build_summary_record"])
def test_ctrl_c_during_the_final_records_still_writes_them(
    harness: Harness,
    make_source: SourceFactory,
    monkeypatch: pytest.MonkeyPatch,
    builder: str,
) -> None:
    first, running, later = make_source("first"), make_source("running"), make_source("later")
    harness.gateway.failures[str(running)] = KeyboardInterrupt()
    monkeypatch.setattr(runner, builder, _ctrl_c_then(getattr(runner, builder)))

    result = harness.invoke(str(first), str(running), str(later), "--json")

    assert result.exit_code == 130
    records = parse_ndjson(result.stdout)
    assert records[1:] == [
        _not_processed(running, "interrupted"),
        _not_processed(later, "interrupted"),
        _summary(succeeded=1, not_processed=2),
    ]
    assert "Summary: 1 succeeded, 0 failed, 0 skipped, 2 not processed.\n" in result.stderr


def test_ctrl_c_during_the_summary_of_a_complete_run_still_writes_it(
    harness: Harness, make_source: SourceFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = make_source("sample")
    builder = runner.build_summary_record
    monkeypatch.setattr(runner, "build_summary_record", _ctrl_c_then(builder))

    result = harness.invoke(str(source), "--json")

    assert result.exit_code == 130
    assert parse_ndjson(result.stdout)[-1] == _summary(succeeded=1)
