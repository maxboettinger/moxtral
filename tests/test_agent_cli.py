from __future__ import annotations

import json
import re
from typing import cast

import click
from click.testing import CliRunner

from moxtral.cli.main import cli
from moxtral.cli.ocr import ocr
from moxtral.cli.transcribe import transcribe
from moxtral.models import JSONValue


def test_agent_prints_usage_guide() -> None:
    result = CliRunner().invoke(cli, ["agent"])

    assert result.exit_code == 0
    for expected in (
        "--json",
        "schema_version",
        "Exit codes",
        "--dry-run",
        "MISTRAL_API_KEY",
    ):
        assert expected in result.stdout


def test_agent_replaces_unencodable_characters_on_ascii_stdout() -> None:
    result = CliRunner(charset="ascii").invoke(cli, ["agent"])

    assert result.exit_code == 0, result.exception
    assert result.stdout_bytes.startswith(b"# moxtral CLI ? agent usage guide")


def test_agent_schema_prints_record_json_schema() -> None:
    result = CliRunner().invoke(cli, ["agent", "--schema"])

    assert result.exit_code == 0
    schema = cast("dict[str, JSONValue]", json.loads(result.stdout))
    assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    assert isinstance(schema["oneOf"], list)


def test_root_help_mentions_agent_docs() -> None:
    result = CliRunner().invoke(cli, ["--help"])

    assert result.exit_code == 0
    assert "moxtral agent" in result.stdout


def test_agent_guide_documents_all_root_ocr_and_transcribe_long_options() -> None:
    result = CliRunner().invoke(cli, ["agent"])

    assert result.exit_code == 0
    documented = set(re.findall(r"(?<![A-Za-z0-9-])--[A-Za-z0-9-]+", result.stdout))
    expected: set[str] = set()
    for command in (cli, ocr, transcribe):
        for param in command.params:
            if isinstance(param, click.Option):
                for option in (*param.opts, *param.secondary_opts):
                    if option.startswith("--"):
                        expected.add(option)

    missing = sorted(expected - documented)
    assert not missing, f"Options missing from agent guide: {missing}"
