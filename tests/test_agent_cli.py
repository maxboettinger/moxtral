from __future__ import annotations

import json
import re
from typing import cast

import click
from click.testing import CliRunner

from moxtral.cli.main import cli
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


def _long_options(command: click.Command) -> set[str]:
    options = {
        option
        for param in command.params
        if isinstance(param, click.Option)
        for option in (*param.opts, *param.secondary_opts)
        if option.startswith("--")
    }
    if isinstance(command, click.Group):
        for subcommand in command.commands.values():
            options |= _long_options(subcommand)
    return options


def test_agent_guide_documents_every_long_option_of_every_command() -> None:
    result = CliRunner().invoke(cli, ["agent"])

    assert result.exit_code == 0
    documented = set(re.findall(r"(?<![A-Za-z0-9-])--[A-Za-z0-9-]+", result.stdout))

    missing = sorted(_long_options(cli) - documented - {"--help"})
    assert not missing, f"Options missing from agent guide: {missing}"


def test_speaker_guide_explains_privacy_before_use() -> None:
    guide = CliRunner().invoke(cli, ["agent"]).stdout
    assert "--speaker NAME=FILE" in guide
    assert "speaker_references_sha256" in guide
    for term in ("Public Preview", "zero data retention", "30 rolling days", "shell history"):
        assert guide.index(term) < guide.index("--speaker Alice=")
