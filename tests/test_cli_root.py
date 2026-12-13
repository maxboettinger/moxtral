from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest
from click.testing import CliRunner

import moxtral.cli.ocr as ocr_cli
import moxtral.cli.transcribe as transcribe_cli
from moxtral import __version__
from moxtral.cli.main import cli
from moxtral.mistral_client import MistralGateway

# Runs each command line from argv in this interpreter, then reports the loaded modules.
_LOADED_MODULES_SCRIPT = """
import json, sys
from click.testing import CliRunner
from moxtral.cli.main import cli

for arguments in json.loads(sys.argv[1]):
    result = CliRunner().invoke(cli, arguments)
    assert result.exit_code == 0, (arguments, result.output)
print(json.dumps(sorted({name.partition(".")[0] for name in sys.modules})))
"""


def test_root_help_lists_available_commands() -> None:
    result = CliRunner().invoke(cli, ["--help"])

    assert result.exit_code == 0
    assert "config" in result.output
    assert "ocr" in result.output
    assert "transcribe" in result.output


def test_root_version_reports_package_version() -> None:
    result = CliRunner().invoke(cli, ["--version"])

    assert result.exit_code == 0
    assert __version__ in result.output


def test_h_is_a_help_alias_for_root_and_subcommands() -> None:
    root = CliRunner().invoke(cli, ["-h"])
    subcommand = CliRunner().invoke(cli, ["ocr", "-h"])

    assert root.exit_code == 0
    assert "Usage:" in root.output
    assert "ocr" in root.output
    assert subcommand.exit_code == 0
    assert "--table-format" in subcommand.output


def test_commands_without_api_calls_do_not_load_the_sdk(tmp_path: Path) -> None:
    document = tmp_path / "a.pdf"
    document.write_bytes(b"%PDF-1.7")
    audio = tmp_path / "a.mp3"
    audio.write_bytes(b"ID3")
    commands = [
        ["--help"],
        ["agent", "--schema"],
        ["config", "show"],
        ["ocr", "--dry-run", str(document)],
        ["transcribe", "--dry-run", str(audio)],
    ]

    completed = subprocess.run(
        [sys.executable, "-c", _LOADED_MODULES_SCRIPT, json.dumps(commands)],
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    loaded = set(json.loads(completed.stdout))
    assert "moxtral" in loaded
    assert loaded.isdisjoint({"mistralai", "pydantic", "httpx"})


@pytest.mark.parametrize("module", [ocr_cli, transcribe_cli], ids=["ocr", "transcribe"])
def test_create_gateway_builds_the_sdk_gateway(module: ModuleType) -> None:
    assert isinstance(module.create_gateway("test-key"), MistralGateway)


def test_tests_never_see_the_real_home(tmp_path: Path) -> None:
    assert Path("~/.moxtral").expanduser() == tmp_path / ".moxtral"
