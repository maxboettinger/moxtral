from __future__ import annotations

import errno
import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest
from click.testing import CliRunner, _NamedTextIOWrapper

import moxtral.cli.ocr as ocr_cli
import moxtral.cli.transcribe as transcribe_cli
from moxtral import __version__
from moxtral.cli.main import cli
from moxtral.mistral_client import MistralGateway

# Runs each command line from argv in this interpreter, then reports the loaded modules.
_LOADED_MODULES_SCRIPT = """
import json, sys
from click.testing import CliRunner, _NamedTextIOWrapper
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

    result = CliRunner().invoke(cli, ["config", "path"])

    assert result.exit_code == 0
    assert result.stdout == f"{tmp_path / '.moxtral' / 'config.toml'}\n"


@pytest.mark.parametrize("arguments", [["agent", "--schema"], ["config", "path"]])
@pytest.mark.parametrize("error_number", [errno.ENOSPC, errno.EPIPE])
def test_stdout_write_failure_is_handled_once(
    monkeypatch: pytest.MonkeyPatch, arguments: list[str], error_number: int
) -> None:
    write = _NamedTextIOWrapper.write

    def fail_stdout(stream: _NamedTextIOWrapper, text: str) -> int:
        if stream.name == "<stdout>":
            raise OSError(error_number, "fake output failure")
        return write(stream, text)

    monkeypatch.setattr(_NamedTextIOWrapper, "write", fail_stdout)
    result = CliRunner().invoke(cli, arguments)

    assert isinstance(result.exception, SystemExit)
    assert result.exit_code == 1
    assert result.stderr == (
        "Error: Could not write to stdout.\n" if error_number == errno.ENOSPC else ""
    )


def test_stderr_write_failure_is_quiet_when_stderr_is_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_write(stream: _NamedTextIOWrapper, text: str) -> int:
        raise OSError(errno.ENOSPC, "fake full disk")

    monkeypatch.setattr(_NamedTextIOWrapper, "write", fail_write)
    result = CliRunner().invoke(cli, ["config", "path"])

    assert isinstance(result.exception, SystemExit)
    assert result.exit_code == 1
    assert result.stderr == ""


def test_debug_reports_a_redacted_output_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    secret = "sk-debug-output-key"
    write = _NamedTextIOWrapper.write

    def fail_stdout(stream: _NamedTextIOWrapper, text: str) -> int:
        if stream.name == "<stdout>":
            raise OSError(errno.ENOSPC, f"fake full disk {secret}")
        return write(stream, text)

    monkeypatch.setattr(_NamedTextIOWrapper, "write", fail_stdout)
    result = CliRunner().invoke(cli, ["--debug", "agent"], env={"MISTRAL_API_KEY": secret})

    assert isinstance(result.exception, SystemExit)
    assert result.exit_code == 1
    assert "Traceback (most recent call last)" in result.stderr
    assert "fake full disk [REDACTED]" in result.stderr
    assert secret not in result.stderr


def test_non_output_enospc_is_not_intercepted(monkeypatch: pytest.MonkeyPatch) -> None:
    error = OSError(errno.ENOSPC, "agent guide read failed")

    def fail_read(*args: object) -> None:
        raise error

    monkeypatch.setattr("moxtral.cli.agent.resources.files", fail_read)
    result = CliRunner().invoke(cli, ["agent"])

    assert result.exception is error


def test_failure_flushing_stdout_before_interpreter_exit() -> None:
    script = """
import errno
import sys
from moxtral.cli.main import cli

class BufferedOutput:
    def __init__(self):
        self.wrote = self.flushed = False

    def write(self, text):
        self.wrote = True
        return len(text)

    def flush(self):
        if self.flushed:
            raise OSError(errno.ENOSPC, "fake shutdown flush failure")
        self.flushed = self.wrote

sys.stdout = BufferedOutput()
cli(["agent", "--schema"])
"""
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=False
    )

    assert result.returncode == 1, result.stderr
    assert result.stderr == "Error: Could not write to stdout.\n"
