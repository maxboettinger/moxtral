from __future__ import annotations

import errno
import json
import os
import stat
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest
from click.testing import CliRunner, Result, _NamedTextIOWrapper
from conftest import Harness, make_audio, make_pdf

import moxtral.cli.ocr as ocr_cli
import moxtral.cli.transcribe as transcribe_cli
from moxtral import __version__
from moxtral.cli.main import cli
from moxtral.config import ConfigStore
from moxtral.mistral_client import MistralGateway
from moxtral.storage import ResultStore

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
        ["agent", "--schema", "--config", "custom.toml", "--debug"],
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
    assert loaded.isdisjoint({"mistralai", "pydantic", "httpx", "httpx2"})


@pytest.mark.parametrize("module", [ocr_cli, transcribe_cli], ids=["ocr", "transcribe"])
def test_create_gateway_builds_the_sdk_gateway(module: ModuleType) -> None:
    assert isinstance(module.create_gateway("test-key"), MistralGateway)


def test_tests_never_see_the_real_home(tmp_path: Path) -> None:
    assert Path("~/.moxtral").expanduser() == tmp_path / ".moxtral"

    result = CliRunner().invoke(cli, ["config", "path"])

    assert result.exit_code == 0
    assert result.stdout == f"{tmp_path / '.moxtral' / 'config.toml'}\n"


@pytest.mark.parametrize("operation", ["ocr"])
def test_batch_keyboard_interrupt_exits_130(harness: Harness, tmp_path: Path) -> None:
    source = make_pdf(tmp_path, "sample.pdf")
    harness.gateway.failures[str(source)] = KeyboardInterrupt()

    result = harness.invoke(str(source))

    assert result.exit_code == 130
    assert result.stdout == ""
    assert result.stderr.splitlines()[-1] == "Aborted!"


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


@pytest.mark.parametrize("key_source", ["environment", "config"])
@pytest.mark.parametrize(
    "arguments",
    [
        ["ocr", "--output-dir", "{path}", "a.pdf"],
        ["transcribe", "--output-dir", "{path}", "a.mp3"],
        ["ocr", "--format", "{key}", "a.pdf"],
        ["ocr", "--{key}", "a.pdf"],
        ["{key}"],
    ],
)
def test_usage_errors_never_print_a_known_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, key_source: str, arguments: list[str]
) -> None:
    key = "known-secret"
    if key_source == "environment":
        monkeypatch.setenv("MISTRAL_API_KEY", key)
    else:
        ConfigStore(tmp_path / ".moxtral" / "config.toml").set("api-key", key)
    path = tmp_path / key
    path.touch()

    result = CliRunner().invoke(cli, [value.format(path=path, key=key) for value in arguments])

    assert result.exit_code == 2
    assert result.stderr.startswith("Usage: ")
    assert "[REDACTED]" in result.stderr
    assert key not in result.stderr


def test_a_directory_as_config_never_prints_a_known_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MISTRAL_API_KEY", "known-secret")
    directory = tmp_path / "known-secret"
    directory.mkdir()

    result = CliRunner().invoke(cli, ["--config", str(directory), "config", "show"])

    assert result.exit_code == 3
    assert "[REDACTED]" in result.stderr
    assert "known-secret" not in result.stderr


def test_non_output_enospc_is_not_intercepted(monkeypatch: pytest.MonkeyPatch) -> None:
    error = OSError(errno.ENOSPC, "agent guide read failed")

    def fail_read(*args: object) -> None:
        raise error

    monkeypatch.setattr("moxtral.cli.agent.resources.files", fail_read)
    result = CliRunner().invoke(cli, ["agent"])

    assert result.exception is error


@pytest.mark.parametrize("failing", [("stdout",), ("stderr",), ("stdout", "stderr")])
def test_unwritable_descriptor_keeps_the_exit_code_at_interpreter_exit(
    tmp_path: Path, failing: tuple[str, ...]
) -> None:
    # Every write to a read-only descriptor fails, also the flush at interpreter exit.
    # /dev/full would do the same, but only Linux has it.
    read_only = tmp_path / "read-only"
    read_only.touch()
    script = "from moxtral.cli.main import cli; cli()"
    # Short output, because Python drops a long one after the first failed write.
    arguments = ["config", "path"] if "stdout" in failing else ["ocr", "--json", "missing.pdf"]
    with read_only.open() as unwritable:
        result = subprocess.run(
            [sys.executable, "-c", script, *arguments],
            stdout=unwritable if "stdout" in failing else subprocess.PIPE,
            stderr=unwritable if "stderr" in failing else subprocess.PIPE,
            text=True,
            check=False,
        )

    assert result.returncode == 1, result.stderr
    if failing == ("stdout",):
        assert result.stderr == "Error: Could not write to stdout.\n"
    if failing == ("stderr",):
        assert result.stdout == ""


@pytest.mark.parametrize(
    "command",
    [
        "ocr",
        "transcribe",
        "agent",
        "config",
        "config show",
        "config path",
        "config set",
        "config unset",
    ],
)
def test_global_options_in_command_help(command: str) -> None:
    result = CliRunner().invoke(cli, [*command.split(), "--help"])

    assert result.exit_code == 0
    assert "--config FILE" in result.stdout
    assert "--debug " in result.stdout
    assert "Place --debug and --config before the command." not in result.stdout


@pytest.mark.parametrize("operation", ["ocr", "transcribe"])
def test_batch_uses_late_config_and_debug(harness: Harness, tmp_path: Path) -> None:
    path = tmp_path / "late.toml"
    ConfigStore(path).set("api-key", "late-key")
    source = make_pdf(tmp_path) if harness.operation == "ocr" else make_audio(tmp_path)
    harness.gateway.failures[str(source)] = ValueError("late-key")

    result = harness.invoke("--debug", str(source), "--config", str(path))

    assert result.exit_code == 1
    assert harness.api_keys == ["late-key"]
    assert "Traceback" in result.stderr
    assert "late-key" not in result.output


@pytest.mark.parametrize("invalid", [["--format", "late-key"], ["--late-key"]])
@pytest.mark.parametrize("config_first", [True, False])
def test_usage_errors_redact_late_config(
    tmp_path: Path, invalid: list[str], config_first: bool
) -> None:
    path = tmp_path / "late.toml"
    ConfigStore(path).set("api-key", "late-key")
    config = ["--config", str(path)]
    options = config + invalid if config_first else invalid + config

    result = CliRunner().invoke(cli, ["--config", "early.toml", "ocr", *options, "a.pdf"])

    assert result.exit_code == 2
    assert "late-key" not in result.output
    assert "[REDACTED]" in result.stderr


def _invoke_with_home(
    harness: Harness, home: str, *arguments: str, env: dict[str, str] | None = None
) -> Result:
    return harness.runner.invoke(
        cli, list(arguments), env={"MISTRAL_API_KEY": "", "MOXTRAL_HOME": home, **(env or {})}
    )


@pytest.mark.parametrize("operation", ["ocr"])
def test_moxtral_home_holds_config_results_and_index(
    harness: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "data"
    ConfigStore(home / "config.toml").set("api-key", "home-secret")
    monkeypatch.setattr(ocr_cli, "create_result_store", ResultStore)
    source = make_pdf(tmp_path)

    result = _invoke_with_home(harness, str(home), "ocr", str(source))

    assert result.exit_code == 0, result.stderr
    assert harness.api_keys == ["home-secret"]
    assert len(list((home / "ocr").glob("*.md"))) == 1
    assert (home / "index.ndjson").read_text(encoding="utf-8").count("\n") == 1
    assert not (tmp_path / ".moxtral").exists()


@pytest.mark.parametrize("operation", ["ocr"])
def test_config_option_with_moxtral_home_moves_only_the_config(
    harness: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "data"
    monkeypatch.setattr(ocr_cli, "create_result_store", ResultStore)
    source = make_pdf(tmp_path)

    result = _invoke_with_home(
        harness, str(home), "ocr", "--config", str(harness.config_path), str(source)
    )

    assert result.exit_code == 0, result.stderr
    assert harness.api_keys == ["config-secret"]
    assert len(list((home / "ocr").glob("*.md"))) == 1
    assert (home / "index.ndjson").is_file()
    assert not (home / "config.toml").exists()


@pytest.mark.parametrize("operation", ["ocr"])
def test_relative_moxtral_home_resolves_from_the_current_directory(
    harness: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ocr_cli, "create_result_store", ResultStore)
    monkeypatch.chdir(tmp_path)
    source = make_pdf(tmp_path)

    result = _invoke_with_home(
        harness, "rel", "ocr", str(source), env={"MISTRAL_API_KEY": "env-key"}
    )

    assert result.exit_code == 0, result.stderr
    assert len(list((tmp_path / "rel" / "ocr").glob("*.md"))) == 1
    assert (tmp_path / "rel" / "index.ndjson").is_file()


@pytest.mark.skipif(os.name != "posix", reason="POSIX directory modes")
@pytest.mark.parametrize("operation", ["ocr"])
@pytest.mark.parametrize("output_inside", [False, True], ids=["default", "output-dir-inside"])
def test_new_moxtral_home_is_created_private(
    harness: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, output_inside: bool
) -> None:
    home = tmp_path / "new" / "data"
    monkeypatch.setattr(ocr_cli, "create_result_store", ResultStore)
    source = make_pdf(tmp_path)
    output = ["--output-dir", str(home / "custom")] if output_inside else []

    result = _invoke_with_home(
        harness, str(home), "ocr", *output, str(source), env={"MISTRAL_API_KEY": "env-key"}
    )

    assert result.exit_code == 0, result.stderr
    for directory in (home.parent, home):
        assert stat.S_IMODE(directory.stat().st_mode) == 0o700
    if not output_inside:
        assert stat.S_IMODE((home / "ocr").stat().st_mode) == 0o700


@pytest.mark.skipif(os.name != "posix", reason="POSIX directory modes")
@pytest.mark.parametrize("operation", ["ocr"])
def test_existing_moxtral_home_keeps_its_mode(
    harness: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "shared"
    home.mkdir()
    home.chmod(0o755)
    monkeypatch.setattr(ocr_cli, "create_result_store", ResultStore)
    source = make_pdf(tmp_path)

    result = _invoke_with_home(
        harness, str(home), "ocr", str(source), env={"MISTRAL_API_KEY": "env-key"}
    )

    assert result.exit_code == 0, result.stderr
    assert stat.S_IMODE(home.stat().st_mode) == 0o755
    assert stat.S_IMODE((home / "ocr").stat().st_mode) == 0o700


def test_usage_error_redacts_the_key_of_a_config_that_is_not_toml(tmp_path: Path) -> None:
    config_path = tmp_path / "config.toml"
    config_path.write_text('api_key = "sk-broken-secret"\nthis is not toml\n', encoding="utf-8")
    source = make_pdf(tmp_path)

    result = CliRunner().invoke(
        cli, ["--config", str(config_path), "ocr", "--timeout", "sk-broken-secret", str(source)]
    )

    assert result.exit_code == 2
    assert "sk-broken-secret" not in result.output


@pytest.mark.parametrize("operation", ["ocr"])
def test_not_processed_records_redact_the_key_of_a_config_that_is_not_toml(
    harness: Harness,
) -> None:
    harness.config_path.write_text(
        'api_key = "sk-broken-secret"\nthis is not toml\n', encoding="utf-8"
    )
    first = "https://example.test/a.pdf?token=sk-broken-secret"
    later = "https://example.test/b.pdf?token=sk-broken-secret"

    result = harness.invoke(first, later, "--json")

    assert result.exit_code == 3
    assert "sk-broken-secret" not in result.stdout + result.stderr


@pytest.mark.parametrize(
    "arguments",
    [
        ["--config", "{first}", "ocr", "--config", "{last}"],
        ["ocr", "--config", "{first}", "--config", "{last}"],
    ],
    ids=["before-and-after", "twice-after"],
)
def test_the_key_of_an_earlier_config_stays_redacted(tmp_path: Path, arguments: list[str]) -> None:
    first, last = tmp_path / "first.toml", tmp_path / "last.toml"
    ConfigStore(first).set("api-key", "sk-first-secret")
    ConfigStore(last).set("api-key", "sk-last-secret")
    paths = {"first": str(first), "last": str(last)}
    command = [argument.format(**paths) for argument in arguments]

    result = CliRunner().invoke(
        cli,
        [*command, "--timeout", "sk-first-secret", "--dry-run", "a.pdf"],
        env={"MISTRAL_API_KEY": ""},
    )

    assert result.exit_code == 2
    assert "sk-first-secret" not in result.output


@pytest.mark.skipif(os.name != "posix", reason="POSIX file modes")
def test_an_unreadable_config_is_a_setup_error_and_a_dry_run_ignores_it(
    tmp_path: Path,
) -> None:
    if os.geteuid() == 0:
        pytest.skip("root can read an unreadable file")
    config_path = tmp_path / "config.toml"
    ConfigStore(config_path).set("api-key", "sk-unreadable")
    config_path.chmod(0)
    source = make_pdf(tmp_path)
    runner = CliRunner()

    run = runner.invoke(cli, ["ocr", "--config", str(config_path), "--json", str(source)])
    dry_run = runner.invoke(cli, ["ocr", "--config", str(config_path), "--dry-run", str(source)])
    show = runner.invoke(cli, ["config", "show", "--config", str(config_path)])

    assert run.exit_code == 3, run.output
    assert json.loads(run.stdout.splitlines()[0])["error"]["code"] == "config_error"
    assert dry_run.exit_code == 0, dry_run.output
    assert show.exit_code == 3, show.output


@pytest.mark.parametrize(
    "arguments",
    [
        ["config", "show"],
        ["config", "set", "api-key", "--stdin"],
        ["config", "unset", "api-key"],
    ],
)
def test_a_directory_as_config_is_a_setup_error(tmp_path: Path, arguments: list[str]) -> None:
    result = CliRunner().invoke(
        cli, [*arguments, "--config", str(tmp_path)], input="sk-fake-from-stdin\n"
    )

    assert result.exit_code == 3, result.output
    assert "configuration" in result.stderr
    assert "Traceback" not in result.stderr
    assert not isinstance(result.exception, OSError)


def test_a_directory_as_config_fails_ocr_and_a_dry_run_ignores_it(tmp_path: Path) -> None:
    source = make_pdf(tmp_path)
    directory = tmp_path / "config-directory"
    directory.mkdir()
    environment = {"MISTRAL_API_KEY": ""}
    runner = CliRunner(env=environment)

    run = runner.invoke(cli, ["ocr", "--config", str(directory), "--json", str(source)])
    dry_run = runner.invoke(cli, ["ocr", "--config", str(directory), "--dry-run", str(source)])

    assert run.exit_code == 3, run.output
    assert json.loads(run.stdout.splitlines()[0])["error"]["code"] == "config_error"
    assert dry_run.exit_code == 0, dry_run.output


def test_config_path_prints_a_directory_and_exits_0(tmp_path: Path) -> None:
    result = CliRunner().invoke(cli, ["--config", str(tmp_path), "config", "path"])

    assert result.exit_code == 0, result.output
    assert result.stdout == f"{tmp_path}\n"


def test_a_directory_as_config_still_redacts_the_keys_of_the_other_files(
    tmp_path: Path,
) -> None:
    other = tmp_path / "other.toml"
    ConfigStore(other).set("api-key", "sk-other-secret")
    directory = tmp_path / "sk-other-secret-dir"
    directory.mkdir()

    result = CliRunner().invoke(
        cli, ["--config", str(other), "--config", str(directory), "config", "show"]
    )

    assert result.exit_code == 3, result.output
    assert "sk-other-secret" not in result.output


@pytest.mark.parametrize("command", [["config", "path"], ["ocr", "--dry-run"]])
@pytest.mark.parametrize("nested", [False, True], ids=["same-level", "root-then-command"])
def test_a_replaced_directory_config_is_not_checked(
    tmp_path: Path, command: list[str], nested: bool
) -> None:
    config_path = tmp_path / "config.toml"
    ConfigStore(config_path).set("api-key", "sk-fake")
    source = make_pdf(tmp_path)
    if nested:
        arguments = ["--config", str(tmp_path), command[0], "--config", str(config_path)]
        arguments.extend(command[1:])
    else:
        given = ["--config", str(tmp_path), "--config", str(config_path)]
        arguments = [command[0], *given, *command[1:]]
    if command[0] == "ocr":
        arguments.append(str(source))

    result = CliRunner().invoke(cli, arguments)

    assert result.exit_code == 0, result.stderr
    if command[0] == "config":
        assert result.stdout == f"{config_path}\n"
