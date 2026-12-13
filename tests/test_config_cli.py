import os
from pathlib import Path

import pytest
from click.testing import CliRunner

import moxtral.cli.config as config_cli
from moxtral.cli.main import cli
from moxtral.config import ConfigStore
from moxtral.errors import ConfigError


def test_config_set_prompts_for_hidden_confirmed_api_key(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    secret = "prompt-secret"

    result = CliRunner().invoke(
        cli,
        ["--config", str(path), "config", "set", "api-key"],
        input=f"{secret}\n{secret}\n",
    )

    assert result.exit_code == 0
    assert "API key" in result.output
    assert secret not in result.output
    assert ConfigStore(path).load().api_key == secret


def test_config_set_stdin_and_show_redact_api_key(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    secret = "stdin-secret"
    runner = CliRunner()

    set_result = runner.invoke(
        cli,
        ["--config", str(path), "config", "set", "api-key", "--stdin"],
        input=f"{secret}\n",
    )
    show_result = runner.invoke(
        cli,
        ["--config", str(path), "config", "show"],
    )

    assert set_result.exit_code == 0
    assert secret not in set_result.output
    assert show_result.exit_code == 0
    assert show_result.stdout_bytes == b'config_version = 1\napi_key = "********"\n'
    assert secret not in show_result.output


def test_config_set_stdin_strips_only_trailing_line_endings(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"

    result = CliRunner().invoke(
        cli,
        ["--config", str(path), "config", "set", "api-key", "--stdin"],
        input="  key-with-spaces  \r\n",
    )

    assert result.exit_code == 0
    assert ConfigStore(path).load().api_key == "  key-with-spaces  "


def test_config_set_stdin_rejects_empty_input(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"

    result = CliRunner().invoke(
        cli,
        ["--config", str(path), "config", "set", "api-key", "--stdin"],
        input="\n",
    )

    assert result.exit_code != 0
    assert "must not be empty" in result.output
    assert not path.exists()


def test_config_set_stdin_rejects_embedded_extra_lines(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    secret = "first-line"

    result = CliRunner().invoke(
        cli,
        ["--config", str(path), "config", "set", "api-key", "--stdin"],
        input=f"{secret}\nsecond-line\n",
    )

    assert result.exit_code != 0
    assert "single line" in result.output
    assert secret not in result.output
    assert not path.exists()


def test_config_set_rejects_positional_secret_without_echoing_it(
    tmp_path: Path,
) -> None:
    path = tmp_path / "config.toml"
    secret = "should-never-echo"

    result = CliRunner().invoke(
        cli,
        ["--config", str(path), "config", "set", "api-key", secret],
    )

    assert result.exit_code != 0
    assert "prompt" in result.output
    assert "--stdin" in result.output
    assert secret not in result.output
    assert not path.exists()


def test_config_set_rejects_option_shaped_secret_without_echoing_it(
    tmp_path: Path,
) -> None:
    path = tmp_path / "config.toml"
    secret = "--top-secret-token"

    result = CliRunner().invoke(
        cli,
        ["--config", str(path), "config", "set", "api-key", secret],
    )

    assert result.exit_code != 0
    assert "prompt" in result.output
    assert "--stdin" in result.output
    assert secret not in result.output
    assert not path.exists()


def test_config_set_stdin_rejects_invalid_utf8_without_echoing_input(
    tmp_path: Path,
) -> None:
    path = tmp_path / "config.toml"
    secret = b"should-never-echo\xff\n"

    result = CliRunner().invoke(
        cli,
        ["--config", str(path), "config", "set", "api-key", "--stdin"],
        input=secret,
    )

    assert result.exit_code != 0
    assert "Error:" in result.output
    assert "Traceback" not in result.output
    assert "should-never-echo" not in result.output
    assert not path.exists()


def test_config_set_help_has_no_positional_value_argument(tmp_path: Path) -> None:
    result = CliRunner().invoke(
        cli,
        ["--config", str(tmp_path / "config.toml"), "config", "set", "--help"],
    )

    assert result.exit_code == 0
    assert "{api-key}" in result.output
    assert "VALUE" not in result.output


def test_config_unset_reports_removed_and_already_absent(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    ConfigStore(path).set("api-key", "secret")
    runner = CliRunner()

    removed = runner.invoke(
        cli,
        ["--config", str(path), "config", "unset", "api-key"],
    )
    absent = runner.invoke(
        cli,
        ["--config", str(path), "config", "unset", "api-key"],
    )

    assert removed.exit_code == 0
    assert "removed" in removed.output.lower()
    assert absent.exit_code == 0
    assert "already absent" in absent.output.lower()
    assert "secret" not in removed.output + absent.output


def test_config_path_prints_effective_path(tmp_path: Path) -> None:
    path = tmp_path / "custom.toml"

    result = CliRunner().invoke(
        cli,
        ["--config", str(path), "config", "path"],
    )

    assert result.exit_code == 0
    assert result.stdout_bytes == (str(path) + "\n").encode()


def test_config_path_redacts_the_configured_key(tmp_path: Path) -> None:
    secret = "sk-key-in-path"
    path = tmp_path / f"{secret}.toml"
    ConfigStore(path).set("api-key", secret)

    result = CliRunner().invoke(cli, ["--config", str(path), "config", "path"])

    assert result.exit_code == 0
    assert result.stdout == f"{tmp_path / '[REDACTED].toml'}\n"


def test_config_path_strips_terminal_controls(tmp_path: Path) -> None:
    path = tmp_path / "\x1b[31mcustom.toml"

    result = CliRunner().invoke(cli, ["--config", str(path), "config", "path"], color=True)

    assert result.exit_code == 0
    assert result.stdout == f"{tmp_path / 'custom.toml'}\n"


def test_config_errors_are_clean_click_errors(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    path.write_text("not = [valid", encoding="utf-8")

    result = CliRunner().invoke(
        cli,
        ["--config", str(path), "config", "show"],
    )

    assert result.exit_code != 0
    assert "Error: Could not parse" in result.output
    assert "Traceback" not in result.output


def test_config_show_malformed_file_has_redacted_debug_traceback_only_in_debug(
    tmp_path: Path,
) -> None:
    path = tmp_path / "config.toml"
    path.write_text("not = [valid", encoding="utf-8")
    secret = "environment-secret"
    runner = CliRunner()

    normal = runner.invoke(
        cli,
        ["--config", str(path), "config", "show"],
        env={"MISTRAL_API_KEY": secret},
    )
    debug = runner.invoke(
        cli,
        ["--debug", "--config", str(path), "config", "show"],
        env={"MISTRAL_API_KEY": secret},
    )

    assert normal.exit_code != 0
    assert debug.exit_code != 0
    assert "Traceback" not in normal.output
    assert "Traceback (most recent call last)" in debug.output
    assert "moxtral.errors.ConfigError" in debug.output
    assert "Context: showing configuration" in debug.output
    assert secret not in normal.output + debug.output


def test_config_set_write_failure_debug_redacts_entered_key(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "config.toml"
    secret = "mistral-secret-key"
    payload = "mistral-\x1b[31msecret-key"

    def fail_set(store: ConfigStore, name: str, value: str) -> None:
        assert store.path == path
        assert name == "api-key"
        assert value == secret
        raise ConfigError(f"Could not write key {payload}")

    monkeypatch.setattr(config_cli.ConfigStore, "set", fail_set)
    result = CliRunner().invoke(
        cli,
        [
            "--debug",
            "--config",
            str(path),
            "config",
            "set",
            "api-key",
            "--stdin",
        ],
        input=f"{secret}\n",
        env={"MISTRAL_API_KEY": ""},
    )

    assert result.exit_code != 0
    assert "Traceback (most recent call last)" in result.output
    assert "moxtral.errors.ConfigError" in result.output
    assert "Context: setting configuration api-key" in result.output
    assert secret not in result.output
    assert "[REDACTED]" in result.output


def test_config_show_invalid_utf8_is_a_clean_click_error(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    path.write_bytes(b'api_key = "\xff"\n')

    result = CliRunner().invoke(
        cli,
        ["--config", str(path), "config", "show"],
    )

    assert result.exit_code != 0
    assert "Error: Could not parse" in result.output
    assert "Traceback" not in result.output
    assert not isinstance(result.exception, UnicodeDecodeError)


@pytest.mark.parametrize("command", ["set", "unset"])
@pytest.mark.parametrize("extra", [(), ("sk-live-extra-argument",)])
def test_config_wrong_name_is_never_echoed(
    tmp_path: Path,
    command: str,
    extra: tuple[str, ...],
) -> None:
    path = tmp_path / "config.toml"
    secret = "sk-live-mistaken-for-a-name"

    result = CliRunner().invoke(
        cli,
        ["--config", str(path), "config", command, secret, *extra],
    )

    assert result.exit_code == 2
    assert "unknown name; supported: api-key" in result.stderr
    for value in (secret, *extra):
        assert value not in result.stdout + result.stderr
    assert not path.exists()


@pytest.mark.parametrize("command", ["set", "unset"])
def test_config_help_still_shows_the_supported_name(tmp_path: Path, command: str) -> None:
    result = CliRunner().invoke(
        cli,
        ["--config", str(tmp_path / "config.toml"), "config", command, "--help"],
    )

    assert result.exit_code == 0
    assert "{api-key}" in result.output


@pytest.mark.parametrize("is_terminal", [True, False])
@pytest.mark.parametrize(
    "platform,ending", [("win32", "Ctrl-Z followed by Enter"), ("linux", "Ctrl-D")]
)
def test_config_set_stdin_says_it_is_waiting_only_on_a_terminal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    is_terminal: bool,
    platform: str,
    ending: str,
) -> None:
    path = tmp_path / "config.toml"
    monkeypatch.setattr(config_cli, "_stdin_is_terminal", lambda: is_terminal)
    monkeypatch.setattr(config_cli.sys, "platform", platform)

    result = CliRunner().invoke(
        cli,
        ["--config", str(path), "config", "set", "api-key", "--stdin"],
        input="stdin-secret\n",
    )

    assert result.exit_code == 0
    assert result.stderr == (
        f"Reading API key from stdin; finish with {ending}.\n" if is_terminal else ""
    )
    assert result.stdout == "Configuration updated.\n"


@pytest.mark.parametrize("secret", ["sk-live-secret-value", "--sk-secret"])
def test_config_unset_rejects_extra_secret_without_echoing(tmp_path: Path, secret: str) -> None:
    path = tmp_path / "config.toml"
    result = CliRunner().invoke(cli, ["--config", str(path), "config", "unset", "api-key", secret])
    assert result.exit_code == 2
    assert secret not in result.stdout
    assert secret not in result.stderr
    assert not path.exists()


@pytest.mark.parametrize("secret", ["sk-mistyped-key", "--sk-mistyped-key"])
def test_config_unknown_subcommand_does_not_echo_input(tmp_path: Path, secret: str) -> None:
    result = CliRunner().invoke(cli, ["--config", str(tmp_path / "config.toml"), "config", secret])

    assert result.exit_code == 2
    assert secret not in result.output
    assert "path, set, show, unset" in result.stderr


@pytest.mark.parametrize("command", ["show", "path"])
@pytest.mark.parametrize("secret", ["sk-extra-key", "--sk-extra-key"])
def test_config_read_commands_do_not_echo_extra_input(
    tmp_path: Path, command: str, secret: str
) -> None:
    result = CliRunner().invoke(
        cli, ["--config", str(tmp_path / "config.toml"), "config", command, secret]
    )

    assert result.exit_code == 2
    assert secret not in result.output


def test_root_still_reports_unknown_commands() -> None:
    result = CliRunner().invoke(cli, ["confgi"])

    assert result.exit_code == 2
    assert "No such command 'confgi'" in result.stderr


@pytest.mark.skipif(
    os.name != "posix" or os.geteuid() == 0, reason="needs a directory that cannot be searched"
)
def test_config_in_an_unsearchable_directory_is_a_read_error(tmp_path: Path) -> None:
    directory = tmp_path / "locked"
    directory.mkdir()
    path = directory / "config.toml"
    directory.chmod(0)
    try:
        with pytest.raises(ConfigError, match="Could not read configuration file"):
            ConfigStore(path).load()
        result = CliRunner().invoke(cli, ["--config", str(path), "config", "path"])
    finally:
        directory.chmod(0o700)

    assert result.exit_code == 0, result.exception
    assert result.stdout == f"{path}\n"
