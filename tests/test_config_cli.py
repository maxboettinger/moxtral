import os
from io import BytesIO
from pathlib import Path

import pytest
from click.testing import CliRunner

import moxtral.cli.config as config_cli
from moxtral.cli.main import cli
from moxtral.config import ConfigStore
from moxtral.errors import ConfigError


def test_config_set_prompts_for_hidden_confirmed_api_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "config.toml"
    secret = "prompt-secret"
    monkeypatch.setattr(config_cli, "_stdin_is_terminal", lambda: True)

    result = CliRunner().invoke(
        cli,
        ["--config", str(path), "config", "set", "api-key"],
        input=f"{secret}\n{secret}\n",
    )

    assert result.exit_code == 0
    assert "API key" in result.output
    assert secret not in result.output
    assert ConfigStore(path).load().api_key == secret


class _InterruptedInput(BytesIO):
    def read1(self, size: int | None = -1, /) -> bytes:
        raise KeyboardInterrupt


@pytest.mark.parametrize(
    ("interrupted", "exit_code"), [(True, 130), (False, 1)], ids=["ctrl-c", "ctrl-d"]
)
def test_config_set_prompt_abort(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, interrupted: bool, exit_code: int
) -> None:
    path = tmp_path / "config.toml"
    monkeypatch.setattr(config_cli, "_stdin_is_terminal", lambda: True)

    result = CliRunner().invoke(
        cli,
        ["--config", str(path), "config", "set", "api-key"],
        input=_InterruptedInput() if interrupted else "",
    )

    assert result.exit_code == exit_code
    assert result.stderr == ("\nAborted!\n" if interrupted else "Aborted!\n")
    assert not path.exists()


def test_config_set_prompt_rejects_blank_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "config.toml"
    monkeypatch.setattr(config_cli, "_stdin_is_terminal", lambda: True)

    result = CliRunner().invoke(
        cli, ["--config", str(path), "config", "set", "api-key"], input="   \n   \n"
    )

    assert result.exit_code == 1
    assert result.stderr == "Error: api-key must not be blank.\n"
    assert not path.exists()


def test_config_set_requires_stdin_flag_for_piped_input(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    piped_input = BytesIO(b"piped-key\npiped-key\n")

    result = CliRunner().invoke(
        cli, ["--config", str(path), "config", "set", "api-key"], input=piped_input
    )

    assert result.exit_code == 2
    assert result.stdout == ""
    assert "moxtral config set api-key --stdin" in result.stderr
    assert piped_input.tell() == 0
    assert not path.exists()


def test_config_set_requires_stdin_flag_when_stdin_is_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "config.toml"
    monkeypatch.setattr(config_cli.sys, "stdin", None)
    monkeypatch.setattr(config_cli.click, "prompt", lambda *args, **kwargs: "prompt-secret")

    with pytest.raises(SystemExit) as exit_info:
        cli.main(["--config", str(path), "config", "set", "api-key"])

    assert exit_info.value.code == 2
    assert "moxtral config set api-key --stdin" in capsys.readouterr().err
    assert not path.exists()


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
    assert show_result.stdout == 'config_version = 1\napi_key = "********"\n'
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
    assert result.stdout == f"{path}\n"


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


@pytest.mark.parametrize(
    "arguments",
    [["set", "api-key", "--stdin"], ["show"], ["unset", "api-key"]],
    ids=["set", "show", "unset"],
)
def test_config_errors_are_clean_click_errors(tmp_path: Path, arguments: list[str]) -> None:
    path = tmp_path / "config.toml"
    path.write_text("not = [valid", encoding="utf-8")

    result = CliRunner().invoke(
        cli,
        ["--config", str(path), "config", *arguments],
        input="test-key\n",
    )

    assert result.exit_code == 3
    assert result.stdout == ""
    assert result.stderr.startswith("Error: Could not parse")
    assert "Traceback" not in result.stderr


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

    assert normal.exit_code == 3
    assert debug.exit_code == 3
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

    assert result.exit_code == 3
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

    assert result.exit_code == 3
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
        runner = CliRunner()
        result = runner.invoke(cli, ["--config", str(path), "config", "path"])
        show_result = runner.invoke(cli, ["--config", str(path), "config", "show"])
    finally:
        directory.chmod(0o700)

    assert result.exit_code == 0, result.exception
    assert result.stdout == f"{path}\n"
    assert show_result.exit_code == 3
    assert "Error: Could not read configuration file" in show_result.stderr


@pytest.mark.parametrize("level", [0, 1, 2])
def test_config_show_uses_last_path_and_debug_at_any_level(tmp_path: Path, level: int) -> None:
    path = tmp_path / "broken.toml"
    path.write_text("[", encoding="utf-8")
    options = [["--config", "first.toml"], ["--config", "second.toml"], ["--config", str(path)]]
    options[level].append("--debug")

    result = CliRunner().invoke(cli, [*options[0], "config", *options[1], "show", *options[2]])

    assert result.exit_code == 3
    assert "Context: showing configuration" in result.stderr
    assert "broken.toml" in result.stderr


@pytest.mark.parametrize(("command", "hint"), [("set", "prompt"), ("unset", "value")])
def test_config_rejects_positional_keys_with_global_options(
    tmp_path: Path, command: str, hint: str
) -> None:
    path = tmp_path / "late.toml"
    result = CliRunner().invoke(
        cli, ["config", "--debug", command, "api-key", "secret", "--config", str(path)]
    )

    assert result.exit_code == 2
    assert "secret" not in result.output
    assert hint in result.stderr
    assert not path.exists()


def test_config_write_commands_accept_global_options(tmp_path: Path) -> None:
    path = tmp_path / "late.toml"
    options = ["--debug", "--config", str(path)]
    runner = CliRunner()

    saved = runner.invoke(cli, ["config", "set", "api-key", "--stdin", *options], input="secret")
    assert saved.exit_code == 0
    assert ConfigStore(path).load().api_key == "secret"
    removed = runner.invoke(cli, ["config", "unset", *options, "api-key"])
    assert removed.exit_code == 0
    assert ConfigStore(path).load().api_key is None


@pytest.mark.parametrize(("value", "expected"), [("data", "data"), ("  ", ".moxtral")])
def test_config_path_follows_moxtral_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, value: str, expected: str
) -> None:
    monkeypatch.setenv("MOXTRAL_HOME", str(tmp_path / value) if value.strip() else value)

    result = CliRunner().invoke(cli, ["config", "path"])

    assert result.exit_code == 0
    assert result.stdout == f"{tmp_path / expected / 'config.toml'}\n"


def test_config_option_wins_over_moxtral_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MOXTRAL_HOME", str(tmp_path / "data"))
    path = tmp_path / "elsewhere.toml"

    result = CliRunner().invoke(cli, ["--config", str(path), "config", "path"])

    assert result.stdout == f"{path}\n"


def test_config_help_mentions_moxtral_home() -> None:
    result = CliRunner().invoke(cli, ["--help"])

    assert "MOXTRAL_HOME" in result.output


@pytest.mark.parametrize("arguments", [["path"], ["show"]], ids=["path", "show"])
def test_default_config_key_is_redacted_when_config_names_another_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, arguments: list[str]
) -> None:
    secret = "sk-default-config-key"
    home = tmp_path / "home"
    monkeypatch.setenv("MOXTRAL_HOME", str(home))
    ConfigStore(home / "config.toml").set("api-key", secret)
    folder = tmp_path / secret
    folder.mkdir()

    result = CliRunner().invoke(cli, ["--config", str(folder), "config", *arguments])

    assert secret not in result.stdout
    assert secret not in result.stderr
