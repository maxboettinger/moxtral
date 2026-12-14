from __future__ import annotations

import shlex
from pathlib import Path

import pytest
from click.testing import CliRunner
from conftest import make_wav

from moxtral.cli.main import cli


def test_root_help_shows_unexpanded_config_default() -> None:
    result = CliRunner().invoke(cli, ["--help"], terminal_width=80)
    assert result.exit_code == 0
    assert "[default: (~/.moxtral/config.toml)]" in " ".join(result.output.split())


@pytest.mark.parametrize(
    "command,expected_examples",
    [("ocr", 2), ("transcribe", 3)],
)
@pytest.mark.parametrize("width", [80, 120])
def test_help_examples_are_separate_and_valid(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    command: str,
    expected_examples: int,
    width: int,
) -> None:
    monkeypatch.chdir(tmp_path)
    for name in ("document.pdf", "audio.mp3", "meeting.mp3"):
        (tmp_path / name).write_bytes(b"sample")
    make_wav(tmp_path, "alice.wav")
    env = {"MISTRAL_API_KEY": "", "MOXTRAL_HOME": str(tmp_path / "home")}
    config_path = tmp_path / "config.toml"
    help_result = CliRunner().invoke(cli, [command, "--help"], terminal_width=width, env=env)
    assert help_result.exit_code == 0
    examples = [
        line.strip()
        for line in help_result.output.splitlines()
        if line.strip().startswith("moxtral ")
    ]
    assert len(examples) == expected_examples
    for example in examples:
        args = shlex.split(example)[1:]
        result = CliRunner().invoke(
            cli,
            ["--config", str(config_path), *args, "--dry-run"],
            env=env,
        )
        assert result.exit_code == 0, result.output
