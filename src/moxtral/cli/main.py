from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import click

from moxtral import __version__
from moxtral.cli.agent import agent
from moxtral.cli.common import candidate_secrets, safe_terminal_text
from moxtral.cli.config import config
from moxtral.cli.ocr import ocr
from moxtral.cli.transcribe import transcribe
from moxtral.console import ConsoleBundle, create_console_bundle
from moxtral.errors import EXIT_INTERRUPTED


def default_config_path() -> Path:
    return Path("~/.moxtral/config.toml").expanduser()


@dataclass(frozen=True, slots=True)
class AppContext:
    config_path: Path
    debug: bool
    consoles: ConsoleBundle


class _RootGroup(click.Group):
    """Keeps known keys and terminal controls out of every usage error.

    Click quotes rejected values in its messages, and a value may contain the API key.
    """

    @contextmanager
    def _handle_cli_errors(self) -> Generator[None]:
        try:
            yield
        except (KeyboardInterrupt, click.Abort) as error:
            # Click's hidden prompt suppresses the traceback but keeps the original exception.
            original = error.__context__ if isinstance(error, click.Abort) else error
            if isinstance(original, KeyboardInterrupt):
                click.echo("Aborted!", err=True)
                raise click.exceptions.Exit(EXIT_INTERRUPTED) from None
            raise
        except click.UsageError as error:
            root = None if error.ctx is None else error.ctx.find_root()
            chosen_path = None if root is None else root.params.get("config_path")
            config_path = chosen_path or default_config_path()
            message = error.format_message()
            safe_message = safe_terminal_text(message, candidate_secrets(config_path))
            if safe_message == message:
                raise
            raise click.UsageError(safe_message, error.ctx) from None

    def make_context(
        self,
        info_name: str | None,
        args: list[str],
        parent: click.Context | None = None,
        **extra: object,
    ) -> click.Context:
        with self._handle_cli_errors():
            return super().make_context(info_name, args, parent, **extra)

    def invoke(self, ctx: click.Context) -> object:
        with self._handle_cli_errors():
            return super().invoke(ctx)


@click.group(
    cls=_RootGroup,
    context_settings={"help_option_names": ["-h", "--help"]},
    epilog=(
        "Run 'moxtral agent' for agent-oriented usage docs and "
        "'moxtral agent --schema' for the JSON output schema."
    ),
)
@click.version_option(version=__version__)
@click.option("--debug", is_flag=True, help="Show detailed error information.")
@click.option(
    "--config",
    "config_path",
    type=click.Path(path_type=Path, dir_okay=False),
    default=default_config_path,
    show_default="~/.moxtral/config.toml",
    help="Path to the configuration file.",
)
@click.pass_context
def cli(ctx: click.Context, debug: bool, config_path: Path) -> None:
    """Work with Mistral OCR and audio transcription."""
    ctx.obj = AppContext(
        config_path=config_path,
        debug=debug,
        consoles=create_console_bundle(),
    )


cli.add_command(agent)
cli.add_command(config)
cli.add_command(ocr)
cli.add_command(transcribe)
