from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

import click

from moxtral import __version__
from moxtral.cli.agent import agent
from moxtral.cli.common import candidate_secrets, safe_terminal_text
from moxtral.cli.config import config
from moxtral.cli.ocr import ocr
from moxtral.cli.options import AppContext as AppContext
from moxtral.cli.options import default_config_path, global_options
from moxtral.cli.transcribe import transcribe
from moxtral.errors import EXIT_INTERRUPTED


class _RootGroup(click.Group):
    """Keeps known keys and terminal controls out of every usage error.

    Click quotes rejected values in its messages, and a value may contain the API key.
    """

    @contextmanager
    def _handle_cli_errors(self, args: list[str]) -> Generator[None]:
        try:
            yield
        except (KeyboardInterrupt, click.Abort) as error:
            # Click's hidden prompt suppresses the traceback but keeps the original exception.
            original = error.__context__ if isinstance(error, click.Abort) else error
            if isinstance(original, KeyboardInterrupt):
                click.echo("\nAborted!", err=True)
                raise click.exceptions.Exit(EXIT_INTERRUPTED) from None
            raise
        except click.UsageError as error:
            ctx = error.ctx
            app = ctx.find_object(AppContext) if ctx is not None else None
            config_paths = app.secret_config_paths if app else (default_config_path(),)
            if isinstance(error, click.NoSuchOption) and ctx is not None:
                # Unknown flags stop Click before even eager option callbacks run.
                probe = click.Context(
                    ctx.command, ignore_unknown_options=True, resilient_parsing=True
                )
                options, _, _ = ctx.command.make_parser(probe).parse_args(args)
                probed = tuple(Path(path) for path in options.get("config_path") or ())
                if probed:
                    given = app.given_config_paths if app else ()
                    config_paths = (*given, *probed)
            message = error.format_message()
            safe_message = safe_terminal_text(message, candidate_secrets(*config_paths))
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
        with self._handle_cli_errors(args.copy()):
            return super().make_context(info_name, args, parent, **extra)

    def invoke(self, ctx: click.Context) -> object:
        with self._handle_cli_errors(ctx.args):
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
@global_options
def cli() -> None:
    """Work with Mistral OCR and audio transcription."""


cli.add_command(agent)
cli.add_command(config)
cli.add_command(ocr)
cli.add_command(transcribe)
