from __future__ import annotations

import errno
import sys
from collections.abc import Callable, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, NoReturn, TextIO, TypeVar, cast, overload

import click

from moxtral import __version__
from moxtral.cli.agent import agent
from moxtral.cli.common import candidate_secrets, write_debug_exception
from moxtral.cli.config import config
from moxtral.cli.ocr import ocr
from moxtral.cli.transcribe import transcribe
from moxtral.console import ConsoleBundle, OutputWriteError, create_console_bundle
from moxtral.errors import EXIT_FAILURE

DEFAULT_CONFIG_PATH = Path("~/.moxtral/config.toml").expanduser()


@dataclass(frozen=True, slots=True)
class AppContext:
    config_path: Path
    debug: bool
    consoles: ConsoleBundle


_T = TypeVar("_T")


class _ResultStream:
    """Identify failures in the output streams and prevent a failed shutdown flush."""

    def __init__(self, stream: TextIO, name: str) -> None:
        self.stream = stream
        self._label = name
        self.context: AppContext | None = None
        self._failed = False
        self._stop_flushing = False

    def __getattr__(self, name: str) -> object:
        return getattr(self.stream, name)

    def _output(self, operation: Callable[..., _T], *args: object, **kwargs: object) -> _T:
        try:
            return operation(*args, **kwargs)
        except OSError as error:
            self._failed = True
            raise OutputWriteError(self._label, error) from error

    def write(self, text: str) -> int:
        return self._output(self.stream.write, text)

    def flush(self) -> None:
        if not self._stop_flushing:
            self._output(self.stream.flush)

    def reconfigure(self, *, errors: str) -> None:
        reconfigure = getattr(self.stream, "reconfigure", None)
        if callable(reconfigure):
            self._output(reconfigure, errors=errors)

    def finish(self) -> TextIO:
        if self._failed:
            self._stop_flushing = True
            return cast("TextIO", self)
        return self.stream


class _RootGroup(click.Group):
    @overload
    def main(
        self,
        args: Sequence[str] | None = None,
        prog_name: str | None = None,
        complete_var: str | None = None,
        standalone_mode: Literal[True] = True,
        **extra: object,
    ) -> NoReturn: ...

    @overload
    def main(
        self,
        args: Sequence[str] | None = None,
        prog_name: str | None = None,
        complete_var: str | None = None,
        standalone_mode: bool = ...,
        **extra: object,
    ) -> object: ...

    def main(
        self,
        args: Sequence[str] | None = None,
        prog_name: str | None = None,
        complete_var: str | None = None,
        standalone_mode: bool = True,
        **extra: object,
    ) -> object:
        stdout = _ResultStream(sys.stdout, "stdout")
        stderr = _ResultStream(sys.stderr, "stderr")
        sys.stdout = cast("TextIO", stdout)
        sys.stderr = cast("TextIO", stderr)
        try:
            try:
                result = super().main(
                    args,
                    prog_name,
                    complete_var,
                    standalone_mode,
                    **extra,
                )
            except SystemExit:
                # CPython changes the exit status if its final flush fails.
                stdout.flush()
                stderr.flush()
                raise
            return result
        except OutputWriteError as error:
            if not standalone_mode:
                raise
            if error.error.errno != errno.EPIPE:
                with suppress(OutputWriteError):
                    stderr.write(f"Error: {error}\n")
                    stderr.flush()
                    context = stdout.context
                    if context is not None and context.debug:
                        write_debug_exception(
                            context,
                            error.error,
                            secrets=candidate_secrets(context),
                            debug_context="writing command output",
                        )
            raise SystemExit(EXIT_FAILURE) from None
        finally:
            if sys.stdout is stdout:
                sys.stdout = stdout.finish()
            if sys.stderr is stderr:
                sys.stderr = stderr.finish()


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
    default=DEFAULT_CONFIG_PATH,
    show_default="~/.moxtral/config.toml",
    help="Path to the configuration file.",
)
@click.pass_context
def cli(ctx: click.Context, debug: bool, config_path: Path) -> None:
    """Work with Mistral OCR and audio transcription."""
    context = AppContext(
        config_path=config_path,
        debug=debug,
        consoles=create_console_bundle(),
    )
    ctx.obj = context
    if isinstance(sys.stdout, _ResultStream):
        sys.stdout.context = context


cli.add_command(agent)
cli.add_command(config)
cli.add_command(ocr)
cli.add_command(transcribe)
