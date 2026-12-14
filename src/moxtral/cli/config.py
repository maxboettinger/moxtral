from __future__ import annotations

import sys
from typing import TYPE_CHECKING, NoReturn, cast

import click
import tomli_w
from click.exceptions import NoSuchCommand

from moxtral.cli.common import (
    candidate_secrets,
    extend_secrets,
    safe_terminal_text,
    write_debug_exception,
)
from moxtral.cli.options import global_options
from moxtral.config import ConfigStore
from moxtral.errors import EXIT_SETUP, ConfigError

if TYPE_CHECKING:
    from moxtral.cli.main import AppContext


class _ConfigGroup(click.Group):
    def _usage_error(self, ctx: click.Context) -> click.UsageError:
        commands = ", ".join(self.list_commands(ctx))
        return click.UsageError(f"Expected a config subcommand: {commands}.", ctx)

    def parse_args(self, ctx: click.Context, args: list[str]) -> list[str]:
        try:
            return super().parse_args(ctx, args)
        except click.NoSuchOption:
            raise self._usage_error(ctx) from None

    def resolve_command(
        self, ctx: click.Context, args: list[str]
    ) -> tuple[str | None, click.Command | None, list[str]]:
        try:
            return super().resolve_command(ctx, args)
        except NoSuchCommand:
            raise self._usage_error(ctx) from None


class _ConfigReadCommand(click.Command):
    def parse_args(self, ctx: click.Context, args: list[str]) -> list[str]:
        try:
            return super().parse_args(ctx, args)
        except click.UsageError:
            raise click.UsageError(
                "This command accepts only --config, --debug and --help.", ctx
            ) from None


@click.group(cls=_ConfigGroup, short_help="Manage CLI configuration.")
@global_options
def config() -> None:
    """Manage CLI configuration."""


class _SettingName(click.Choice[str]):
    """A name choice that never echoes a rejected value, which may be the API key."""

    def __init__(self) -> None:
        super().__init__(["api-key"])

    def convert(
        self,
        value: object,
        param: click.Parameter | None,
        ctx: click.Context | None,
    ) -> str:
        if value not in self.choices:
            self.fail(f"unknown name; supported: {', '.join(self.choices)}", param, ctx)
        return str(value)


class _ConfigSetupError(click.ClickException):
    exit_code = EXIT_SETUP


def _raise_config_error(
    context: AppContext,
    error: ConfigError,
    *,
    secrets: tuple[str, ...],
    debug_context: str,
) -> NoReturn:
    if context.debug:
        write_debug_exception(
            context,
            error,
            secrets=secrets,
            debug_context=debug_context,
        )
    raise _ConfigSetupError(safe_terminal_text(str(error), secrets)) from error


def _stdin_is_terminal() -> bool:
    return sys.stdin is not None and bool(sys.stdin.isatty())


@config.command(
    "set",
    context_settings={
        "allow_extra_args": True,
        "ignore_unknown_options": True,
    },
)
@click.argument("name", type=_SettingName())
@click.option(
    "--stdin",
    "read_stdin",
    is_flag=True,
    help="Read the value from standard input.",
)
@global_options
@click.pass_context
def set_value(context: click.Context, name: str, read_stdin: bool) -> None:
    """Set a configuration value."""
    if context.args:
        raise click.UsageError(
            "API keys must be provided through the prompt or --stdin.",
            ctx=context,
        )

    app_context = cast("AppContext", context.obj)
    if read_stdin:
        if _stdin_is_terminal():
            end_input = "Ctrl-Z followed by Enter" if sys.platform == "win32" else "Ctrl-D"
            app_context.consoles.write_stderr(
                f"Reading API key from stdin; finish with {end_input}.\n"
            )
        try:
            value = sys.stdin.read().rstrip("\r\n")
        except UnicodeError as error:
            raise click.ClickException("Could not read API key from standard input.") from error
        if not value:
            raise click.ClickException("Standard input must not be empty.")
        if "\r" in value or "\n" in value:
            raise click.ClickException("Standard input must contain a single line.")
    else:
        if not _stdin_is_terminal():
            raise click.UsageError(
                "Standard input is not a terminal. Use `moxtral config set api-key --stdin`.",
                ctx=context,
            )
        value = click.prompt(
            "API key",
            hide_input=True,
            confirmation_prompt=True,
        )

    if not value.strip():
        raise click.ClickException(f"{name} must not be blank.")

    try:
        ConfigStore(app_context.config_path).set(name, value)
    except ConfigError as error:
        secrets = extend_secrets(candidate_secrets(*app_context.secret_config_paths), value)
        _raise_config_error(
            app_context,
            error,
            secrets=secrets,
            debug_context=f"setting configuration {name}",
        )

    app_context.consoles.write_stdout("Configuration updated.\n")


@config.command("show", cls=_ConfigReadCommand)
@global_options
@click.pass_obj
def show(context: AppContext) -> None:
    """Show configuration with secrets redacted."""
    try:
        values = ConfigStore(context.config_path).redacted()
    except ConfigError as error:
        _raise_config_error(
            context,
            error,
            secrets=candidate_secrets(*context.secret_config_paths),
            debug_context="showing configuration",
        )

    context.consoles.write_stdout(tomli_w.dumps(values))


@config.command(
    "unset",
    context_settings={"allow_extra_args": True, "ignore_unknown_options": True},
)
@click.argument("name", type=_SettingName())
@global_options
@click.pass_context
def unset(context: click.Context, name: str) -> None:
    """Remove a configuration value."""
    if context.args:
        raise click.UsageError(
            "Do not provide a value when unsetting a configuration key.", ctx=context
        )
    app_context = cast("AppContext", context.obj)
    try:
        removed = ConfigStore(app_context.config_path).unset(name)
    except ConfigError as error:
        _raise_config_error(
            app_context,
            error,
            secrets=candidate_secrets(*app_context.secret_config_paths),
            debug_context=f"unsetting configuration {name}",
        )

    if removed:
        app_context.consoles.write_stdout(f"{name} removed.\n")
    else:
        app_context.consoles.write_stdout(f"{name} already absent.\n")


@config.command("path", cls=_ConfigReadCommand)
@global_options
@click.pass_obj
def show_path(context: AppContext) -> None:
    """Print the effective configuration path."""
    secrets = candidate_secrets(*context.secret_config_paths)
    path = safe_terminal_text(str(context.config_path), secrets)
    context.consoles.write_stdout(f"{path}\n")
