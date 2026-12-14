from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TypeVar

import click

from moxtral.config import data_dir
from moxtral.console import ConsoleBundle, create_console_bundle

_Command = TypeVar("_Command", bound=Callable[..., object])


def default_config_path() -> Path:
    return data_dir() / "config.toml"


@dataclass(frozen=True, slots=True)
class AppContext:
    config_path: Path = field(default_factory=default_config_path)
    debug: bool = False
    consoles: ConsoleBundle = field(default_factory=create_console_bundle)
    given_config_paths: tuple[Path, ...] = ()
    """Every --config value in order. The last one is `config_path`."""

    @property
    def secret_config_paths(self) -> tuple[Path, ...]:
        """Return the config files whose keys must be redacted."""
        return self.given_config_paths or (self.config_path,)


def _set_context(ctx: click.Context, updated: AppContext) -> None:
    node: click.Context | None = ctx
    while node is not None:
        node.obj = updated
        node = node.parent


# Not readable=True: ConfigStore reports an unreadable file as a setup error.
_CONFIG_FILE = click.Path(path_type=Path, dir_okay=False, readable=False)


def _apply_config(ctx: click.Context, param: click.Parameter, value: tuple[Path, ...]) -> None:
    current = ctx.ensure_object(AppContext)
    if value:
        # Only the last value is used, so an earlier one may be a directory.
        _CONFIG_FILE.convert(value[-1], param, ctx)
        given = (*current.given_config_paths, *value)
        _set_context(ctx, replace(current, config_path=value[-1], given_config_paths=given))


def _apply_debug(ctx: click.Context, param: click.Parameter, value: bool) -> None:
    current = ctx.ensure_object(AppContext)
    if value:
        _set_context(ctx, replace(current, debug=True))


def global_options(command: _Command) -> _Command:
    command = click.option(
        "--config",
        "config_path",
        type=click.Path(path_type=Path, readable=False),
        metavar="FILE",
        multiple=True,
        is_eager=True,
        callback=_apply_config,
        expose_value=False,
        show_default="~/.moxtral/config.toml",
        help=(
            "Path to the configuration file. MOXTRAL_HOME, if set, replaces ~/.moxtral in the "
            "default."
        ),
    )(command)
    return click.option(
        "--debug",
        is_flag=True,
        callback=_apply_debug,
        expose_value=False,
        help="Show detailed error information.",
    )(command)
