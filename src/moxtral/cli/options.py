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


def _apply_option(ctx: click.Context, param: click.Parameter, value: Path | bool | None) -> None:
    current = ctx.ensure_object(AppContext)
    if not value:
        return
    assert param.name is not None
    updated = replace(current, **{param.name: value})
    node: click.Context | None = ctx
    while node is not None:
        node.obj = updated
        node = node.parent


def global_options(command: _Command) -> _Command:
    command = click.option(
        "--config",
        "config_path",
        type=click.Path(path_type=Path, dir_okay=False),
        is_eager=True,
        callback=_apply_option,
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
        callback=_apply_option,
        expose_value=False,
        help="Show detailed error information.",
    )(command)
