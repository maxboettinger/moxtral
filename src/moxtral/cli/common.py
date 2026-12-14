from __future__ import annotations

import math
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Protocol, cast

import click

from moxtral.config import ConfigStore
from moxtral.console import sanitize_terminal_text
from moxtral.errors import (
    InputError,
    error_cause,
    format_debug_exception,
    redact,
    translate_exception,
)
from moxtral.models import ApiResult, InputSource, JSONMapping, JSONValue


def read_option_file(option: str, path: Path) -> str:
    """Read a UTF-8 option file, accepting an optional byte order mark."""
    try:
        return path.read_bytes().decode("utf-8-sig")
    except OSError as error:
        raise InputError(f"{option} could not read the file: {error_cause(error)}.") from error
    except UnicodeDecodeError as error:
        raise InputError(f"{option} requires a UTF-8 file.") from error


def positive_days(
    context: click.Context,
    parameter: click.Parameter,
    value: float,
) -> float:
    """Validate a look-back window expressed as a positive, finite number of days."""
    if not math.isfinite(value) or value <= 0:
        raise click.BadParameter(
            "must be a positive number of days",
            ctx=context,
            param=parameter,
        )
    return value


def nonnegative_integer(
    context: click.Context,
    parameter: click.Parameter,
    value: int | None,
) -> int | None:
    """Validate an optional nonnegative integer click option."""
    if value is not None and value < 0:
        raise click.BadParameter(
            "must be a nonnegative integer",
            ctx=context,
            param=parameter,
        )
    return value


class CommandConsoles(Protocol):
    def write_stdout(self, payload: str) -> None: ...

    def write_stderr(self, payload: str) -> None: ...


class CommandContext(Protocol):
    @property
    def config_path(self) -> Path: ...

    @property
    def debug(self) -> bool: ...

    @property
    def consoles(self) -> CommandConsoles: ...


def safe_terminal_text(text: str, secrets: tuple[str, ...]) -> str:
    """Sanitize terminal controls and redact every resulting secret variant."""
    safe_text = sanitize_terminal_text(text)
    secret_variants: list[str] = []
    for secret in secrets:
        if not secret.strip():
            continue
        secret_variants.append(secret)
        secret_variants.append(sanitize_terminal_text(secret))
    return redact(safe_text, secret_variants)


def candidate_secrets(*config_paths: Path) -> tuple[str, ...]:
    """Collect potential keys without allowing config errors to mask input errors."""
    secrets: list[str] = []
    environment_key = os.environ.get("MISTRAL_API_KEY")
    if environment_key is not None and environment_key.strip():
        secrets.append(environment_key)

    for config_path in config_paths:
        secrets.extend(ConfigStore(config_path).stored_api_keys())
    return tuple(dict.fromkeys(secrets))


def extend_secrets(secrets: tuple[str, ...], secret: str) -> tuple[str, ...]:
    """Append a newly resolved secret while preserving order and uniqueness."""
    if secret in secrets:
        return secrets
    return (*secrets, secret)


def _redact_json_value(
    value: JSONValue,
    secrets: tuple[str, ...],
) -> JSONValue:
    if isinstance(value, str):
        return redact(value, secrets)
    if isinstance(value, list):
        return [_redact_json_value(item, secrets) for item in value]
    if isinstance(value, Mapping):
        return redact_json_mapping(cast(JSONMapping, value), secrets)
    return value


def redact_json_mapping(
    mapping: JSONMapping,
    secrets: tuple[str, ...],
) -> dict[str, JSONValue]:
    """Return a copy of a JSON mapping with secrets recursively removed."""
    redacted_mapping: dict[str, JSONValue] = {}
    for key, value in mapping.items():
        safe_key = redact(key, secrets)
        unique_key = safe_key
        suffix = 1
        while unique_key in redacted_mapping:
            unique_key = f"{safe_key}#{suffix}"
            suffix += 1
        redacted_mapping[unique_key] = _redact_json_value(value, secrets)
    return redacted_mapping


def _redact_source(
    source: InputSource,
    secrets: tuple[str, ...],
) -> InputSource:
    safe_path = None if source.path is None else Path(redact(str(source.path), secrets))
    return InputSource(
        kind=source.kind,
        value=redact(source.value, secrets),
        filename=redact(source.filename, secrets),
        path=safe_path,
        ocr_kind=source.ocr_kind,
    )


def redact_result(
    result: ApiResult,
    secrets: tuple[str, ...],
) -> ApiResult:
    """Return an API result with secrets recursively removed."""
    return ApiResult(
        operation=result.operation,
        source=_redact_source(result.source, secrets),
        request_metadata=redact_json_mapping(result.request_metadata, secrets),
        response=redact_json_mapping(result.response, secrets),
        created_at=result.created_at,
    )


def report_error(
    context: CommandContext,
    error: Exception,
    *,
    secrets: tuple[str, ...],
    setup_debug_context: str,
    source_debug_prefix: str,
    source: str | None = None,
) -> None:
    """Translate and safely report a setup or per-source command error."""
    translated = translate_exception(error)
    line = f"Setup error: {translated}\n" if source is None else f"{source}: {translated}\n"
    debug_context = setup_debug_context if source is None else f"{source_debug_prefix}: {source}"
    context.consoles.write_stderr(safe_terminal_text(line, secrets))
    if context.debug:
        write_debug_exception(
            context,
            error,
            secrets=secrets,
            debug_context=debug_context,
        )


def write_debug_exception(
    context: CommandContext,
    error: Exception,
    *,
    secrets: tuple[str, ...],
    debug_context: str,
) -> None:
    """Write traceback diagnostics through the shared safe terminal boundary."""
    formatted = format_debug_exception(
        error,
        context=debug_context,
    )
    context.consoles.write_stderr(safe_terminal_text(formatted, secrets))
