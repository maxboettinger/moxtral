from __future__ import annotations

import os
import re
import stat
import tempfile
import tomllib
from collections.abc import Mapping
from contextlib import suppress
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Final

import tomli_w

from moxtral.errors import ConfigError

_CONFIG_NAMES: Final = {"api-key": "api_key"}
_SUPPORTED_KEYS: Final = {"config_version", *_CONFIG_NAMES.values()}
# A basic or a literal TOML string as the value of an api_key line, whose name may be quoted.
_API_KEY_LINE: Final = re.compile(
    r"""^[ \t]*(?:api_key|"api_key"|'api_key')[ \t]*=[ \t]*("(?:[^"\\\n]|\\.)*"|'[^'\n]*')""",
    re.MULTILINE,
)


def _set_posix_mode(path: Path, mode: int) -> None:
    if os.name == "posix":
        path.chmod(mode)


def data_dir() -> Path:
    """Return the data folder: `$MOXTRAL_HOME` if set and not blank, else `~/.moxtral`."""
    home = os.environ.get("MOXTRAL_HOME", "")
    return Path(home).expanduser() if home.strip() else Path("~/.moxtral").expanduser()


def create_private_directories(path: Path, *, require_private: bool = False) -> None:
    """Create missing directories privately and repair only the default data directory.

    A folder named by MOXTRAL_HOME is never repaired, because the user may share it.
    A failed chmod is ignored unless `require_private` is set, which makes it an OSError
    for a newly created directory.
    """
    if os.name == "posix" and not os.environ.get("MOXTRAL_HOME", "").strip():
        base = data_dir()
        if path == base or path.parent == base:
            # A failed repair must not prevent saving an already paid result.
            with suppress(OSError):
                mode = base.lstat().st_mode
                if stat.S_ISDIR(mode) and mode & 0o077:
                    _set_posix_mode(base, 0o700)

    missing: list[Path] = []
    candidate = path
    while not candidate.exists():
        missing.append(candidate)
        parent = candidate.parent
        if parent == candidate:
            break
        candidate = parent

    for directory in reversed(missing):
        try:
            directory.mkdir(mode=0o700)
        except FileExistsError:
            if not directory.is_dir():
                raise
        else:
            try:
                _set_posix_mode(directory, 0o700)
            except OSError:
                if require_private:
                    raise


def check_data_directory(path: Path) -> None:
    """Raise ConfigError unless `path` is a directory or can be created as one."""
    for candidate in (path, *path.parents):
        if not os.path.lexists(candidate):
            continue
        try:
            if candidate.is_dir():
                return
        except OSError as error:
            raise ConfigError(f"The data folder {path} cannot be used: {error}") from error
        raise ConfigError(f"The data folder {path} cannot be used: {candidate} is not a directory.")


@dataclass(frozen=True, slots=True)
class AppConfig:
    config_version: int = 1
    api_key: str | None = None


class ConfigStore:
    def __init__(
        self,
        path: Path,
        environ: Mapping[str, str] | None = None,
    ) -> None:
        self.path = path
        self._environ = os.environ if environ is None else environ

    def _read(self) -> dict[str, Any]:
        try:
            with self.path.open("rb") as config_file:
                return tomllib.load(config_file)
        except (FileNotFoundError, NotADirectoryError):
            return {}
        except (tomllib.TOMLDecodeError, UnicodeDecodeError) as error:
            raise ConfigError(f"Could not parse configuration file {self.path}: {error}") from error
        except OSError as error:
            raise ConfigError(f"Could not read configuration file {self.path}: {error}") from error

    def stored_api_keys(self) -> tuple[str, ...]:
        """Return the stored keys for redaction, even if the file is invalid.

        From a file that is not valid TOML, every `api_key = "..."` line counts.
        """
        try:
            api_key = self._read().get("api_key")
        except ConfigError:
            return self._recovered_api_keys()
        return (api_key,) if isinstance(api_key, str) and api_key.strip() else ()

    def _recovered_api_keys(self) -> tuple[str, ...]:
        try:
            text = self.path.read_bytes().decode("utf-8", errors="replace")
        except OSError:
            return ()
        keys: list[str] = []
        for match in _API_KEY_LINE.finditer(text):
            try:
                value = tomllib.loads(f"value = {match[1]}")["value"]
            except tomllib.TOMLDecodeError:
                value = match[1][1:-1]
            if value.strip():
                keys.append(value)
        return tuple(keys)

    def load(self) -> AppConfig:
        data = self._read()
        unknown_keys = data.keys() - _SUPPORTED_KEYS
        if unknown_keys:
            names = ", ".join(sorted(unknown_keys))
            raise ConfigError(f"Unknown configuration key: {names}")

        config_version = data.get("config_version", 1)
        if type(config_version) is not int or config_version != 1:
            raise ConfigError(f"Unsupported config_version {config_version!r}; expected 1.")

        api_key = data.get("api_key")
        if api_key is not None and (not isinstance(api_key, str) or not api_key.strip()):
            raise ConfigError("Configured API key must be a non-blank string.")

        return AppConfig(config_version=config_version, api_key=api_key)

    def resolve_api_key(self) -> str:
        environment_key = self._environ.get("MISTRAL_API_KEY")
        if environment_key is not None and environment_key.strip():
            return environment_key

        configured_key = self.load().api_key
        if configured_key is not None:
            return configured_key

        raise ConfigError(
            "No API key configured. Set MISTRAL_API_KEY or run `moxtral config set api-key`."
        )

    def set(self, name: str, value: str) -> None:
        field_name = self._field_name(name)
        if not value.strip():
            raise ConfigError(f"{name} must not be blank.")

        config = replace(self.load(), **{field_name: value})
        self._write(config)

    def unset(self, name: str) -> bool:
        field_name = self._field_name(name)
        config = self.load()
        if getattr(config, field_name) is None:
            return False

        self._write(replace(config, **{field_name: None}))
        return True

    def redacted(self) -> dict[str, int | str]:
        config = self.load()
        result: dict[str, int | str] = {"config_version": config.config_version}
        if config.api_key is not None:
            result["api_key"] = "********"
        return result

    @staticmethod
    def _field_name(name: str) -> str:
        try:
            return _CONFIG_NAMES[name]
        except KeyError as error:
            raise ConfigError(f"Unknown configuration name: {name}") from error

    def _write(self, config: AppConfig) -> None:
        data = {key: value for key, value in asdict(config).items() if value is not None}
        try:
            encoded = tomli_w.dumps(data).encode("utf-8")
        except UnicodeError as error:
            raise ConfigError(
                f"Could not encode configuration file {self.path} as UTF-8."
            ) from error

        parent = self.path.parent
        try:
            create_private_directories(parent, require_private=True)
        except OSError as error:
            raise ConfigError(
                f"Could not prepare configuration directory {parent}: {error}"
            ) from error

        temporary_path: Path | None = None

        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=parent,
                prefix=f".{self.path.name}.",
                suffix=".tmp",
                delete=False,
            ) as temporary_file:
                temporary_path = Path(temporary_file.name)
                temporary_file.write(encoded)
                temporary_file.flush()
                os.fsync(temporary_file.fileno())
                _set_posix_mode(temporary_path, 0o600)

            os.replace(temporary_path, self.path)
            _set_posix_mode(self.path, 0o600)
        except OSError as error:
            raise ConfigError(f"Could not write configuration file {self.path}: {error}") from error
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
