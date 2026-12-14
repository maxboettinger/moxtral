from __future__ import annotations

import contextlib
import os
import re
import stat
import tempfile
from collections.abc import Callable, Iterable, Mapping
from datetime import UTC, datetime
from pathlib import Path

from moxtral import __version__
from moxtral.config import create_private_directories, data_dir
from moxtral.errors import PersistenceError
from moxtral.formatters import build_envelope, serialize_json
from moxtral.models import ApiResult, Operation, OutputFormat, SavedResult, utc_now

_FALLBACK_NAME_MAX = 255
_MAX_PRESERVED_EXTENSION_BYTES = 16
_SAVED_NAME = re.compile(r"(\d{8}T\d{6}\.\d{6}Z)-(.+)", re.DOTALL)


def get_cli_version() -> str:
    return __version__


def _set_private_mode(fd: int, path: Path) -> None:
    if os.name != "posix":
        return
    fchmod = getattr(os, "fchmod", None)
    if callable(fchmod):
        fchmod(fd, 0o600)
    else:
        path.chmod(0o600)


def _write_temp_file(content: bytes, directory: Path) -> Path:
    """Write content to a private, fully synced temp file inside directory."""
    fd, temp_name = tempfile.mkstemp(
        prefix=".moxtral-",
        suffix=".tmp",
        dir=directory,
    )
    temp_path = Path(temp_name)
    try:
        with os.fdopen(fd, "wb") as output:
            _set_private_mode(output.fileno(), temp_path)
            output.write(content)
            output.flush()
            os.fsync(output.fileno())
    except BaseException:
        temp_path.unlink(missing_ok=True)
        raise
    return temp_path


def _unlink_quietly(paths: Iterable[Path]) -> None:
    for path in paths:
        with contextlib.suppress(OSError):
            path.unlink(missing_ok=True)


def _link_into_place(
    temps: dict[str, Path],
    destinations: dict[str, Path],
) -> bool:
    """Atomically link every artifact into place without overwriting.

    Returns False when any destination name is already taken so the caller
    can retry with the next collision suffix.
    """
    created: list[Path] = []
    for extension, destination in destinations.items():
        try:
            os.link(temps[extension], destination)
        except FileExistsError:
            _unlink_quietly(created)
            return False
        except OSError:
            _unlink_quietly(created)
            raise
        created.append(destination)
    return True


def _name_max(directory: Path) -> int:
    pathconf = getattr(os, "pathconf", None)
    if callable(pathconf):
        try:
            value = pathconf(directory, "PC_NAME_MAX")
        except (OSError, TypeError, ValueError):
            pass
        else:
            if isinstance(value, int) and value > 0:
                return min(value, _FALLBACK_NAME_MAX)
    return _FALLBACK_NAME_MAX


def _truncate_utf8(value: str, byte_limit: int) -> str:
    encoded = value.encode("utf-8")
    if len(encoded) <= byte_limit:
        return value
    return encoded[:byte_limit].decode("utf-8", errors="ignore")


def _fit_source_filename(filename: str, byte_limit: int) -> str:
    if len(filename.encode("utf-8")) <= byte_limit:
        return filename

    extension = Path(filename).suffix
    extension_size = len(extension.encode("utf-8"))
    if (
        extension
        and extension_size <= _MAX_PRESERVED_EXTENSION_BYTES
        and extension_size < byte_limit
    ):
        stem = filename[: -len(extension)]
        return _truncate_utf8(stem, byte_limit - extension_size) + extension
    return _truncate_utf8(filename, byte_limit)


def _candidate_destinations(
    *,
    directory: Path,
    timestamp: str,
    suffix: int,
    source_filename: str,
    extensions: tuple[str, ...],
    name_max: int,
) -> dict[str, Path]:
    counter = "" if suffix == 0 else f"-{suffix}"
    prefix = f"{timestamp}{counter}-"
    byte_limit = (
        name_max
        - len(prefix.encode("utf-8"))
        - max(len(extension.encode("utf-8")) for extension in extensions)
    )
    if byte_limit <= 0:
        raise OSError("filesystem name limit is too small for result names")
    fitted_filename = _fit_source_filename(source_filename, byte_limit)
    base_name = f"{prefix}{fitted_filename}"
    return {extension: directory / f"{base_name}{extension}" for extension in extensions}


def _copy_destinations(
    directory: Path, names: dict[str, str], suffix: int, name_max: int
) -> dict[str, Path]:
    """Return the copy names of saved files, fitted to `name_max` as `save` fits them.

    A collision suffix goes after the timestamp, as in `save`.
    """
    extensions = tuple(Path(name).suffix for name in names.values())
    destinations: dict[str, Path] = {}
    for key, name in names.items():
        extension = Path(name).suffix
        stem = name.removesuffix(extension)
        match = _SAVED_NAME.fullmatch(stem)
        if match is not None:
            fitted = _candidate_destinations(
                directory=directory,
                timestamp=match[1],
                suffix=suffix,
                source_filename=match[2],
                extensions=extensions,
                name_max=name_max,
            )
            destinations[key] = fitted[extension]
        elif suffix == 0:
            destinations[key] = directory / name
        else:
            counter = f"-{suffix}{extension}"
            byte_limit = name_max - len(counter.encode("utf-8"))
            destinations[key] = directory / f"{_fit_source_filename(stem, byte_limit)}{counter}"
    return destinations


def _holds(path: Path, content: bytes) -> bool | None:
    """Return None if the name is free, else whether a regular file there holds `content`.

    Only a regular file can count as the copy. A symlink or a named pipe is a collision,
    and reading a named pipe would block. Any other `lstat` error propagates, because it
    would recur for every name.
    """
    try:
        mode = path.lstat().st_mode
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(mode):
        return False
    try:
        return path.read_bytes() == content
    except OSError:
        return False


def _is_within(path: Path, directory: Path) -> bool:
    """Return whether `path` is `directory` or lies below it."""
    try:
        resolved = path.resolve()
        target = directory.resolve()
        return resolved == target or target in resolved.parents
    except (OSError, RuntimeError):
        # Let mkdir handle paths that could not be resolved.
        return False


def read_saved(saved: SavedResult) -> dict[str, bytes]:
    """Read the saved files, keyed "markdown" and "json" like the fields of `saved`."""
    contents: dict[str, bytes] = {}
    for key, path in (("markdown", saved.markdown), ("json", saved.json)):
        if path is None:
            continue
        try:
            contents[key] = path.read_bytes()
        except OSError as error:
            raise PersistenceError(f"Could not read saved result '{path}': {error}.") from error
    return contents


class ResultStore:
    def __init__(
        self,
        base_dir: Path | None = None,
        clock: Callable[[], datetime] = utc_now,
        version: Callable[[], str] = get_cli_version,
    ) -> None:
        self._base_dir = data_dir() if base_dir is None else base_dir
        self._clock = clock
        self._version = version

    @property
    def base_dir(self) -> Path:
        return self._base_dir

    def _create_directory(self, operation: Operation, output_dir: Path | None) -> Path:
        directory = output_dir or (
            self._base_dir / ("ocr" if operation is Operation.OCR else "transcriptions")
        )
        try:
            if output_dir is None and os.name == "posix":
                create_private_directories(directory)
            else:
                if os.name == "posix":
                    base = data_dir()
                    if _is_within(directory, base):
                        create_private_directories(base)
                directory.mkdir(parents=True, exist_ok=True)
        except OSError as error:
            raise PersistenceError(
                f"Could not create result directory '{directory}': {error}."
            ) from error
        return directory

    def prepare(self, operation: Operation, output_dir: Path | None = None) -> None:
        """Create the result directory and prove that it takes files.

        Call this before a paid request, so that a bad directory costs nothing.
        """
        directory = self._create_directory(operation, output_dir)
        probes: list[Path] = []
        try:
            probe = _write_temp_file(b"", directory)
            probes.append(probe)
            # `save` publishes its files with hard links, which some file systems lack.
            linked = probe.with_name(f"{probe.name}.link")
            os.link(probe, linked)
            probes.append(linked)
        except OSError as error:
            raise PersistenceError(f"Could not save results in '{directory}': {error}.") from error
        finally:
            _unlink_quietly(probes)

    def save(
        self,
        result: ApiResult,
        markdown: str,
        output_format: OutputFormat,
        output_dir: Path | None = None,
    ) -> SavedResult:
        saved_at = self._clock()
        if saved_at.utcoffset() is None:
            raise PersistenceError("Save clock must return a timezone-aware datetime.")
        timestamp = saved_at.astimezone(UTC).strftime("%Y%m%dT%H%M%S.%fZ")

        if output_format is OutputFormat.MD:
            extensions = (".md",)
        elif output_format is OutputFormat.JSON:
            extensions = (".json",)
        else:
            extensions = (".md", ".json")

        contents: dict[str, bytes] = {}
        if ".md" in extensions:
            try:
                contents[".md"] = markdown.encode("utf-8")
            except UnicodeError as error:
                raise PersistenceError(
                    f"Could not encode result Markdown as UTF-8: {error}."
                ) from error
        if ".json" in extensions:
            try:
                contents[".json"] = serialize_json(build_envelope(result, self._version())).encode(
                    "utf-8"
                )
            except (TypeError, ValueError, UnicodeError) as error:
                raise PersistenceError(f"Could not serialize result JSON: {error}.") from error

        destination_dir = self._create_directory(result.operation, output_dir)

        name_max = _name_max(destination_dir)
        temps: dict[str, Path] = {}
        try:
            try:
                for extension in extensions:
                    temps[extension] = _write_temp_file(contents[extension], destination_dir)
            except OSError as error:
                raise PersistenceError(
                    f"Could not save result in '{destination_dir}': {error}."
                ) from error

            suffix = 0
            while True:
                try:
                    destinations = _candidate_destinations(
                        directory=destination_dir,
                        timestamp=timestamp,
                        suffix=suffix,
                        source_filename=result.source.filename,
                        extensions=extensions,
                        name_max=name_max,
                    )
                except OSError as error:
                    raise PersistenceError(
                        f"Could not prepare result path in '{destination_dir}': {error}."
                    ) from error
                try:
                    published = _link_into_place(temps, destinations)
                except OSError as error:
                    raise PersistenceError(
                        f"Could not save result in '{destination_dir}': {error}."
                    ) from error
                if published:
                    return SavedResult(
                        markdown=destinations.get(".md"),
                        json=destinations.get(".json"),
                    )
                suffix += 1
        finally:
            _unlink_quietly(temps.values())

    def copy(
        self,
        operation: Operation,
        saved: SavedResult,
        contents: Mapping[str, bytes],
        output_dir: Path,
    ) -> SavedResult:
        """Copy saved result files into `output_dir` under their names, never overwriting.

        `contents` is what `read_saved(saved)` returned. A file of that name with the same
        content counts as the copy. Other content moves every file of the pair to the next
        collision suffix.
        """
        files = {
            key: path
            for key, path in (("markdown", saved.markdown), ("json", saved.json))
            if path is not None
        }
        directory = self._create_directory(operation, output_dir)
        names = {key: path.name for key, path in files.items()}
        name_max = _name_max(directory)
        temps: dict[str, Path] = {}
        try:
            suffix = 0
            while True:
                destinations = _copy_destinations(directory, names, suffix, name_max)
                held = {key: _holds(path, contents[key]) for key, path in destinations.items()}
                if False not in held.values():
                    missing = {key: path for key, path in destinations.items() if held[key] is None}
                    for key in missing:
                        if key not in temps:
                            temps[key] = _write_temp_file(contents[key], directory)
                    if _link_into_place(temps, missing):
                        return SavedResult(
                            markdown=destinations.get("markdown"), json=destinations.get("json")
                        )
                suffix += 1
        except OSError as error:
            raise PersistenceError(f"Could not copy result to '{directory}': {error}.") from error
        finally:
            _unlink_quietly(temps.values())
