from __future__ import annotations

import errno
import os
import re
import sys
from contextlib import suppress
from dataclasses import dataclass
from typing import IO, Protocol

import click

_ESC = "\x1b"
_BEL = "\x07"
_C1_CSI = "\x9b"
_C1_ST = "\x9c"
_STRING_CONTROL_STARTS = {"P", "X", "]", "^", "_"}
_C1_STRING_CONTROL_STARTS = {"\x90", "\x98", "\x9d", "\x9e", "\x9f"}
# Every character that _strip_terminal_controls removes or interprets.
_CONTROL_CHARACTER = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")


def _consume_control_string(text: str, start: int, *, osc: bool) -> int:
    index = start
    while index < len(text):
        character = text[index]
        if character == _C1_ST or (osc and character == _BEL):
            return index + 1
        if character == _ESC and index + 1 < len(text) and text[index + 1] == "\\":
            return index + 2
        index += 1
    return len(text)


def _consume_csi(text: str, start: int) -> int:
    index = start
    while index < len(text):
        codepoint = ord(text[index])
        if 0x40 <= codepoint <= 0x7E:
            return index + 1
        if 0x20 <= codepoint <= 0x3F:
            index += 1
            continue
        return index
    return len(text)


def _consume_escape(text: str, start: int) -> int:
    index = start + 1
    if index >= len(text):
        return index

    character = text[index]
    if character == "[":
        return _consume_csi(text, index + 1)
    if character in _STRING_CONTROL_STARTS:
        return _consume_control_string(
            text,
            index + 1,
            osc=character == "]",
        )

    codepoint = ord(character)
    while 0x20 <= codepoint <= 0x2F:
        index += 1
        if index >= len(text):
            return index
        codepoint = ord(text[index])
    if 0x30 <= codepoint <= 0x7E:
        return index + 1
    return start + 1


def _strip_terminal_controls(text: str) -> str:
    sanitized: list[str] = []
    index = 0
    while index < len(text):
        character = text[index]
        codepoint = ord(character)

        if character == _ESC:
            index = _consume_escape(text, index)
            continue
        if character == _C1_CSI:
            index = _consume_csi(text, index + 1)
            continue
        if character in _C1_STRING_CONTROL_STARTS:
            index = _consume_control_string(
                text,
                index + 1,
                osc=character == "\x9d",
            )
            continue
        if character in {"\n", "\t"}:
            sanitized.append(character)
        elif codepoint < 0x20 or codepoint == 0x7F or 0x80 <= codepoint <= 0x9F:
            pass
        else:
            sanitized.append(character)
        index += 1
    return "".join(sanitized)


def sanitize_terminal_text(text: str) -> str:
    """Remove terminal control sequences while preserving ordinary text."""
    if _CONTROL_CHARACTER.search(text) is None:
        return text
    return _strip_terminal_controls(text)


class OutputWriteError(click.ClickException):
    """A standard stream could not be written. Click reports it and exits with 1."""

    def show(self, file: IO[str] | None = None) -> None:
        if file is not None or sys.stderr is not None:
            with suppress(OSError):
                super().show(file)
        for stream in (sys.stdout, sys.stderr):
            if stream is None:  # closed when the process started
                continue
            try:
                stream.flush()
            except OSError:
                # The flush at interpreter exit would fail too and change the exit code.
                discard_unwritten(stream)


def discard_unwritten(stream: object) -> None:
    """Drop what the stream still buffers and point its file descriptor at os.devnull.

    Nothing written later reaches the old target, and the flush at interpreter exit can
    neither fail nor wait for a reader. A stream without a file descriptor stays as it is.
    """
    fileno = getattr(stream, "fileno", None)
    flush = getattr(stream, "flush", None)
    if not callable(fileno) or not callable(flush):
        return
    try:
        descriptor = fileno()
    except (OSError, ValueError):
        return
    devnull = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(devnull, descriptor)
    finally:
        os.close(devnull)
    with suppress(OSError, ValueError):
        flush()


class TextStream(Protocol):
    """The minimal writable text stream ConsoleBundle needs."""

    def write(self, text: str, /) -> int: ...

    def flush(self) -> None: ...


def _write(stream: TextStream | None, name: str, payload: str) -> None:
    if stream is None:  # closed when the process started, so discard like click.echo
        return
    try:
        stream.write(sanitize_terminal_text(payload))
        stream.flush()
    except OSError as error:
        if error.errno == errno.EPIPE:
            raise  # click exits quietly when the reader is gone
        raise OutputWriteError(f"Could not write to {name}.") from error


@dataclass(frozen=True, slots=True)
class ConsoleBundle:
    """Application output streams behind sanitizing write helpers."""

    stdout: TextStream | None
    stderr: TextStream | None

    def write_stdout(self, payload: str) -> None:
        _write(self.stdout, "stdout", payload)

    def write_stderr(self, payload: str) -> None:
        _write(self.stderr, "stderr", payload)

    def discard_stdout(self) -> None:
        """Send the rest of stdout, buffered or later, to os.devnull."""
        discard_unwritten(self.stdout)


def create_console_bundle() -> ConsoleBundle:
    """Create the bundle over the process standard streams."""
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if callable(reconfigure):
        reconfigure(errors="replace")
    return ConsoleBundle(stdout=sys.stdout, stderr=sys.stderr)
