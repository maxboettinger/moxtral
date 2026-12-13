from __future__ import annotations

import random
import sys
from io import StringIO

import pytest

from moxtral.console import (
    ConsoleBundle,
    OutputWriteError,
    _strip_terminal_controls,
    create_console_bundle,
    sanitize_terminal_text,
)


class FlushTrackingStringIO(StringIO):
    flushed = False

    def flush(self) -> None:
        self.flushed = True
        super().flush()


def _assert_no_unsafe_controls(text: str) -> None:
    for character in text:
        codepoint = ord(character)
        assert character in "\n\t" or (
            codepoint >= 0x20 and codepoint != 0x7F and not 0x80 <= codepoint <= 0x9F
        )


def test_sanitize_terminal_text_removes_terminal_controls() -> None:
    untrusted = (
        "safe\tline\n"
        "\x1b[31mred\x1b[0m"
        "\x1b]0;owned-title\x07visible"
        "\x1b]8;;https://evil.example\x1b\\link\x1b]8;;\x1b\\"
        "\x1bPprivate-dcs\x1b\\"
        "\x1bcreset"
        "\rreturn\bback\x00\x7f"
        "\x9b2Jafter-csi"
        "\x90private-c1-dcs\x9c"
        "\x85unicode-雪"
    )

    sanitized = sanitize_terminal_text(untrusted)

    assert sanitized == ("safe\tline\nredvisiblelinkresetreturnbackafter-csiunicode-雪")
    _assert_no_unsafe_controls(sanitized)


def test_sanitizing_equals_the_full_scan_for_single_code_points() -> None:
    edges = (0xD7FF, 0xD800, 0xDBFF, 0xDC00, 0xDFFF, 0xE000, 0xFFFF, 0x10000, 0x10FFFF)
    separators = (0x2028, 0x2029, 0xFEFF)
    for codepoint in (*range(0x300), *separators, *edges):
        character = chr(codepoint)
        for text in (character, f"a{character}[31mb;c\x07d"):
            assert sanitize_terminal_text(text) == _strip_terminal_controls(text), hex(codepoint)


def test_sanitizing_equals_the_full_scan_for_random_text() -> None:
    plain = (
        "word", " ", "\n", "\t", "# Title", "|", "\\", "[31m", "]0;", "sk-secret-0123", "Bearer ",
        "[REDACTED]", "ü", "雪", "😀", "e\u0301", "\xa0", "\u2028", "\u202e", "\ud800", "\udfff",
    )  # fmt: skip
    controls = (
        "\x1b", "\x1b[", "\x1b[31m", "\x1b[0", "\x1b]0;title", "\x1bP", "\x1b\\", "\x1b(B", "\x1bc",
        "\x07", "\r", "\b", "\x00", "\x0b", "\x1f", "\x7f", "\x80", "\x85", "\x90", "\x98", "\x9b",
        "\x9b2J", "\x9c", "\x9d", "\x9e", "\x9f", "sk-\x1b[0msecret",
    )  # fmt: skip
    rng = random.Random(20)
    unchanged = 0
    for number in range(4000):
        # Half of the strings hold at least one control, at a random place.
        pieces = rng.choices(plain, k=rng.randrange(12))
        if number % 2:
            for control in rng.choices(controls, k=rng.randrange(1, 4)):
                pieces.insert(rng.randrange(len(pieces) + 1), control)
        text = "".join(pieces)
        expected = _strip_terminal_controls(text)
        assert sanitize_terminal_text(text) == expected, ascii(text)
        unchanged += text == expected
    assert unchanged == 2000


def test_write_stdout_preserves_raw_payload_and_flushes() -> None:
    stdout = FlushTrackingStringIO()
    stderr = StringIO()
    consoles = ConsoleBundle(stdout=stdout, stderr=stderr)
    payload = "# Markdown\n" + "a" * 80 + '\n{"value":"unchanged"}' + "\x1b]0;hidden-title\x07"

    consoles.write_stdout(payload)

    assert stdout.getvalue() == "# Markdown\n" + "a" * 80 + '\n{"value":"unchanged"}'
    assert not stdout.getvalue().endswith("\n")
    assert stdout.flushed is True
    assert stderr.getvalue() == ""


def test_write_stderr_routes_to_stderr_only_and_sanitizes() -> None:
    stdout = StringIO()
    stderr = FlushTrackingStringIO()
    consoles = ConsoleBundle(stdout=stdout, stderr=stderr)
    untrusted = "report\x1b[2J.pdf\x1b]0;hijacked\x07\rrewritten\n"

    consoles.write_stderr(untrusted)

    assert stdout.getvalue() == ""
    assert stderr.getvalue() == "report.pdfrewritten\n"
    assert stderr.flushed is True
    _assert_no_unsafe_controls(stderr.getvalue())


def test_production_factory_uses_the_process_standard_streams() -> None:
    consoles = create_console_bundle()

    assert consoles.stdout is sys.stdout
    assert consoles.stderr is sys.stderr


def test_factory_accepts_stdout_without_reconfigure(monkeypatch: pytest.MonkeyPatch) -> None:
    stdout = StringIO()
    monkeypatch.setattr(sys, "stdout", stdout)

    create_console_bundle().write_stdout("é中")

    assert stdout.getvalue() == "é中"


def test_a_stream_that_was_closed_at_start_discards_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)

    consoles = create_console_bundle()
    consoles.write_stdout("result\n")
    consoles.write_stderr("progress\n")
    OutputWriteError("Could not write to stdout.").show()
