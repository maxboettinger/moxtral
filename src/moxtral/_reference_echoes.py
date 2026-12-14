"""Recognize speaker reference echoes in free text and serialized request maps."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping

_WHITESPACE = r"(?:\s|\\{1,2}[rnt])"
_SPACE = _WHITESPACE + "*+"
_GAP = re.compile(_SPACE)
_FOLD = re.compile(_WHITESPACE + "++")
_BREAK = re.compile(r"(?:[\r\n]|\\{1,2}[rn])")
_CHUNK = re.compile(r"(?:[A-Za-z0-9+/_-]++|\\{1,2}/)++={0,2}")
_PLAIN = str.maketrans("-_", "+/", "\\")
_SYMBOLS = {"+": "[+-]", "/": r"\\{0,2}[/_]"}
_HEADER = 16  # RIFF, size and WAVE
_END_VALUE = re.compile(rf'(?:\.\.\.|…| \(truncated\))?{_SPACE}\\?"')
_END_MAP = re.compile(rf"{_SPACE}\}}")
_SEPARATOR = re.compile(rf"{_SPACE},")
_VALUE = re.compile(rf'{_SPACE}:{_SPACE}\\?"')
_CUT = re.compile(r'(?:[ \t]|\\{1,2}t)*+"?(?=[\r\n]|\Z)')


def _skip_space(text: str, pos: int) -> int:
    match = _GAP.match(text, pos)
    assert match
    return match.end()


class ReferenceEchoes:
    def __init__(self, clips: Mapping[str, str]) -> None:
        self.clips = clips
        # Bound the pattern by the eight WAV headers. Never compile the PCM as a regex.
        headers = {clip[:_HEADER] for clip in clips.values()}
        self._header = re.compile(
            "|".join(_SPACE.join(_SYMBOLS.get(c, c) for c in header) for header in headers)
        )
        self.start = re.compile(rf'"?\{{|,{_SPACE}(?=\\?")|(?P<clip>{self._header.pattern})')
        self.keys: dict[str, str] = {}
        for name, clip in clips.items():
            for ascii_only in (True, False):
                key = json.dumps(name, ensure_ascii=ascii_only)
                self.keys[key] = clip
                for outer_ascii in (True, False):
                    self.keys[json.dumps(key, ensure_ascii=outer_ascii)[1:-1]] = clip

    def is_entry(self, value: str, *, transcript: bool) -> bool:
        """A transcript field can share a name with a reference and still contain speech."""
        value = value.strip()
        header = self._header.match(value)
        if not header:
            return False
        return not transcript or value[self._clip_end(value, header) :] in ("", "...", "…")

    def _clip_end(self, text: str, header: re.Match[str]) -> int:
        """Only extend across a fold if the next encoded line belongs to the same clip."""
        first = _CHUNK.match(text, header.end())
        end = first.end() if first else header.end()
        if not _FOLD.match(text, end):
            return end
        prefix = _FOLD.sub("", header[0]).translate(_PLAIN)
        if first:
            prefix += first[0].translate(_PLAIN)
        clips = [clip for clip in self.clips.values() if clip.startswith(prefix)]
        offset = len(prefix)
        while fold := _FOLD.match(text, end):
            chunk = _CHUNK.match(text, fold.end())
            if not chunk:
                break
            block = chunk[0].translate(_PLAIN)
            clips = [clip for clip in clips if clip.startswith(block, offset)]
            if not clips:
                break
            offset += len(block)
            pos = chunk.end()
            complete = any(clip.startswith("=", offset) or offset == len(clip) for clip in clips)
            # A header's worth of matching data can stand alone. Shorter fragments
            # need a line or value boundary so we don't eat the A in "A caller speaks".
            if (
                not complete
                and len(block) < _HEADER
                and pos < len(text)
                and not _BREAK.match(text, pos)
                and not text.startswith(('"', r"\"", "...", "…", " (truncated)"), pos)
            ):
                break
            end = pos
            if complete:
                break
        return end

    def _cut_pair(self, text: str, pos: int) -> int | None:
        """After a verified entry, a cut can fall anywhere in the next key or value."""
        start = _skip_space(text, pos)
        if cut := _CUT.match(text, start):
            return cut.end()
        for key, clip in self.keys.items():
            end = start
            quote = r"\"" if key.startswith("\\") else '"'
            # The key includes its own spaces and escapes. Between the remaining tokens
            # a pretty printer may insert literal or JSON-escaped whitespace.
            cut = None
            for index, char in enumerate(key + ":" + quote + clip[:_HEADER]):
                at = _skip_space(text, end) if index >= len(key) else end
                if not text.startswith(char, at):
                    break
                end = at + 1
                # "After this" may start with the next character of a folded header.
                if index >= len(key) - 1:
                    cut = _CUT.match(text, end) or cut
            cut = _CUT.match(text, end) or cut
            if cut:
                return cut.end()
        # Preserve the line break introducing speech after a dangling comma.
        newline = text.rfind("\n", pos, start)
        return newline if newline >= pos and not text.startswith(('"', r"\""), start) else None

    def _map_end(self, text: str, match: re.Match[str]) -> int:
        """Read known pairs, stopping before any unrelated field or surrounding prose."""
        end = pos = match.end()
        while True:
            start = _skip_space(text, pos)
            key = next((k for k in self.keys if text.startswith(k, start)), None)
            value = _VALUE.match(text, start + len(key)) if key else None
            header = self._header.match(text, value.end()) if value else None
            if not header:
                if end != pos:
                    end = self._cut_pair(text, pos) or end
                break
            end = self._clip_end(text, header)
            close = _END_VALUE.match(text, end)
            if not close:
                break
            end = close.end()
            separator = _SEPARATOR.match(text, end)
            if not separator:
                if match[0].endswith("{") and (brace := _END_MAP.match(text, end)):
                    end = brace.end()
                break
            pos = separator.end()
        if end > match.end() and match[0].startswith('"') and text.startswith('"', end):
            return end + 1
        return end

    def clean_text(self, text: str) -> str:
        parts: list[str] = []
        start = pos = 0
        while match := self.start.search(text, pos):
            pos = match.end()
            if match.lastgroup == "clip":
                end = self._clip_end(text, match)
            else:
                end = self._map_end(text, match)
                if end == pos:
                    continue
            before = pos if match[0].startswith(",") else match.start()
            parts.extend((text[start:before], "[REDACTED]"))
            start = pos = end
        parts.append(text[start:])
        return "".join(parts)
