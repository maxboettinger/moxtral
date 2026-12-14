"""Recognize speaker reference echoes in free text and serialized request maps.

An echo may be serialized up to three times, use any valid JSON spelling, be folded into
lines and stop anywhere. So names are compared after decoding and clips by their content.
"""

from __future__ import annotations

import re
from array import array
from collections.abc import Iterable, Iterator, Mapping

_LAYERS = range(3)  # How often the text around a map may have been serialized.
# A backslash can itself be Unicode escaped by an enclosing JSON string.
_ESCAPE = r"(?:\\u005[cC]|\\){1,7}+"
_HEX = "[0-9a-fA-F]"
_BLANK = rf"(?:[^\S\r\n]|{_ESCAPE}(?:[tf]|u00(?:09|0[bBcC]|20)))"
_WHITE = rf"(?:{_BLANK}|[\r\n]|{_ESCAPE}(?:[rn]|u000[aAdD]))"
_SPACE = rf"{_WHITE}*+"
_QUOTE = rf'(?:(?:{_ESCAPE})?"|{_ESCAPE}u0022)'
_GAP = re.compile(_SPACE)


def _symbol(char: str) -> str:
    forms = char + {"+": "-", "/": "_"}.get(char, "")
    codes = "|".join(f"{ord(form):02x}" for form in forms)
    slash = "/|" if char == "/" else ""
    return rf"(?:[{re.escape(forms)}]|{_ESCAPE}(?:{slash}u00(?i:{codes})))"


_COLON = re.compile(rf"{_SPACE}{_symbol(':')}")
_COMMA = re.compile(rf"{_SPACE}{_symbol(',')}{_SPACE}")
_BRACE = re.compile(rf"{_SPACE}{_symbol('}')}")
_LINE_END = re.compile(rf'{_BLANK}*+(?=["\r\n]|\Z)')
_NON_STRING = re.compile(r"-?\d|true|false|null|\{")
# What is left of an escape or a surrogate pair after a cut.
_CUT_ESCAPE = re.compile(
    rf"(?:{_ESCAPE}u[dD][89abAB]{_HEX}{{2}}(?!{_ESCAPE}u[dD][c-fC-F]{_HEX}{{2}}))?"
    rf'(?:{_ESCAPE}u{_HEX}{{0,3}}(?!{_HEX})|(?:\\\\){{1,3}}(?=")|{_ESCAPE}(?=[^"\\/bfnrtu]|\Z))?'
)
_AUDIO_URI = re.compile(
    rf'data:audio(?:/|{_ESCAPE}(?:/|u002f))[\w.+-]+(?:;[^,;"\r\n]++)*;base64,',
    re.IGNORECASE,
)
# Base64 symbols, also URL-safe or escaped. A whole clip must stay one fast regex run.
_DATA = re.compile(
    rf"(?:[A-Za-z0-9+/_-]++|{_ESCAPE}/"
    rf"|{_ESCAPE}u00(?:2[bdfBDF]|3[0-9]|[46][1-9a-fA-F]|[57][0-9aA]|5[fF]))++"
)
_DATA_ESCAPE = re.compile(rf"{_ESCAPE}(?:u00({_HEX}{{2}})|/)")
_PADDING = re.compile(rf"{_SPACE}(?:=|{_ESCAPE}u003[dD])")
_URL_SAFE = str.maketrans("-_", "+/")
_HEADER = 16  # RIFF, size and WAVE
# RIFF alone identifies a reference in a known pair.
_EVIDENCE = 4
# Up to eight marks around a cut note, each with any whitespace after it. A line may wrap
# between the words of a note, but a comma or a quote does not join them: [12,"bytes"].
# A mark may be Unicode escaped, as in \u005b12 more bytes\u005d or \u2026.
_MARK = rf"(?:{_ESCAPE}u(?:00(?i:2[1-9a-f]|3[a-f]|40|5[b-e]|60|7[b-e])|2026)|[^\w\s])"
_MARKS = rf"{_SPACE}(?:{_MARK}{_SPACE}){{0,8}}"
_NOTE = (
    rf"{_MARKS}(?:truncated|snip(?:ped)?|omitted|elided"
    rf"|\d+{_WHITE}++(?:more{_WHITE}++)?(?:chars?|characters|bytes))\b"
)
# One or more notes with their marks, as in [... truncated, 12 more bytes].
_NOTES = rf"(?:{_NOTE})+{_MARKS}"
_DOTS = rf"\.{{2,}}|…|{_ESCAPE}u2026"
_OPEN, _CLOSE = ("|".join(map(_symbol, brackets)) for brackets in ("[(<", "])>"))
# A whole note goes first, so [... 12 more bytes] is not cut after its dots.
_ELISION = re.compile(
    rf"{_SPACE}(?:{_NOTES}|(?:(?:{_OPEN}){_SPACE})?(?:{_DOTS})(?:{_SPACE}(?:{_CLOSE}))?)"
    rf"{_SPACE}"
)
# A marker such as [...] or [truncated] that stands in for a whole value, matched decoded.
_MARKER = re.compile(rf"\[{_SPACE}(?:{_DOTS}|{_NOTE}(?:[^\w\s\]]{_SPACE}){{0,8}}){_SPACE}\]")
# What may stand between a cut value and its closing quote.
_TAIL = re.compile(rf"\W*|{_NOTE}.*", re.DOTALL)
# Without clip bytes before it, the whole value must be a note: "12 more bytes were written."
_OMISSION = re.compile(rf"\W*|{_NOTES}")
_TAIL_LIMIT = 64
_SPEECH = re.compile(rf"['\u2019]\w|[,;:.!?]?{_BLANK}++(?!{_NOTE})[\"'(“\u2018]?\w")
_SURROGATES = re.compile(r"[\ud800-\udbff][\udc00-\udfff]")
_SIMPLE_ESCAPES = {
    **{char: char for char in '"\\/'},
    **{"b": "\b", "f": "\f", "n": "\n", "r": "\r", "t": "\t"},
}


def _skip_space(text: str, pos: int) -> int:
    match = _GAP.match(text, pos)
    assert match
    return match.end()


def _char(text: str, pos: int, depth: int) -> tuple[str, int]:
    """Read one character from inside `depth` nested JSON strings.

    The result is empty where the string ends, is cut or is not valid JSON.
    """
    if depth == 0:
        return text[pos : pos + 1], pos + 1
    char, end = _char(text, pos, depth - 1)
    if char < " " or char == '"':
        return "", pos
    if char != "\\":
        return char, end
    kind, end = _char(text, end, depth - 1)
    if kind != "u":
        return _SIMPLE_ESCAPES.get(kind, ""), end
    digits = ""
    for _ in range(4):
        digit, end = _char(text, end, depth - 1)
        digits += digit
    if not re.fullmatch(_HEX + "{4}", digits):
        return "", pos
    return chr(int(digits, 16)), end


def _decode(
    text: str, pos: int, depth: int, limit: int, *, squeeze: bool = False
) -> tuple[str, list[int]]:
    """Decode a string's content, with the raw offset before each character and at the end.

    With `squeeze`, whitespace in any spelling, also a raw line break that wrapped an escaped
    string, decodes to one blank per run. So padding does not count toward the limit.
    """
    content, offsets = "", [pos]
    while len(content) < limit:
        char, end = _char(text, pos, depth)
        if squeeze and (not char or char.isspace()) and (gap := _skip_space(text, pos)) > pos:
            char, end = " ", max(gap, end)
        pos = end
        if not char:
            break
        if content and _SURROGATES.fullmatch(content[-1] + char):
            char = (content[-1] + char).encode("utf-16", "surrogatepass").decode("utf-16")
            content = content[:-1]
            offsets.pop()
        content += char
        offsets.append(pos)
    return content, offsets


def _data(raw: str) -> str:
    """Return matched base64 symbols in the spelling of the submitted clips."""
    if "\\" in raw:
        raw = _DATA_ESCAPE.sub(lambda m: chr(int(m[1], 16)) if m[1] else "/", raw)
    return raw.translate(_URL_SAFE)


def _chunks(text: str, pos: int) -> Iterator[tuple[str, int]]:
    while chunk := _DATA.match(text, _skip_space(text, pos)):
        pos = chunk.end()
        yield _data(chunk[0]), pos


def _padding_end(text: str, pos: int, count: int) -> int:
    """Take the padding a matched clip expects here, also on a later line, and no more."""
    for _ in range(count):
        if not (padding := _PADDING.match(text, pos)):
            break
        pos = padding.end()
    return pos


def _suffix_matches(tail: str, endings: Iterable[tuple[str, int]]) -> bytearray:
    """Mark prefix lengths of tail that end a clip with one more than the clip's padding.

    KMP keeps repetitive PCM linear.
    """
    prefix: array[int] = array("I", [0])

    def advance(matched: int, char: str) -> int:
        while matched and tail[matched] != char:
            matched = int(prefix[matched - 1])
        return matched + 1 if tail[matched] == char else 0

    for char in tail[1:]:
        prefix.append(advance(prefix[-1], char))
    matches = bytearray(len(tail) + 1)
    for clip, size in endings:
        matched = 0
        for char in clip[max(0, size - len(tail)) : size]:
            matched = advance(matched, char)
        while matched >= _EVIDENCE:
            matches[matched] = max(matches[matched], 1 + len(clip) - size)
            matched = prefix[matched - 1]
    return matches


def _suffix_end(text: str, pos: int, clips: Iterable[str]) -> int:
    """Find a visible clip ending across folds, even when prose follows the last line."""
    endings = [(clip, len(clip) - clip.count("=", -2)) for clip in clips]
    limit = max(size for _, size in endings)
    data = bytearray()
    last = 0
    for block, end in _chunks(text, pos):
        if len(data) + len(block) > limit:
            break
        data.extend(block.encode("ascii"))
        last = end
    if len(data) < _EVIDENCE:
        return 0
    tail = data.decode("ascii")
    if padding := [len(clip) - size for clip, size in endings if clip.endswith(tail, 0, size)]:
        return _padding_end(text, last, max(padding))

    # Prose can look like more base64. Only accept matches at a fold boundary.
    matches = _suffix_matches(tail, endings)
    size = best = 0
    for block, end in _chunks(text, pos):
        size += len(block)
        if matches[size]:
            best = _padding_end(text, end, matches[size] - 1)
        if end == last:
            break
    return best


def _shared_start(text: str, candidates: Iterable[str]) -> int:
    """Count the characters that the text shares with the start of the closest candidate."""

    def shared(other: str) -> int:
        size = min(len(text), len(other))
        return next((i for i in range(size) if text[i] != other[i]), size)

    return max(map(shared, candidates))


def _dangling_end(text: str, end: int, pos: int) -> int:
    """Drop a comma that a cut left at the end of a line, but not one that leads into prose."""
    rest = _CUT_ESCAPE.match(text, pos)
    assert rest
    if rest.end() > pos or pos == len(text) or text[pos] == '"':
        return rest.end()
    newline = text.rfind("\n", end, pos)
    return end if newline < 0 else newline


class ReferenceEchoes:
    def __init__(self, clips: Mapping[str, str]) -> None:
        self.clips = clips
        # A key this much longer than every name is not a submitted one.
        self._key_limit = max(map(len, clips), default=0) + 256
        # Bound the pattern by the eight WAV headers. Never compile the PCM as a regex.
        headers = {clip[:_HEADER] for clip in clips.values()}
        header = "|".join(_SPACE.join(map(_symbol, header)) for header in headers)
        self._start = re.compile(
            rf'(?:(?P<quote>{_QUOTE})?{_symbol("{")}|(?P<comma>{_symbol(",")})){_SPACE}(?=["\\])'
            rf"|(?P<clip>{header})"
        )

    def is_entry(self, value: str, *, transcript: bool) -> bool:
        """A transcript field can share a name with a reference and still contain speech."""
        value = value.strip()
        end, size = self._clip_end(value, 0, pair=not transcript)
        if transcript:
            return size >= _HEADER and value[end:] in ("", "...", "…")
        return size >= _EVIDENCE

    def _clip_end(self, text: str, pos: int, *, pair: bool = False) -> tuple[int, int]:
        """Follow a clip from its first byte across folds. Return its end and symbol count.

        In a known pair a fold that matches a clip exactly is data. Other text can hold speech.
        """
        clips = list(self.clips.values())
        end, size, offset = pos, 0, 0
        if uri := _AUDIO_URI.match(text, _skip_space(text, pos)):
            pos = uri.end()
        for block, next_pos in _chunks(text, pos):
            # No JSON string holds a raw line break, so text after one is outside the value.
            broken = any(char in "\r\n" for char in text[pos : _skip_space(text, pos)])
            # Unrelated audio URIs can also begin with RIFF. Compare the available header.
            evidence = _HEADER if uri and not offset else _EVIDENCE
            clips = [clip for clip in clips if clip.startswith(block[:evidence], offset)]
            if not clips:
                break
            # Without a gap there is no telling where data ends, so take the whole run.
            clips = [clip for clip in clips if clip.startswith(block, offset)]
            end, size = pos, offset
            pos = next_pos
            offset += len(block)
            padding = [
                len(clip) - offset for clip in clips if clip[offset : offset + 1] in ("", "=")
            ]
            complete = bool(padding)
            if complete:
                pos = _padding_end(text, pos, max(padding))
            # Defer a short word before prose until another matching fold confirms it.
            # In a known pair a fold that matches a clip exactly is data.
            exact = pair and bool(clips) and not (broken and len(block) < _EVIDENCE)
            word = not exact and (
                len(block) < _EVIDENCE
                or (
                    len(block) < _HEADER
                    and block.isalpha()
                    and (block.islower() or block.istitle())
                )
            )
            if complete or not size or not word or not _SPEECH.match(text, pos):
                end, size = pos, offset
            if complete or not clips:
                break
        # A shortened clip may still show its last bytes, as in UklGR...AAAA.
        if size >= _EVIDENCE and (gap := _ELISION.match(text, end)):
            end = _suffix_end(text, gap.end(), self.clips.values()) or end
        return end, size

    def _pair_end(
        self, text: str, pos: int, depth: int, *, cut: bool
    ) -> tuple[int, int | None] | None:
        """Return the end of a name-to-clip pair and where the map may go on after its value.

        The map ends at a value that is cut. A cut marker such as [...] stays visible, so the
        map goes on after it.

        With `cut`, the text may stop anywhere in the pair. The caller then knows from an
        earlier pair that this is a reference map. Other fields and prose return None.
        """
        _, start = _char(text, pos, depth)
        key, offsets = _decode(text, start, depth + 1, self._key_limit)
        quote, end = _char(text, offsets[-1], depth)
        colon = _COLON.match(text, end) if quote == '"' else None
        if quote != '"' or key not in self.clips:
            if colon or not cut:
                return None
            size = _shared_start(key, self.clips)
            return self._cut_end(text, offsets[size], key[size : size + 1])
        if not colon:
            return (end, None) if cut else None
        value = _skip_space(text, colon.end())
        quote, start = _char(text, value, depth)
        if quote != '"':
            # Match the decoded value, as an enclosing string may escape any of its characters.
            if not cut or (quote and _NON_STRING.match(quote + _decode(text, start, depth, 4)[0])):
                return None
            # An array belongs to another field unless it is a cut marker such as
            # [truncated], [...] or [12 more bytes]. A quoted marker is still a JSON string.
            if quote == "[":
                # An enclosing string may escape any character of the marker.
                inner, offsets = _decode(text, value, depth, _TAIL_LIMIT, squeeze=True)
                first = inner[1:].lstrip(" \t\r\n")[:1]
                if first in {'"', "{", "[", "]"} or not _ELISION.match(inner, 1):
                    return None
                if marker := _MARKER.match(inner):
                    return colon.end(), offsets[marker.end()]
            partial = self._cut_end(text, value, "")
            return partial if partial and partial[0] > value else (colon.end(), None)
        end, size = self._clip_end(text, start, pair=True)
        if size < _EVIDENCE and not cut:
            return None
        tail, offsets = _decode(text, end, depth + 1, _TAIL_LIMIT)
        # Up to three symbols that could also be a word, as in "Uk (truncated)".
        short = 0
        if size < _EVIDENCE:
            rests = (clip[size:_EVIDENCE] for clip in self.clips.values())
            short = _shared_start(tail, rests)
        quote, close = _char(text, offsets[-1], depth)
        rest = _TAIL if size >= _EVIDENCE else _OMISSION
        if quote == '"' and rest.fullmatch(tail[short:]):
            return close, close
        if size >= _EVIDENCE:
            return self._cut_end(text, end, "")
        return None if quote == '"' else self._cut_end(text, offsets[short], tail[short:][:1])

    @staticmethod
    def _cut_end(text: str, pos: int, following: str) -> tuple[int, None] | None:
        """A word that runs on past the matched part belongs to another field."""
        if following.isalnum():
            return None
        match = _CUT_ESCAPE.match(text, pos)
        assert match
        return match.end(), None

    def _map_end(
        self, text: str, match: re.Match[str], *, known: bool
    ) -> tuple[int, int | None] | None:
        """Read known pairs, stopping before any unrelated field or surrounding prose.

        Return the end and, after a cut marker, where the next pair of the same map starts.
        `known` says that the match starts such a pair.
        """
        pos = match.end()
        depth = next((d for d in _LAYERS if _char(text, pos, d)[0] == '"'), None)
        if depth is None:
            return None
        end = resume = None
        while True:
            if end is not None and _char(text, pos, depth)[0] != '"':
                end = _dangling_end(text, end, pos)
                break
            pair = self._pair_end(text, pos, depth, cut=known or end is not None)
            if not pair:
                break
            end, after = pair
            if after is None:
                blank = _LINE_END.match(text, end)
                end = blank.end() if blank else end
                break
            comma = _COMMA.match(text, after)
            if after != end:
                resume = comma.end() if comma else None
                break
            if not comma:
                if not match["comma"] and (brace := _BRACE.match(text, end)):
                    end = brace.end()
                break
            pos = comma.end()
        return None if end is None else (end, resume)

    def clean_text(self, text: str) -> str:
        parts: list[str] = []
        start = pos = 0
        resume = None
        while match := self._start.search(text, pos):
            pos = match.end()
            if match["clip"]:
                end = max(pos, self._clip_end(text, match.start())[0])
            else:
                found = self._map_end(text, match, known=pos == resume)
                if found is None:
                    continue
                end, resume = found
                if (quote := match["quote"]) and text.startswith(quote, end):
                    end += len(quote)
            before = pos if match["comma"] else match.start()
            parts.extend((text[start:before], "[REDACTED]"))
            start = pos = end
        parts.append(text[start:])
        return "".join(parts)
