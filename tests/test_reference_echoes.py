from __future__ import annotations

import base64
import json
import re
import struct

import pytest
from conftest import wav_bytes

from moxtral._reference_echoes import ReferenceEchoes

# Every character class a JSON encoder may escape: non-ASCII, slash, quote, backslash, astral.
_HIDDEN = 'Jörg/"青\\ 😀 Z'
_FIRST = base64.b64encode(wav_bytes(fill=0)).decode()
_SECOND = base64.b64encode(wav_bytes(fill=255)).decode()
_RAMP = base64.b64encode(wav_bytes()[:44] + struct.pack("<24000h", *range(24_000))).decode()
_MARKERS = ["", "...", "…", "..", " [truncated]", " (truncated)", "<snip>", "[12 more bytes]", "]"]


def _echoes() -> ReferenceEchoes:
    return ReferenceEchoes({"Alice": _FIRST, _HIDDEN: _SECOND, "Sam": _SECOND})


def _units(text: str, digits: str) -> str:
    raw = text.encode("utf-16-be")
    codes = [raw[i : i + 2].hex() for i in range(0, len(raw), 2)]
    if digits == "upper":
        codes = [code.upper() for code in codes]
    elif digits == "mixed":
        codes = [code[:2].upper() + code[2:] for code in codes]
    return "".join(rf"\u{code}" for code in codes)


def _token(text: str, style: str) -> str:
    """Encode one JSON string in a valid spelling that `json.dumps` need not produce."""
    if style == "slash":
        token = json.dumps(text, ensure_ascii=False).replace("/", r"\/")
    elif style == "html":
        # Some web encoders escape these so that the JSON is safe inside a page.
        token = json.dumps(text).replace(r"\"", _units('"', "lower"))
        for char in "+=/":
            token = token.replace(char, _units(char, "upper"))
    else:
        token = f'"{_units(text, style)}"'
    assert json.loads(token) == text
    return token


def _nest(text: str, layers: int, *, quotes: bool = False) -> str:
    """Serialize already serialized text again, leaving out the outer quotes."""
    for _ in range(layers):
        text = json.dumps(text, ensure_ascii=False)[1:-1]
        if quotes:
            text = text.replace(r"\"", _units('"', "lower"))
    return text


@pytest.mark.parametrize("layers", [0, 1, 2])
@pytest.mark.parametrize("style", ["slash", "lower", "upper", "mixed", "html"])
def test_any_json_spelling_of_a_pair_is_private(style: str, layers: int) -> None:
    key = _token(_HIDDEN, style)
    pair = f"{key}: {_token(_SECOND[:100], 'html' if style == 'html' else 'slash')}"
    texts = {
        f"Got {{{pair}}} back.": "Got [REDACTED] back.",
        f'Got {{"id": 7, {pair}, "ok": "J\\u00F6"}}': (
            'Got {"id": 7, [REDACTED], "ok": "J\\u00F6"}'
        ),
        f'Got {{{key}: "present"}} back.': f'Got {{{key}: "present"}} back.',
    }
    for text, expected in texts.items():
        for quotes in (False, True):
            nested = _nest(text, layers, quotes=quotes)
            assert _echoes().clean_text(nested) == _nest(expected, layers, quotes=quotes)


@pytest.mark.parametrize("layers", [0, 1, 2])
@pytest.mark.parametrize("style", ["slash", "html"])
def test_audio_data_uri_pairs_preserve_other_values_and_speech(style: str, layers: int) -> None:
    prefix = "Data:Audio/X-Wav;rate=8000;channels=1;Base64,"
    value = prefix + _SECOND[:80]
    other = prefix + base64.b64encode(wav_bytes(frames=4)).decode()
    echoes = _echoes()
    assert echoes.is_entry(value, transcript=False)
    assert not echoes.is_entry(other, transcript=False)
    assert not echoes.is_entry(value + " then speech.", transcript=True)
    pair = f"{_token(_HIDDEN, style)}: {_token(value, style)}"
    keep = f'"Sam": {_token(other, style)}'
    text = _nest(f'Before {{"id": 7, {pair}, {keep}}} then speech.', layers)
    expected = _nest(f'Before {{"id": 7, [REDACTED], {keep}}} then speech.', layers)
    assert echoes.clean_text(text) == expected


@pytest.mark.parametrize("layers", [0, 1, 2])
def test_cut_in_escaped_audio_data_leaves_no_digits(layers: int) -> None:
    start = _nest(f'{{"Sam": "data:audio/wav;base64,{_SECOND[:80]}', layers)
    escape = _nest(_units(_SECOND[80], "upper"), layers)
    for size in range(len(escape) + 1):
        assert _echoes().clean_text(start + escape[:size]) == "[REDACTED]"


@pytest.mark.parametrize("layers", [0, 1, 2])
@pytest.mark.parametrize("marker", _MARKERS)
@pytest.mark.parametrize("style", ["slash", "lower"])
def test_every_cut_in_a_second_pair_is_private(style: str, marker: str, layers: int) -> None:
    first = _nest(f'{{"Alice": "{_FIRST[:80]}", ', layers)
    second = _nest(f'{_token(_HIDDEN, style)}: "{_SECOND[:24]}', layers)
    for size in range(1, len(second) + 1):
        text = f"Before {first}{second[:size]}{marker}\nA caller speaks."
        cleaned = _echoes().clean_text(text)
        # A cut before the colon or the value may leave the space that preceded the marker.
        assert re.sub(r"(?<=\[REDACTED\]) +", "", cleaned) == (
            f"Before [REDACTED]{marker.lstrip()}\nA caller speaks."
        ), second[:size]


@pytest.mark.parametrize(
    "short", ["UklG...", "Uk…", "Uk (truncated)", "...", "", "[12 more bytes]"]
)
def test_shortened_values_do_not_end_a_map(short: str) -> None:
    pairs = {"Alice": _FIRST[:40] + "...", "Sam": short, _HIDDEN: short}
    text = json.dumps(pairs, indent=2)
    assert _echoes().clean_text(f"Got {text}, then.") == "Got [REDACTED], then."
    assert _echoes().clean_text(f"Got {text[:-9]}").startswith("Got [REDACTED]")


def test_a_named_pair_cut_inside_the_wav_header_is_private() -> None:
    assert _echoes().clean_text('{"Sam": "UklGRi... then more') == "[REDACTED]... then more"
    assert _echoes().clean_text(r'{"Sam": "UklGRi\u00') == "[REDACTED]"
    assert _echoes().clean_text("UklGRi... then more") == "UklGRi... then more"


@pytest.mark.parametrize(
    "field",
    [
        '"Sam": "present"',
        '"Sam": "Unknown"',
        '"Sam": "(unknown)"',
        '"Sam": 1.5',
        '"Sam": null',
        '"Sam": ["a"]',
        '"Sam": {"a": 1}',
        '"Samantha": "ok"',
        '"Sa": "ok"',
        '"Sam-2": "ok"',
        '"J\\u00F6rg": "ok"',
        '"status',
        '"Samantha',
    ],
)
@pytest.mark.parametrize("layers", [0, 1])
def test_unrelated_fields_after_a_pair_survive(field: str, layers: int) -> None:
    text = _nest(f'{{"Alice": "{_FIRST[:80]}", {field}', layers)
    assert _echoes().clean_text(text) == "[REDACTED]" + _nest(f", {field}", layers)


@pytest.mark.parametrize("fold", ["\n", "\r\n  ", r"\n", r"\\r\\n", " "])
@pytest.mark.parametrize(
    "after",
    ["", "]", ")", "}>", '"', "'", "`", "|", "*", "...]", "…", " [truncated]", "--snip--", "\n"],
)
def test_truncated_folds_end_at_any_punctuation(after: str, fold: str) -> None:
    for clip in (_FIRST, _SECOND):
        for size in range(1, 30):
            text = f"[{clip[:76]}{fold}{clip[76 : 76 + size]}{after}"
            cleaned = _echoes().clean_text(text)
            # Dashes are URL-safe base64 symbols, so a glued marker goes with the fragment.
            if after == "--snip--":
                if size >= 4:
                    assert cleaned == "[[REDACTED]"
            else:
                assert cleaned == f"[[REDACTED]{after}", size


@pytest.mark.parametrize("fold", ["\n", "\r\n  ", r"\n", " "])
@pytest.mark.parametrize(
    "speech",
    ["A caller speaks.", "A, B and C.", "A. Then", "A's turn.", 'A "new" caller.', "A (new) one."],
)
def test_speech_after_a_truncated_fold_survives(speech: str, fold: str) -> None:
    assert _FIRST[80] == "A"
    for data in (_FIRST[:80], _FIRST[:76] + fold + _FIRST[76:80]):
        assert _echoes().clean_text(data + fold + speech) == f"[REDACTED]{fold}{speech}"
    assert _echoes().clean_text(f"[{_FIRST[:80]}] {speech}") == f"[[REDACTED]] {speech}"


def test_the_visible_end_of_a_shortened_clip_is_private() -> None:
    short = f"{_FIRST[:20]}...{_FIRST[-12:]}"
    assert _echoes().clean_text(f"Got {short}, then.") == "Got [REDACTED], then."
    assert _echoes().clean_text(json.dumps({"Sam": short, "id": 7})) == '[REDACTED], "id": 7}'
    assert _echoes().clean_text(f"{_FIRST[:20]}... then more.") == "[REDACTED]... then more."


@pytest.mark.parametrize(
    "fold",
    ["\n", "\r\n  ", r"\u000A", r"\u000d\u000a\u0009", r"\\n", r"\u005cu000A"],
    ids=["lf", "indent", "upper", "lower", "nested", "slash"],
)
def test_folded_suffix_matches_the_actual_clip_end(fold: str) -> None:
    echoes = ReferenceEchoes({"Sam": _RAMP})
    head, tail = _RAMP[:76] + "...", _RAMP[-80:]
    for width in (40, 7, 1):
        wrapped = fold.join(tail[i : i + width] for i in range(0, len(tail), width))
        assert echoes.clean_text(head + wrapped + " then more.") == "[REDACTED] then more."
        pair = json.dumps({"Sam": head + wrapped, "id": 7})
        assert echoes.clean_text(pair) == '[REDACTED], "id": 7}'
    other = tail[:40] + fold + "This call is over."
    assert echoes.clean_text(head + other) == "[REDACTED]..." + other
    unpadded = tail[:40] + fold + tail[40:].rstrip("=")
    assert echoes.clean_text(head + unpadded + " then more.") == "[REDACTED] then more."


@pytest.mark.parametrize("slash", [r"\u005c", r"\u005C"], ids=["lower", "upper"])
def test_unicode_escaped_key_delimiters(slash: str) -> None:
    refs = {"PrivateAlias": _RAMP}
    inner = json.dumps(refs)
    middle = json.dumps(inner).replace(r"\"", r"\u0022")
    outer = json.dumps(middle).replace(r"\\u0022", slash + "u0022")
    assert json.loads(json.loads(outer)) == inner
    cleaned = ReferenceEchoes(refs).clean_text(f"Before {outer} after.")
    assert cleaned == 'Before "[REDACTED]" after.'


@pytest.mark.parametrize(
    "fold",
    [r"\u000A", r"\u000d\u000a  ", r"\u0009", r"\u0020", r"\\u000a\t", r"\u005cu000A"],
    ids=["upper", "lower", "tab", "space", "nested", "slash"],
)
def test_unicode_folds_inside_header_and_body(fold: str) -> None:
    echoes = ReferenceEchoes({"Sam": _RAMP})
    for start in (76, 8):
        text = _RAMP[:start] + fold + _RAMP[start:88] + "]"
        assert echoes.clean_text(text) == "[REDACTED]]"


@pytest.mark.parametrize("layers", [0, 1, 2])
@pytest.mark.parametrize(
    "value",
    ["[true]", "[null]", "[false]", "[true, [1]]", '{"a": 2}', '["truncated"]', "[]", "-3.1e2"],
    ids=["true", "null", "false", "nested", "obj", "string", "empty", "num"],
)
def test_non_string_json_after_a_pair_survives(value: str, layers: int) -> None:
    field = f', "Sam": {value}}}'
    text = _nest(f'{{"Alice": "{_FIRST[:76]}"' + field, layers)
    assert _echoes().clean_text(text) == "[REDACTED]" + _nest(field, layers)


@pytest.mark.parametrize("marker", ["[truncated]", "[12 more bytes]", "truncated", "--snip--"])
def test_unquoted_cut_marker_is_not_a_value(marker: str) -> None:
    text = f'{{"Alice": "{_FIRST[:76]}", "Sam": {marker}'
    assert _echoes().clean_text(text) == "[REDACTED] " + marker


@pytest.mark.parametrize("fold", ["\n", "\r\n  ", r"\u000a", " "], ids=["lf", "crlf", "esc", "sp"])
def test_matching_word_needs_more_evidence_before_prose(fold: str) -> None:
    clip = _RAMP[:76] + "This" + _RAMP[80:]
    echoes = ReferenceEchoes({"Sam": clip})
    for speech in ("This call is over.", "This: hello.", "This, too."):
        assert echoes.clean_text(clip[:76] + fold + speech) == "[REDACTED]" + fold + speech
    for rest in ("]", fold + clip[80:92] + "]"):
        assert echoes.clean_text(clip[:76] + fold + "This" + rest) == "[REDACTED]]"


@pytest.mark.parametrize("width", [1, 2, 3, 4, 8, 76])
@pytest.mark.parametrize("fold", ["\n", " ", r"\n"])
def test_folds_of_any_width_are_private(fold: str, width: int) -> None:
    clip = _SECOND[:200]
    wrapped = fold.join(clip[i : i + width] for i in range(0, len(clip), width))
    assert _echoes().clean_text(f"Got {wrapped}] now.") == "Got [REDACTED]] now."


@pytest.mark.parametrize("kind", ["folds", "slashes", "fields", "backslashes", "quotes", "tail"])
def test_long_text_is_cleaned(kind: str) -> None:
    clip = base64.b64encode(b"RIFF\x10\x10\x80\x00WAVE" + b"\xff\x00\x7f\x3f" * (2 << 20)).decode()
    echoes = ReferenceEchoes({"Sam": clip})
    if kind == "tail":
        tail = clip[-2_000_000:].rstrip("=")
        folded = "\n".join(tail[i : i + 76] for i in range(0, len(tail), 76))
        assert echoes.clean_text(clip[:76] + "..." + folded + " then.") == "[REDACTED] then."
    elif kind == "folds":
        clip = "\n".join(clip[i : i + 76] for i in range(0, len(clip), 76))
    elif kind == "slashes":
        clip = clip.replace("/", r"\/")
    noise = {"fields": ', "Sa": 1', "backslashes": "\\", "quotes": ',"'}.get(kind, "x") * 200_000
    assert echoes.clean_text(f'{noise} {{"Sam": "{clip}"}} then.') == f"{noise} [REDACTED] then."


@pytest.mark.parametrize("layers", [0, 1, 2])
@pytest.mark.parametrize("marker", ["[...]", "[…]", "[ … ]"], ids=["dots", "char", "spaced"])
def test_bracketed_ellipsis_ends_a_known_pair(marker: str, layers: int) -> None:
    text = _nest(f'{{"Alice": "{_FIRST[:76]}", "Sam": {marker}}}', layers)
    assert _echoes().clean_text(text) == "[REDACTED] " + _nest(f"{marker}}}", layers)


def test_equals_sign_after_a_cut_clip_stays() -> None:
    echoes = _echoes()
    for after in (" = the answer.", "= the answer.", "\n= the answer."):
        assert echoes.clean_text(_FIRST[:80] + after) == "[REDACTED]" + after
        pair = json.dumps({"Sam": _SECOND[:80] + after})
        assert echoes.clean_text(pair) == "[REDACTED]" + json.dumps(after)[1:] + "}"
    # Padding that the clip expects goes with it, also on its own line.
    padded = ReferenceEchoes({"Sam": _RAMP, "Ann": base64.b64encode(wav_bytes(24_001)).decode()})
    for clip in padded.clips.values():
        data = clip.rstrip("=")
        wrapped = data + "\n" + "\n".join(clip[len(data) :])
        assert padded.clean_text(f"{wrapped} = the answer.") == "[REDACTED] = the answer."
        short = f"{data[:76]}...{data[-40:]}\n{clip[len(data) :]}"
        assert padded.clean_text(f"{short} = the answer.") == "[REDACTED] = the answer."


@pytest.mark.parametrize("layers", [0, 1, 2])
@pytest.mark.parametrize("fold", ["\n", "\r\n  ", " "], ids=["lf", "crlf", "sp"])
def test_any_exact_fold_in_a_known_pair_is_private(fold: str, layers: int) -> None:
    word = "Thisdiagnose"
    clip = _RAMP[:76] + word + _RAMP[88:]
    echoes = ReferenceEchoes({"Sam": clip, "Alice": _FIRST})
    for size in range(1, len(word) + 1):
        value = clip[:76] + fold + word[:size] + ": see diagnostic"
        for refs in ({"Sam": value}, {"Alice": _FIRST[:76], "Sam": value}):
            text = _nest(json.dumps(refs), layers)
            assert echoes.clean_text(text) == _nest('[REDACTED]: see diagnostic"}', layers), size
        assert echoes.clean_text(value) == "[REDACTED]" + fold + word[:size] + ": see diagnostic"
    # Only the first four symbols match, so the word is speech.
    value = clip[:76] + fold + "Thisdetails: see diagnostic"
    for refs in ({"Sam": value}, {"Alice": _FIRST[:76], "Sam": value}):
        kept = json.dumps(fold + "Thisdetails: see diagnostic")[1:] + "}"
        assert echoes.clean_text(_nest(json.dumps(refs), layers)) == _nest(
            "[REDACTED]" + kept, layers
        )


_BRACKETS = ["[...]", "[…]", "[ … ]", "[ ... ]", "[truncated]", "[12 more bytes]", "[--snip--]"]


@pytest.mark.parametrize("layers", [0, 1, 2])
@pytest.mark.parametrize("first", range(len(_BRACKETS)))
def test_successive_cut_markers_in_a_known_map(first: int, layers: int) -> None:
    echoes = ReferenceEchoes({"Alice": _FIRST, "Sam": _SECOND, "Ann": _SECOND, _HIDDEN: _SECOND})
    a, b, c = (_BRACKETS[(first + i) % len(_BRACKETS)] for i in range(3))
    hidden = json.dumps(_HIDDEN, ensure_ascii=False)
    head = f'{{"Alice": "{_FIRST[:76]}", "Sam": {a},"Ann" :{b} , {hidden}: {c}'
    redacted = f"[REDACTED] {a},[REDACTED]{b} , [REDACTED] {c}"
    for rest, kept in [
        (', "id": 7}', ', "id": 7}'),
        ("}", "}"),
        (', "Bob": [true]}', ', "Bob": [true]}'),
        (f', "Sam": "{_SECOND[:30]}', ", [REDACTED]"),
    ]:
        assert echoes.clean_text(_nest(head + rest, layers)) == _nest(redacted + kept, layers)
    # A valid array or an unrelated field after a marker stays.
    for field in ('"Ann": [true]', '"Ann": ["..."]', '"id": [...]', '"Ann": "present"'):
        text = f'{{"Alice": "{_FIRST[:76]}", "Sam": {a}, {field}}}'
        assert echoes.clean_text(_nest(text, layers)) == _nest(f"[REDACTED] {a}, {field}}}", layers)


def _escape_once(text: str, layers: int, at: int, span: str, chars: str) -> str:
    """Nest text and let the string of layer `at` escape the given characters of one span."""
    for layer in range(1, layers + 1):
        text = _nest(text, 1)
        if layer == at:
            assert text.count(span) == 1
            escaped = "".join(_units(c, "lower") if c in chars else c for c in span)
            text = text.replace(span, escaped)
    return text


@pytest.mark.parametrize(("layers", "at"), [(1, 1), (2, 1), (2, 2)])
@pytest.mark.parametrize(
    ("span", "chars"),
    [
        ("[...],", "]"),
        ("[...],", "["),
        ("[...],", "[.],"),
        ("[…] , ", "[…] ,"),
        (" [12 more bytes],", " [12morebytes],"),
    ],
    ids=["close", "open", "all", "spaced", "note"],
)
def test_escaped_cut_markers_in_a_known_map(span: str, chars: str, layers: int, at: int) -> None:
    echoes = ReferenceEchoes({"Alice": _FIRST, "Sam": _SECOND, "Ann": _SECOND, _HIDDEN: _SECOND})
    hidden = json.dumps(_HIDDEN, ensure_ascii=False)
    head = f'{{"Alice": "{_FIRST[:76]}", "Sam": [...],"Ann" :[…] , {hidden}: [12 more bytes],'
    redacted = "[REDACTED] [...],[REDACTED][…] , [REDACTED] [12 more bytes],"
    for rest, kept in [(' "id": 7}', ' "id": 7}'), (f' "Sam": "{_SECOND[:30]}', " [REDACTED]")]:
        text = _escape_once(head + rest, layers, at, span, chars)
        decoded = text
        for _ in range(layers):
            decoded = json.loads(f'"{decoded}"')
        assert decoded == head + rest
        assert echoes.clean_text(text) == _escape_once(redacted + kept, layers, at, span, chars)


@pytest.mark.parametrize("layers", [0, 1, 2])
def test_default_encoder_spelling_of_successive_markers(layers: int) -> None:
    hidden = json.dumps(_HIDDEN)
    text = f'{{"Alice": "{_FIRST[:76]}", "Sam": […], {hidden}: [...], "Sam": "{_SECOND[:30]}'
    expected = "[REDACTED] […], [REDACTED] [...], [REDACTED]"
    for _ in range(layers):
        text, expected = json.dumps(text)[1:-1], json.dumps(expected)[1:-1]
    assert _echoes().clean_text(text) == expected


@pytest.mark.parametrize("layers", [0, 1, 2])
@pytest.mark.parametrize(
    "value",
    [
        '[12,"bytes"]',
        '[12, "bytes"]',
        '[12 ,"chars"]',
        '[[12,"more bytes"]]',
        '[12,\n"bytes"]',
        '[12\n,\t"more bytes"]',
    ],
)
def test_numeric_arrays_after_a_cut_marker_survive(value: str, layers: int) -> None:
    echoes = ReferenceEchoes({"Alice": _FIRST, "Sam Lee": _SECOND})
    text = f'{{"Alice": "{_FIRST[:76]}", "Sam Lee": [...], "Sam Lee": {value}}}'
    expected = f'[REDACTED] [...], "Sam Lee": {value}}}'
    assert echoes.clean_text(_nest(text, layers)) == _nest(expected, layers)
    marker = text.replace(value, "[12 more bytes]")
    assert echoes.clean_text(_nest(marker, layers)) == _nest(
        "[REDACTED] [...], [REDACTED] [12 more bytes]}", layers
    )


def _escape_at(text: str, layers: int, at: int, chars: str) -> str:
    """Nest text and let layer `at` escape every given character. @ stands for [REDACTED]."""
    for layer in range(1, layers + 1):
        text = _nest(text, 1)
        if layer == at:
            text = "".join(
                _units(c, "upper" if c in "}]:" else "lower") if c in chars else c for c in text
            )
    return text.replace("@", "[REDACTED]")


@pytest.mark.parametrize(("layers", "at"), [(1, 1), (2, 1), (2, 2)])
@pytest.mark.parametrize("chars", ["{", "}", "{}", "{}[],:"])
def test_escaped_map_braces(chars: str, layers: int, at: int) -> None:
    echoes = ReferenceEchoes({"Alice": _FIRST, "Sam": _SECOND, "Ann": _SECOND})
    pair = f'"Alice": "{_FIRST[:76]}"'
    for text, expected in [
        (f'Got {{{pair}, "Sam": "{_SECOND[:30]}"}} ok', "Got @ ok"),
        (f'{{{pair}, "id": 7}}', '@, "id": 7}'),
        (f'{{"id": 7, {pair}}}', '{"id": 7, @}'),
        (f'{{{pair}, "Sam": [...], "Ann": […]}}', "@ [...], @ […]}"),
    ]:
        escaped = _escape_at(text, layers, at, chars)
        decoded = escaped
        for _ in range(layers):
            decoded = json.loads(f'"{decoded}"')
        assert decoded == text
        assert echoes.clean_text(escaped) == _escape_at(expected, layers, at, chars)


@pytest.mark.parametrize(("layers", "at"), [(1, 1), (2, 1), (2, 2)])
@pytest.mark.parametrize("value", ['{"other": 42}', "{}", "42", "-3.1e2", "true", "false", "null"])
def test_escaped_non_string_value_of_a_known_name_survives(
    value: str, layers: int, at: int
) -> None:
    echoes = ReferenceEchoes({"Alice": _FIRST, "Ann": _SECOND})
    field = f', "Ann": {value}}}'
    text = f'{{"Alice": "{_FIRST[:76]}"{field}'
    for layer in range(1, layers + 1):
        text, field = _nest(text, 1), _nest(field, 1)
        if layer == at:
            # Escape only the first character of the value.
            i = field.index(": ") + 2
            escaped = field[:i] + _units(field[i], "lower") + field[i + 1 :]
            text, field = text[: -len(field)] + escaped, escaped
    decoded = text
    for _ in range(layers):
        decoded = json.loads(f'"{decoded}"')
    assert decoded == f'{{"Alice": "{_FIRST[:76]}", "Ann": {value}}}'
    assert echoes.clean_text(text) == "[REDACTED]" + field


def test_nested_object_after_a_pair_with_escaped_braces_survives() -> None:
    echoes = ReferenceEchoes({"Alias": _FIRST, "Ann": _FIRST})
    literal = json.dumps(json.dumps({"Alias": _FIRST, "Ann": {"other": 42}}))
    brace = _units("{", "lower")
    escaped = literal.replace("{", brace)
    assert echoes.clean_text(escaped) == echoes.clean_text(literal).replace("{", brace)
    assert r"\"Ann\": " + brace + r"\"other\": 42}" in echoes.clean_text(escaped)


def _unicode_wraps(text: str) -> str:
    """Spell escaped line breaks and tabs as Unicode escapes, at any nesting layer."""
    for char, code in (("n", "000a"), ("r", "000D"), ("t", "0009")):
        text = text.replace("\\" + char, "\\u" + code)
    return text


_WRAPPED = {
    "unit": "[12 more\nbytes]",
    "count": "[12\r\n    more\tbytes]",
    "around": "[\n  12 more bytes\n]",
    "dots": "[" + " " * 60 + "... ]",
    "note": "[\n" + " " * 80 + "truncated\n]",
    "lines": "[" + "\n " * 40 + "…" + "\n" * 40 + "]",
}


@pytest.mark.parametrize(("layers", "wrap"), [(0, "j"), (1, "j"), (2, "j"), (1, "u"), (2, "u")])
@pytest.mark.parametrize("marker", _WRAPPED.values(), ids=_WRAPPED.keys())
def test_wrapped_markers_in_a_map(marker: str, layers: int, wrap: str) -> None:
    echoes = ReferenceEchoes(dict.fromkeys(["Alias", "Sam", "Ann"], _FIRST))
    head = json.dumps({"Alias": _FIRST})[:-1] + ', "Sam": '
    text = _nest(f'{head}{marker}, "Ann": […]}}', layers)
    expected = _nest(f"[REDACTED] {marker}, [REDACTED] […]}}", layers)
    if wrap == "u":
        text, expected = _unicode_wraps(text), _unicode_wraps(expected)
    decoded = text
    for _ in range(layers):
        decoded = json.loads(f'"{decoded}"')
    assert decoded == f'{head}{marker}, "Ann": […]}}'
    assert echoes.clean_text(text) == expected


_SUFFIX_NOTES = {
    "lf": "[12 more\nbytes]",
    "crlf": "(12\r\n  more bytes)",
    "tabs": " 12\tmore\n\tbytes ",
    "esc": r"[12 more\nbytes]",
    "uni": r"[12\u000Amore\u0009bytes]",
    "nest": r"[12 more\\u000abytes]",
    "dots": "[" + " " * 60 + "... ]",
    "dotlines": "[\n...\n]",
    "ellipsis": r"[ \u2026 ]",
}
# The same notes with Unicode-escaped brackets, as one or two JSON layers spell them.
_BRACKET_CODES = [
    {ord(c): s + code for c, code in zip("[]()", ("u005b", "u005D", "u0028", "u0029"), strict=True)}
    for s in ("\\", "\\\\")
]
_SUFFIX_NOTES |= {
    f"{name}-u{layer}": note.translate(codes)
    for name, note in _SUFFIX_NOTES.items()
    for layer, codes in enumerate(_BRACKET_CODES, 1)
    if any(char in note for char in "[]()")
}


@pytest.mark.parametrize("marker", _SUFFIX_NOTES.values(), ids=_SUFFIX_NOTES.keys())
def test_wrapped_note_before_a_suffix(marker: str) -> None:
    probe = ReferenceEchoes(dict.fromkeys(["Alias", "Sam", "Ann"], _FIRST))
    assert probe.clean_text(_FIRST[:76] + marker + _FIRST[-32:]) == "[REDACTED]"
    echoes = ReferenceEchoes({"Sam": _RAMP})
    text = _RAMP[:76] + marker + _RAMP[-32:]
    assert echoes.clean_text(text + " then.") == "[REDACTED] then."
    assert echoes.clean_text(json.dumps({"Sam": text, "id": 7})) == '[REDACTED], "id": 7}'
    speech = _RAMP[:76] + "\n12 more\npeople called."
    assert echoes.clean_text(speech) == "[REDACTED]\n12 more\npeople called."


def test_padded_markers_stay_linear() -> None:
    echoes = ReferenceEchoes({"Alice": _FIRST, "Sam": _SECOND})
    pad = " \n" * 50_000
    marker = f"[{pad}...{pad}]"
    text = f'{{"Alice": "{_FIRST[:76]}", ' + ", ".join([f'"Sam": {marker}'] * 10) + "}"
    expected = "[REDACTED] " + ", [REDACTED] ".join([marker] * 10) + "}"
    assert echoes.clean_text(text) == expected
    head = f'{{"Alice": "{_FIRST[:76]}", '
    for rest in ('"Sam": [' + pad, f'"Sam": [{pad}"x"]', f"{_FIRST[:76]}[{pad}" * 10):
        assert _FIRST[:76] not in echoes.clean_text(head + rest)


_DOTTED_NOTES = {
    "dots": "[... 12 more bytes]",
    "glued": "[...12 more bytes]",
    "char": "(… 12 more bytes)",
    "wrap": "[...\n  12 more\nbytes ]",
    "esc": r"\u005b... 12 more bytes\u005D",
    "both": "[... truncated, 12 more bytes ...]",
}


@pytest.mark.parametrize("size", [32, 64, 96])
@pytest.mark.parametrize("marker", _DOTTED_NOTES.values(), ids=_DOTTED_NOTES.keys())
def test_dotted_note_before_a_suffix(marker: str, size: int) -> None:
    for clip in (_FIRST, _RAMP):
        echoes = ReferenceEchoes(dict.fromkeys(["Alias", "Sam"], clip))
        text = clip[:76] + marker + clip[-size:]
        assert echoes.clean_text(text) == "[REDACTED]"
        assert echoes.clean_text(f"Got {text}, then we spoke.") == "Got [REDACTED], then we spoke."
        pair = json.dumps({"Alias": text, "id": 7})
        assert echoes.clean_text(pair) == '[REDACTED], "id": 7}'
    # Separate dots and count notes still end a clip whose suffix follows.
    for marker in ("...", "…", "[12 more bytes]", " [truncated] "):
        assert echoes.clean_text(_RAMP[:76] + marker + _RAMP[-size:]) == "[REDACTED]"
    speech = _RAMP[:76] + "[... 12 more bytes] were sent."
    assert echoes.clean_text(speech) == speech.replace(_RAMP[:76], "[REDACTED]")


@pytest.mark.parametrize("layers", [0, 1, 2])
@pytest.mark.parametrize(
    "value",
    [
        "12 more\nbytes were written.",
        "12 more bytes were written.",
        "[12 more bytes] arrived.",
        "truncated the call early.",
        "omitted nothing.",
    ],
    ids=["wrap", "line", "marked", "verb", "word"],
)
def test_speech_with_a_note_word_survives_a_known_name(value: str, layers: int) -> None:
    echoes = ReferenceEchoes(dict.fromkeys(["Alias", "Sam"], _FIRST))
    text = _nest(json.dumps({"Alias": _FIRST, "Sam": value, "id": 7}), layers)
    expected = _nest(f'[REDACTED], "Sam": {json.dumps(value)}, "id": 7}}', layers)
    assert echoes.clean_text(text) == expected
    for marker in ("12 more\nbytes", "[truncated, 12 more bytes]", "(12 more\nbytes)"):
        text = _nest(json.dumps({"Alias": _FIRST, "Sam": marker, "id": 7}), layers)
        assert echoes.clean_text(text) == _nest('[REDACTED], "id": 7}', layers)
