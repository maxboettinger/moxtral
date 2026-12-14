import hashlib
import json
from dataclasses import FrozenInstanceError
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

import pytest

from moxtral.dedupe import request_fingerprint
from moxtral.errors import InputError
from moxtral.models import (
    DEFAULT_TRANSCRIPTION_MODEL,
    ApiResult,
    Confidence,
    InputSource,
    OcrRequest,
    OcrSourceKind,
    Operation,
    OutputFormat,
    SavedResult,
    SourceKind,
    TableFormat,
    TimestampGranularity,
    TranscriptionRequest,
    compact_schema,
    model_family,
    ocr_request_factory,
    ocr_request_metadata,
    transcription_request_factory,
    transcription_request_metadata,
)


@pytest.fixture
def source() -> InputSource:
    return InputSource(
        kind=SourceKind.FILE,
        value="/tmp/input.bin",
        filename="input.bin",
        path=Path("/tmp/input.bin"),
    )


def test_enum_values_are_stable() -> None:
    assert [kind.value for kind in SourceKind] == ["file", "url"]
    assert [kind.value for kind in OcrSourceKind] == ["document", "image"]
    assert [operation.value for operation in Operation] == ["ocr", "transcription"]
    assert [output.value for output in OutputFormat] == ["md", "json", "both"]


def test_request_dataclasses_are_frozen_and_slotted(source: InputSource) -> None:
    ocr = OcrRequest(source=source, model="ocr")
    transcription = TranscriptionRequest(source=source, model="audio")

    for request, field in (
        (source, "filename"),
        (ocr, "model"),
        (transcription, "model"),
    ):
        assert not hasattr(request, "__dict__")
        with pytest.raises(FrozenInstanceError):
            setattr(request, field, "changed")


def test_api_result_is_frozen_and_slotted(source: InputSource) -> None:
    result = ApiResult(
        operation=Operation.OCR,
        source=source,
        request_metadata={"model": "ocr"},
        response={"pages": []},
        created_at=datetime(2026, 7, 2, tzinfo=UTC),
    )

    assert result.operation is Operation.OCR
    assert result.request_metadata == {"model": "ocr"}
    assert result.response == {"pages": []}
    assert not hasattr(result, "__dict__")
    field = "operation"
    with pytest.raises(FrozenInstanceError):
        setattr(result, field, Operation.TRANSCRIPTION)


def test_saved_result_is_frozen_and_slotted(tmp_path: Path) -> None:
    markdown = tmp_path / "result.md"
    json = tmp_path / "result.json"
    saved = SavedResult(markdown=markdown, json=json)

    assert saved.markdown == markdown
    assert saved.json == json
    assert not hasattr(saved, "__dict__")
    field = "markdown"
    with pytest.raises(FrozenInstanceError):
        setattr(saved, field, None)


def test_api_result_requires_aware_creation_time(source: InputSource) -> None:
    with pytest.raises(ValueError, match=r"created_at.*timezone-aware"):
        ApiResult(
            operation=Operation.OCR,
            source=source,
            request_metadata={},
            response={},
            created_at=datetime(2026, 7, 2),
        )


def test_ocr_builder_populates_all_options(source: InputSource) -> None:
    request = ocr_request_factory(
        model="mistral-ocr-latest",
        pages=" 0, 2-4 ",
        table_format="markdown",
        extract_header=True,
        extract_footer=True,
        include_images=True,
        image_limit=10,
        image_min_size=32,
        include_blocks=True,
        confidence="word",
        timeout_seconds=30,
    )(source)

    assert request == OcrRequest(
        source=source,
        model="mistral-ocr-latest",
        pages="0,2-4",
        table_format="markdown",
        extract_header=True,
        extract_footer=True,
        include_images=True,
        image_limit=10,
        image_min_size=32,
        include_blocks=True,
        confidence="word",
        timeout_ms=30_000,
    )


@pytest.mark.parametrize(
    "pages",
    ["", "0,", ",0", "0,,2", "-1", "1--2", "4-2", "one", "1-2-3"],
)
def test_invalid_page_syntax_is_rejected(
    pages: str,
) -> None:
    with pytest.raises(InputError, match="--pages"):
        ocr_request_factory(model="ocr", pages=pages)


@pytest.mark.parametrize("pages", ["0", "0,2,4", "0-0", "1-3", " 0 , 2-4 "])
def test_valid_page_syntax_is_normalized(
    source: InputSource,
    pages: str,
) -> None:
    request = ocr_request_factory(model="ocr", pages=pages)(source)

    assert request.pages == ",".join(part.strip() for part in pages.strip().split(","))


@pytest.mark.parametrize(
    "pages",
    [
        "9" * 5000,
        f"1-{'9' * 5000}",
    ],
    ids=["single", "range"],
)
def test_huge_page_numbers_are_translated_to_input_error(
    pages: str,
) -> None:
    with pytest.raises(InputError, match=r"--pages"):
        ocr_request_factory(model="ocr", pages=pages)


@pytest.mark.parametrize("model", ["", " ", "\t\n"])
def test_blank_ocr_model_is_rejected(model: str) -> None:
    with pytest.raises(InputError, match="--model"):
        ocr_request_factory(model=model)


@pytest.mark.parametrize("name", ["table_format", "confidence"])
def test_ocr_choice_values_are_checked_at_runtime(
    name: str,
) -> None:
    if name == "table_format":
        with pytest.raises(InputError, match="--table-format"):
            ocr_request_factory(
                model="ocr",
                table_format=cast(TableFormat, "csv"),
            )
    else:
        with pytest.raises(InputError, match="--confidence"):
            ocr_request_factory(
                model="ocr",
                confidence=cast(Confidence, "line"),
            )


def test_block_confidence_turns_blocks_on(source: InputSource) -> None:
    implied = ocr_request_factory(model="ocr", confidence="block")(source)
    explicit = ocr_request_factory(model="ocr", confidence="block", include_blocks=True)(source)

    assert implied.confidence == "block"
    assert implied.include_blocks is True
    assert implied == explicit
    assert request_fingerprint(ocr_request_metadata(implied)) == request_fingerprint(
        ocr_request_metadata(explicit)
    )


@pytest.mark.parametrize("confidence", [None, "page", "word"])
def test_other_confidence_values_leave_blocks_off(
    source: InputSource,
    confidence: Confidence | None,
) -> None:
    request = ocr_request_factory(model="ocr", confidence=confidence)(source)

    assert request.include_blocks is False


@pytest.mark.parametrize(
    ("name", "value"),
    [("image_limit", -1), ("image_min_size", -1)],
)
def test_image_controls_must_be_nonnegative(
    name: str,
    value: int,
) -> None:
    with pytest.raises(InputError, match=f"--{name.replace('_', '-')}"):
        if name == "image_limit":
            ocr_request_factory(
                model="ocr",
                include_images=True,
                image_limit=value,
            )
        else:
            ocr_request_factory(
                model="ocr",
                include_images=True,
                image_min_size=value,
            )


@pytest.mark.parametrize("name", ["image_limit", "image_min_size"])
def test_image_controls_require_including_images(
    name: str,
) -> None:
    with pytest.raises(InputError, match="require --include-images or --image-schema"):
        if name == "image_limit":
            ocr_request_factory(model="ocr", image_limit=1)
        else:
            ocr_request_factory(model="ocr", image_min_size=1)


@pytest.mark.parametrize("timeout", [0, -1, float("nan"), float("inf")])
def test_ocr_timeout_must_be_positive_and_finite(
    timeout: float,
) -> None:
    with pytest.raises(InputError, match="--timeout"):
        ocr_request_factory(model="ocr", timeout_seconds=timeout)


def test_sub_millisecond_timeout_rounds_up_to_positive_millisecond(
    source: InputSource,
) -> None:
    request = ocr_request_factory(
        model="ocr",
        timeout_seconds=0.0001,
    )(source)

    assert request.timeout_ms == 1


def test_ocr_timeout_too_large_for_milliseconds_is_rejected() -> None:
    with pytest.raises(InputError, match=r"--timeout.*too large"):
        ocr_request_factory(
            model="ocr",
            timeout_seconds=1e306,
        )


def test_transcription_builder_populates_and_deduplicates_timestamps(
    source: InputSource,
) -> None:
    request = transcription_request_factory(
        model="voxtral-mini-latest",
        temperature=0.25,
        diarize=True,
        context_bias=("Mistral", "Codestral"),
        timestamps=("word", "segment", "word"),
        timeout_seconds=15,
    )(source)

    assert request == TranscriptionRequest(
        source=source,
        model="voxtral-mini-latest",
        temperature=0.25,
        diarize=True,
        context_bias=("Mistral", "Codestral"),
        timestamps=("word", "segment"),
        timeout_ms=15_000,
    )


@pytest.mark.parametrize("model", ["", " ", "\t\n"])
def test_blank_transcription_model_is_rejected(
    model: str,
) -> None:
    with pytest.raises(InputError, match="--model"):
        transcription_request_factory(model=model)


@pytest.mark.parametrize("language", ["", " ", "\t\n"])
def test_blank_language_is_rejected(
    language: str,
) -> None:
    with pytest.raises(InputError, match="--language"):
        transcription_request_factory(model="audio", language=language)


def test_v2_language_with_timestamps_rejected() -> None:
    with pytest.raises(InputError, match="Voxtral 2") as info:
        transcription_request_factory(
            model="voxtral-mini-latest",
            language="en",
            timestamps=("segment",),
        )
    assert str(info.value) == (
        "--language cannot be combined with --timestamps on Voxtral 2 models."
    )


def test_v3_word_timestamps_rejected() -> None:
    with pytest.raises(InputError, match="segment") as info:
        transcription_request_factory(
            model="voxtral-small-transcribe-3",
            timestamps=("word",),
        )
    assert str(info.value) == (
        "--timestamps word is not supported by Voxtral 3 models; use segment."
    )


def test_v3_word_with_segment_also_rejected() -> None:
    with pytest.raises(InputError, match="segment"):
        transcription_request_factory(
            model="voxtral-mini-transcribe-3",
            timestamps=("segment", "word"),
        )


def test_v3_language_with_segment_allowed(source: InputSource) -> None:
    request = transcription_request_factory(
        model="voxtral-small-transcribe-3",
        language="de",
        timestamps=("segment",),
    )(source)
    assert request.language == "de"
    assert request.timestamps == ("segment",)


def test_unknown_model_has_no_family_rules(source: InputSource) -> None:
    request = transcription_request_factory(
        model="my-finetune",
        language="de",
        timestamps=("word",),
        diarize=True,
    )(source)
    assert request.language == "de"
    assert request.timestamps == ("word",)
    assert request.diarize is True


def test_v3_diarize_adds_segment_once(source: InputSource) -> None:
    added = transcription_request_factory(model="voxtral-small-transcribe-3", diarize=True)(source)
    assert added.timestamps == ("segment",)
    present = transcription_request_factory(
        model="voxtral-small-transcribe-3",
        diarize=True,
        timestamps=("segment",),
    )(source)
    assert present.timestamps == ("segment",)


def test_v2_diarize_does_not_add_segment(source: InputSource) -> None:
    request = transcription_request_factory(model="voxtral-mini-latest", diarize=True)(source)
    assert request.timestamps == ()


def test_request_metadata_reflects_auto_added_segment(source: InputSource) -> None:
    request = transcription_request_factory(model="voxtral-mini-transcribe-3", diarize=True)(source)
    assert transcription_request_metadata(request)["timestamps"] == ["segment"]


@pytest.mark.parametrize(
    ("model", "family"),
    [
        ("voxtral-small-transcribe-3", "v3"),
        ("voxtral-mini-transcribe-3", "v3"),
        ("voxtral-mini-transcribe-3-0", "v3"),
        ("voxtral-mini-transcribe-latest", "v3"),
        ("voxtral-small-transcribe-latest", "v3"),
        ("voxtral-mini-transcribe-realtime-3", "v3"),
        ("voxtral-mini-latest", "v2"),
        ("voxtral-mini-2602", "v2"),
        ("voxtral-mini-2507", "v2"),
        ("voxtral-mini-transcribe-2507", "v2"),
        ("voxtral-small-latest", "v2"),
        ("voxtral-small-2507", "v2"),
        ("voxtral-mini-transcribe-realtime-2602", "v2"),
        ("voxtral-mini-2602-x", "v2"),
        ("voxtral-mini-latest-x", "unknown"),
        ("my-finetune", "unknown"),
        ("audio", "unknown"),
    ],
)
def test_model_family(model: str, family: str) -> None:
    assert model_family(model) == family


def test_default_transcription_model() -> None:
    assert DEFAULT_TRANSCRIPTION_MODEL == "voxtral-mini-transcribe-3"


@pytest.mark.parametrize("temperature", [float("nan"), float("inf"), -float("inf")])
def test_temperature_must_be_finite(
    temperature: float,
) -> None:
    with pytest.raises(InputError, match="--temperature"):
        transcription_request_factory(
            model="audio",
            temperature=temperature,
        )


def test_temperature_has_no_undocumented_range(source: InputSource) -> None:
    request = transcription_request_factory(
        model="audio",
        temperature=-100.5,
    )(source)

    assert request.temperature == -100.5


@pytest.mark.parametrize(
    "model",
    ["voxtral-mini-latest", "voxtral-mini-2602", "voxtral-mini-transcribe-26-02"],
)
def test_voxtral_2_context_bias_accepts_at_most_100_values(source: InputSource, model: str) -> None:
    accepted = tuple(f"value-{index}" for index in range(100))
    assert (
        transcription_request_factory(
            model=model,
            context_bias=accepted,
        )(source).context_bias
        == accepted
    )

    with pytest.raises(InputError, match=r"--context-bias.*100.*Voxtral 2"):
        transcription_request_factory(
            model=model,
            context_bias=(*accepted, "one-too-many"),
        )


@pytest.mark.parametrize(
    "model", ["voxtral-mini-transcribe-3", "voxtral-small-transcribe-3", "custom-voxtral"]
)
def test_other_models_accept_101_context_bias_values(source: InputSource, model: str) -> None:
    entries = tuple(f"value-{index}" for index in range(101))

    request = transcription_request_factory(model=model, context_bias=entries)(source)

    assert request.context_bias == entries
    with pytest.raises(InputError, match=r"--context-bias.*must not be blank"):
        transcription_request_factory(model=model, context_bias=(*entries, " "))


def test_context_bias_rejects_blank_values() -> None:
    with pytest.raises(InputError, match="--context-bias"):
        transcription_request_factory(
            model="audio",
            context_bias=("valid", " "),
        )


def test_context_bias_preserves_values_and_order(source: InputSource) -> None:
    values = (" first ", "second", "first")

    request = transcription_request_factory(
        model="audio",
        context_bias=values,
    )(source)

    assert request.context_bias == values


def test_timestamp_values_are_checked_at_runtime() -> None:
    with pytest.raises(InputError, match="--timestamps"):
        transcription_request_factory(
            model="audio",
            timestamps=(cast(TimestampGranularity, "sentence"),),
        )


@pytest.mark.parametrize("timeout", [0, -1, float("nan"), float("inf")])
def test_transcription_timeout_must_be_positive_and_finite(
    timeout: float,
) -> None:
    with pytest.raises(InputError, match="--timeout"):
        transcription_request_factory(
            model="audio",
            timeout_seconds=timeout,
        )


def test_transcription_timeout_too_large_for_milliseconds_is_rejected() -> None:
    with pytest.raises(InputError, match=r"--timeout.*too large"):
        transcription_request_factory(
            model="audio",
            timeout_seconds=1e306,
        )


def test_ocr_request_metadata_mirrors_request(source: InputSource) -> None:
    request = ocr_request_factory(
        model="mistral-ocr-latest",
        pages="0,2-4",
        table_format="html",
        extract_header=True,
        include_images=True,
        image_limit=3,
        confidence="word",
        timeout_seconds=10,
    )(source)
    assert ocr_request_metadata(request) == {
        "model": "mistral-ocr-latest",
        "pages": "0,2-4",
        "table_format": "html",
        "extract_header": True,
        "extract_footer": False,
        "include_images": True,
        "image_limit": 3,
        "image_min_size": None,
        "include_blocks": False,
        "confidence": "word",
        "retries": 3,
        "timeout_ms": 10_000,
    }


def test_transcription_request_metadata_mirrors_request(source: InputSource) -> None:
    request = transcription_request_factory(
        model="voxtral-mini-latest",
        temperature=0.2,
        diarize=True,
        context_bias=("Mistral",),
        timestamps=("segment",),
        timeout_seconds=10,
    )(source)
    assert transcription_request_metadata(request) == {
        "model": "voxtral-mini-latest",
        "language": None,
        "temperature": 0.2,
        "diarize": True,
        "context_bias": ["Mistral"],
        "timestamps": ["segment"],
        "retries": 3,
        "timeout_ms": 10_000,
    }


@pytest.mark.parametrize("retries", [-1, True, 2.0])
def test_invalid_retries_are_rejected(retries: object) -> None:
    with pytest.raises(InputError, match="--retries"):
        ocr_request_factory(
            model="m",
            retries=retries,  # ty: ignore[invalid-argument-type]  # invalid value on purpose
        )
    with pytest.raises(InputError, match="--retries"):
        transcription_request_factory(
            model="m",
            retries=retries,  # ty: ignore[invalid-argument-type]  # invalid value on purpose
        )


def test_request_metadata_includes_retries(source: InputSource) -> None:
    ocr = ocr_request_factory(model="m", retries=0)(source)
    transcription = transcription_request_factory(model="m", retries=5)(source)

    assert ocr_request_metadata(ocr)["retries"] == 0
    assert transcription_request_metadata(transcription)["retries"] == 5


_SCHEMA = '{"type": "object", "properties": {"b": {"type": "string"}, "a": {"type": "number"}}}'


def test_compact_schema_removes_whitespace_and_keeps_key_order_and_text() -> None:
    text = '{\n  "type": "object",\n  "z": 1,\n  "a": [null, 1.5, "Größe"]\n}\n'

    assert compact_schema("--document-schema", text) == (
        '{"type":"object","z":1,"a":[null,1.5,"Größe"]}'
    )


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ('{"type": "object",\n  "private-text" 1}', r"not valid JSON \(line 2, column 18\)"),
        ("", r"not valid JSON \(line 1, column 1\)"),
        ('{"type": "object", "maximum": NaN}', "NaN"),
        ('{"type": "object", "maximum": -Infinity}', "Infinity"),
        ('{"type": "object", "maximum": 1e400}', "strict JSON does not allow"),
        pytest.param(
            '{"type": "object", "maximum": ' + "9" * 5000 + "}",
            "strict JSON does not allow",
            id="huge-integer",
        ),
        ('{"type": "object", "title": "\\ud800"}', "strict JSON does not allow"),
        # pytest puts the id into an environment variable, which Windows limits to 32,767 characters.
        pytest.param(
            '{"type": "object", "a": ' + "[" * 100_000 + "]" * 100_000 + "}",
            "nested too deeply",
            id="deep-nesting",
        ),
        ('[{"type": "object"}]', '"type": "object" at the top level'),
        ('"private-text"', '"type": "object" at the top level'),
        ('{"invoice": "private-text"}', '"type": "object" at the top level'),
        ('{"type": ["object", "null"]}', '"type": "object" at the top level'),
        ('{"type": "json_schema"}', "bare JSON Schema"),
        ('{"type": "text", "json_schema": null}', "bare JSON Schema"),
        ('{"json_schema": {"name": "private-text", "schema": {}}}', "bare JSON Schema"),
    ],
)
def test_compact_schema_names_the_option_and_never_the_content(text: str, message: str) -> None:
    with pytest.raises(InputError, match=message) as raised:
        compact_schema("--image-schema", text)

    assert str(raised.value).startswith("--image-schema ")
    assert "private-text" not in str(raised.value)


def test_compact_schema_accepts_an_object_schema_with_a_json_schema_key() -> None:
    schema = '{"type":"object","json_schema":{"name":"x"}}'

    assert compact_schema("--document-schema", schema) == schema


def test_document_prompt_is_kept_as_given_and_needs_a_schema(source: InputSource) -> None:
    prompt = "  Amounts are in EUR.\n"

    request = ocr_request_factory(model="ocr", document_schema=_SCHEMA, document_prompt=prompt)(
        source
    )

    assert request.document_prompt == prompt
    with pytest.raises(InputError, match="--document-prompt requires --document-schema"):
        ocr_request_factory(model="ocr", document_prompt=prompt)
    with pytest.raises(InputError, match="--document-prompt requires --document-schema"):
        ocr_request_factory(model="ocr", document_prompt=prompt, image_schema=_SCHEMA)


@pytest.mark.parametrize(
    ("prompt", "message"), [("", "blank"), (" \n", "blank"), ("caf\udce9", "valid Unicode")]
)
def test_unusable_document_prompt_is_rejected(prompt: str, message: str) -> None:
    with pytest.raises(InputError, match=f"--document-prompt must .*{message}"):
        ocr_request_factory(model="ocr", document_schema=_SCHEMA, document_prompt=prompt)


def test_image_schema_allows_image_controls_without_image_data(source: InputSource) -> None:
    request = ocr_request_factory(
        model="ocr", image_schema=_SCHEMA, image_limit=2, image_min_size=200
    )(source)

    assert request.include_images is False
    assert (request.image_limit, request.image_min_size) == (2, 200)
    with pytest.raises(InputError, match="require --include-images or --image-schema"):
        ocr_request_factory(model="ocr", document_schema=_SCHEMA, image_limit=2)


def test_annotation_metadata_holds_digests_only_for_the_options_in_use(
    source: InputSource,
) -> None:
    def metadata(**options: str) -> dict[str, object]:
        return dict(ocr_request_metadata(ocr_request_factory(model="ocr", **options)(source)))  # ty: ignore[invalid-argument-type]

    def digest(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    plain = metadata()
    schema = digest(json.dumps(json.loads(_SCHEMA), separators=(",", ":")))

    assert "document_annotation" not in plain
    assert "image_annotation" not in plain
    assert metadata(document_schema=_SCHEMA) == {
        **plain,
        "document_annotation": {"schema_sha256": schema, "prompt_sha256": None},
    }
    assert metadata(document_schema=_SCHEMA, document_prompt="Größe ") == {
        **plain,
        "document_annotation": {"schema_sha256": schema, "prompt_sha256": digest("Größe ")},
    }
    assert metadata(image_schema=_SCHEMA) == {
        **plain,
        "image_annotation": {"schema_sha256": schema},
    }


def test_fingerprint_follows_schemas_prompt_and_key_order_but_not_whitespace(
    source: InputSource,
) -> None:
    def fingerprint(**options: str) -> str:
        request = ocr_request_factory(model="ocr", **options)(source)  # ty: ignore[invalid-argument-type]
        return request_fingerprint(ocr_request_metadata(request))

    reordered = json.dumps(dict(reversed(list(json.loads(_SCHEMA).items()))))
    distinct = [
        fingerprint(),
        fingerprint(document_schema=_SCHEMA),
        fingerprint(document_schema=reordered),
        fingerprint(document_schema=_SCHEMA, document_prompt="one"),
        fingerprint(document_schema=_SCHEMA, document_prompt="two"),
        fingerprint(image_schema=_SCHEMA),
        fingerprint(image_schema=reordered),
        fingerprint(document_schema=_SCHEMA, image_schema=_SCHEMA),
    ]

    assert len(set(distinct)) == len(distinct)
    assert fingerprint(document_schema=json.dumps(json.loads(_SCHEMA), indent=4)) == distinct[1]
    assert fingerprint(image_schema=json.dumps(json.loads(_SCHEMA), indent=4)) == distinct[5]
