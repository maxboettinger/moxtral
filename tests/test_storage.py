import errno
import json
import os
from dataclasses import replace
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import pytest

from moxtral import storage
from moxtral.errors import PersistenceError
from moxtral.formatters import format_transcription_markdown
from moxtral.models import (
    ApiResult,
    InputSource,
    JSONMapping,
    Operation,
    OutputFormat,
    SavedResult,
    SourceKind,
)
from moxtral.storage import ResultStore, read_saved


def fixed_clock() -> datetime:
    return datetime(2026, 7, 2, 12, 34, 56, 123456, tzinfo=UTC)


def make_result(
    operation: Operation = Operation.OCR,
    *,
    response: JSONMapping | None = None,
    filename: str = "input.pdf",
) -> ApiResult:
    return ApiResult(
        operation=operation,
        source=InputSource(
            kind=SourceKind.FILE,
            value=f"/tmp/{filename}",
            filename=filename,
            path=Path("/tmp") / filename,
        ),
        request_metadata={"model": "model-v1"},
        response=(
            response if response is not None else {"pages": [{"index": 0, "markdown": "Héllo 👋"}]}
        ),
        created_at=datetime(2026, 7, 2, tzinfo=UTC),
    )


def test_default_directories_and_clock_called_once(tmp_path: Path) -> None:
    calls = 0

    def clock() -> datetime:
        nonlocal calls
        calls += 1
        return fixed_clock()

    store = ResultStore(clock=clock, version=lambda: "test-version")

    ocr_saved = store.save(make_result(), "ocr", OutputFormat.MD)
    transcription_saved = store.save(
        make_result(Operation.TRANSCRIPTION, response={"text": "audio"}),
        "audio",
        OutputFormat.MD,
    )

    base = tmp_path / ".moxtral"
    assert ocr_saved.markdown == (base / "ocr/20260702T123456.123456Z-input.pdf.md")
    assert transcription_saved.markdown == (
        base / "transcriptions/20260702T123456.123456Z-input.pdf.md"
    )
    assert calls == 2
    if os.name == "posix":
        for directory in (
            store.base_dir,
            store.base_dir / "ocr",
            store.base_dir / "transcriptions",
        ):
            assert directory.stat().st_mode & 0o777 == 0o700


@pytest.mark.skipif(os.name != "posix", reason="POSIX directory modes")
def test_save_repairs_only_the_default_base(tmp_path: Path) -> None:
    tmp_path.chmod(0o751)
    base = tmp_path / ".moxtral"
    base.mkdir()
    base.chmod(0o755)
    (base / "ocr").mkdir()
    shared = tmp_path / "other" / ".moxtral"
    shared.mkdir(parents=True)
    shared.chmod(0o775)

    ResultStore().save(make_result(), "ocr", OutputFormat.MD)
    ResultStore(shared).save(make_result(), "ocr", OutputFormat.MD)
    ResultStore().save(make_result(), "ocr", OutputFormat.MD, output_dir=shared)

    assert base.stat().st_mode & 0o777 == 0o700
    assert tmp_path.stat().st_mode & 0o777 == 0o751
    assert shared.stat().st_mode & 0o777 == 0o775


@pytest.mark.skipif(os.name != "posix", reason="POSIX directory modes")
def test_save_survives_failed_permission_repair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base = tmp_path / ".moxtral"
    base.mkdir()
    base.chmod(0o755)
    original_chmod = Path.chmod
    attempts = []

    def deny_repair(path: Path, mode: int) -> None:
        if path == base:
            attempts.append(mode)
            raise PermissionError("cannot change the directory mode")
        original_chmod(path, mode)

    monkeypatch.setattr(Path, "chmod", deny_repair)
    saved = ResultStore().save(make_result(), "paid", OutputFormat.BOTH)

    assert attempts == [0o700]
    assert saved.markdown is not None and saved.markdown.read_text(encoding="utf-8") == "paid"
    assert saved.json is not None and saved.json.is_file()


def test_non_utc_clock_is_normalized_in_filename(tmp_path: Path) -> None:
    def non_utc_clock() -> datetime:
        return datetime(
            2026,
            7,
            2,
            23,
            34,
            56,
            123456,
            tzinfo=timezone(timedelta(hours=-7)),
        )

    store = ResultStore(clock=non_utc_clock, version=lambda: "v")

    saved = store.save(
        make_result(),
        "markdown",
        OutputFormat.MD,
        tmp_path,
    )

    assert saved.markdown == tmp_path / "20260703T063456.123456Z-input.pdf.md"


def test_unicode_sanitized_filename_is_preserved_in_names_and_content(
    tmp_path: Path,
) -> None:
    filename = "über 文.pdf"
    store = ResultStore(clock=fixed_clock, version=lambda: "v")

    saved = store.save(
        make_result(filename=filename),
        "Grüße 文\n",
        OutputFormat.BOTH,
        tmp_path,
    )

    assert saved.markdown == tmp_path / f"20260702T123456.123456Z-{filename}.md"
    assert saved.json == tmp_path / f"20260702T123456.123456Z-{filename}.json"
    assert saved.markdown is not None
    assert saved.markdown.read_text(encoding="utf-8") == "Grüße 文\n"
    assert saved.json is not None
    envelope = json.loads(saved.json.read_text(encoding="utf-8"))
    assert envelope["source"]["filename"] == filename


@pytest.mark.parametrize(
    ("output_format", "markdown_exists", "json_exists"),
    [
        (OutputFormat.MD, True, False),
        (OutputFormat.JSON, False, True),
        (OutputFormat.BOTH, True, True),
    ],
)
def test_save_honors_format_and_exact_custom_directory(
    tmp_path: Path,
    output_format: OutputFormat,
    markdown_exists: bool,
    json_exists: bool,
) -> None:
    output_dir = tmp_path / "exact"
    store = ResultStore(
        base_dir=tmp_path / "ignored",
        clock=fixed_clock,
        version=lambda: "test-version",
    )

    saved = store.save(make_result(), "Grüße 👋\n", output_format, output_dir)

    assert (saved.markdown is not None) is markdown_exists
    assert (saved.json is not None) is json_exists
    if saved.markdown is not None:
        assert saved.markdown.parent == output_dir
        assert saved.markdown.read_text(encoding="utf-8") == "Grüße 👋\n"
        if os.name == "posix":
            assert saved.markdown.stat().st_mode & 0o777 == 0o600
    if saved.json is not None:
        assert saved.json.parent == output_dir
        envelope = json.loads(saved.json.read_text(encoding="utf-8"))
        assert envelope["schema_version"] == 1
        assert envelope["cli_version"] == "test-version"
        assert envelope["response"]["pages"][0]["markdown"] == "Héllo 👋"
        assert saved.json.read_bytes().endswith(b"\n")
        if os.name == "posix":
            assert saved.json.stat().st_mode & 0o777 == 0o600


def test_saved_json_escapes_del_and_c1_without_changing_values(tmp_path: Path) -> None:
    controls = "".join(chr(code) for code in range(0x7F, 0xA0))
    response = {"text": controls, "escaped": "\\\x9b31m", "unicode": "é中"}

    saved = ResultStore(tmp_path).save(make_result(response=response), "", OutputFormat.JSON)

    assert saved.json is not None
    document = saved.json.read_text(encoding="utf-8")
    assert not set(controls).intersection(document)
    assert "é中" in document
    assert json.loads(document)["response"] == response


def test_save_works_when_fchmod_is_unavailable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delattr(storage.os, "fchmod", raising=False)
    store = ResultStore(clock=fixed_clock, version=lambda: "v")

    saved = store.save(make_result(), "markdown", OutputFormat.MD, tmp_path)

    assert saved.markdown is not None
    assert saved.markdown.read_text(encoding="utf-8") == "markdown"
    if os.name == "posix":
        assert saved.markdown.stat().st_mode & 0o777 == 0o600


def test_private_mode_skips_fchmod_on_non_posix_platform(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "temporary"
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)

    def unexpected_fchmod(fd: int, mode: int) -> None:
        del fd, mode
        raise AssertionError("fchmod must not be called on non-POSIX systems")

    monkeypatch.setattr(storage.os, "fchmod", unexpected_fchmod, raising=False)
    monkeypatch.setattr(storage.os, "name", "nt")
    try:
        storage._set_private_mode(
            fd,
            path,
        )
    finally:
        os.close(fd)


def test_long_ascii_filename_and_collision_suffix_fit_name_max(
    tmp_path: Path,
) -> None:
    filename = f"{'a' * 230}.pdf"
    store = ResultStore(clock=fixed_clock, version=lambda: "v")

    first = store.save(
        make_result(filename=filename),
        "first",
        OutputFormat.BOTH,
        tmp_path,
    )
    second = store.save(
        make_result(filename=filename),
        "second",
        OutputFormat.BOTH,
        tmp_path,
    )

    for saved in (first, second):
        assert saved.markdown is not None
        assert saved.json is not None
        assert len(saved.markdown.name.encode("utf-8")) <= 255
        assert len(saved.json.name.encode("utf-8")) <= 255
        assert saved.markdown.name.removesuffix(".md").endswith(".pdf")
        assert saved.json.name.removesuffix(".json").endswith(".pdf")
    assert second.markdown is not None
    assert "Z-1-" in second.markdown.name


def test_long_multibyte_filename_is_truncated_on_codepoint_boundary(
    tmp_path: Path,
) -> None:
    filename = f"{'文' * 100}.pdf"
    store = ResultStore(clock=fixed_clock, version=lambda: "v")

    saved = store.save(
        make_result(filename=filename),
        "unicode",
        OutputFormat.BOTH,
        tmp_path,
    )

    assert saved.markdown is not None
    assert saved.json is not None
    assert len(saved.markdown.name.encode("utf-8")) <= 255
    assert len(saved.json.name.encode("utf-8")) <= 255
    assert saved.markdown.name.removesuffix(".md").endswith(".pdf")
    assert saved.json.name.removesuffix(".json").endswith(".pdf")
    assert "文" in saved.markdown.name


def test_collision_suffixes_cover_the_entire_requested_set(tmp_path: Path) -> None:
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    first_json = output_dir / "20260702T123456.123456Z-input.pdf.json"
    first_json.write_text("preexisting", encoding="utf-8")
    store = ResultStore(clock=fixed_clock, version=lambda: "v")

    saved = store.save(make_result(), "markdown", OutputFormat.BOTH, output_dir)

    assert saved.markdown == (output_dir / "20260702T123456.123456Z-1-input.pdf.md")
    assert saved.json == output_dir / "20260702T123456.123456Z-1-input.pdf.json"
    assert first_json.read_text(encoding="utf-8") == "preexisting"
    assert not (output_dir / "20260702T123456.123456Z-input.pdf.md").exists()


def test_link_failure_is_translated_and_leaves_no_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def failing_link(source: str, destination: str) -> None:
        raise OSError("simulated link failure")

    monkeypatch.setattr(storage.os, "link", failing_link)
    store = ResultStore(base_dir=tmp_path)

    with pytest.raises(PersistenceError, match="Could not save result"):
        store.save(make_result(), "# md\n", OutputFormat.BOTH)

    assert not any(path.is_file() for path in tmp_path.rglob("*"))


def test_write_failure_is_translated_and_temp_is_removed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def failing_fsync(fd: int) -> None:
        raise OSError("simulated disk full")

    monkeypatch.setattr(storage.os, "fsync", failing_fsync)
    store = ResultStore(base_dir=tmp_path)

    with pytest.raises(PersistenceError, match="Could not save result"):
        store.save(make_result(), "# md\n", OutputFormat.MD)

    assert not any(path.is_file() for path in tmp_path.rglob("*"))


def test_race_on_first_name_falls_back_to_suffix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_link = os.link
    calls = {"count": 0}

    def racing_link(source: str, destination: str) -> None:
        calls["count"] += 1
        if calls["count"] == 1:
            # Another process claims the destination between candidate
            # generation and our link.
            Path(destination).write_text("winner", encoding="utf-8")
        real_link(source, destination)

    monkeypatch.setattr(storage.os, "link", racing_link)
    store = ResultStore(base_dir=tmp_path)

    saved = store.save(make_result(), "# md\n", OutputFormat.MD)

    assert saved.markdown is not None
    assert "-1-" in saved.markdown.name
    assert saved.markdown.read_text(encoding="utf-8") == "# md\n"


def test_serialization_failure_occurs_before_any_file_is_published(
    tmp_path: Path,
) -> None:
    output_dir = tmp_path / "output"
    result = make_result(response={"value": float("nan")})
    store = ResultStore(clock=fixed_clock, version=lambda: "v")

    with pytest.raises(PersistenceError, match="JSON"):
        store.save(result, "markdown", OutputFormat.BOTH, output_dir)

    assert not output_dir.exists() or list(output_dir.iterdir()) == []


def test_markdown_only_does_not_require_json_serialization(tmp_path: Path) -> None:
    output_dir = tmp_path / "output"
    result = make_result(response={"value": float("nan")})
    store = ResultStore(clock=fixed_clock, version=lambda: "v")

    saved = store.save(result, "markdown", OutputFormat.MD, output_dir)

    assert saved.markdown is not None
    assert saved.markdown.read_text(encoding="utf-8") == "markdown"
    assert saved.json is None


def test_naive_clock_is_rejected_without_writing(tmp_path: Path) -> None:
    output_dir = tmp_path / "output"

    def naive_clock() -> datetime:
        return datetime(2026, 7, 2)

    store = ResultStore(clock=naive_clock, version=lambda: "v")

    with pytest.raises(PersistenceError, match="timezone-aware"):
        store.save(make_result(), "markdown", OutputFormat.MD, output_dir)

    assert not output_dir.exists()


def test_existing_file_is_never_overwritten(tmp_path: Path) -> None:
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    original = output_dir / "20260702T123456.123456Z-input.pdf.md"
    original.write_text("original", encoding="utf-8")
    store = ResultStore(clock=fixed_clock, version=lambda: "v")

    saved = store.save(make_result(), "new", OutputFormat.MD, output_dir)

    assert original.read_text(encoding="utf-8") == "original"
    assert saved.markdown == output_dir / "20260702T123456.123456Z-1-input.pdf.md"
    assert saved.markdown is not None
    assert saved.markdown.read_text(encoding="utf-8") == "new"


@pytest.mark.skipif(os.name != "posix", reason="POSIX directory modes")
@pytest.mark.parametrize("spelling", ["absolute", "relative", "symlink"])
def test_save_to_the_default_base_itself_creates_it_privately(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, spelling: str
) -> None:
    base = tmp_path / ".moxtral"
    monkeypatch.chdir(tmp_path)
    (tmp_path / "link").symlink_to(base)
    output_dir = {"absolute": base, "relative": Path(".moxtral"), "symlink": tmp_path / "link"}

    previous = os.umask(0o022)
    try:
        ResultStore().save(make_result(), "ocr", OutputFormat.MD, output_dir=output_dir[spelling])
    finally:
        os.umask(previous)

    assert base.stat().st_mode & 0o777 == 0o700


def _saved_pair(directory: Path, name: str = "20260702T123456.123456Z-input.pdf") -> SavedResult:
    directory.mkdir(parents=True, exist_ok=True)
    markdown = directory / f"{name}.md"
    json_path = directory / f"{name}.json"
    markdown.write_text("# saved", encoding="utf-8")
    json_path.write_text("{}\n", encoding="utf-8")
    return SavedResult(markdown=markdown, json=json_path)


def _copy(saved: SavedResult, output_dir: Path) -> SavedResult:
    return ResultStore().copy(Operation.OCR, saved, read_saved(saved), output_dir)


def test_copy_keeps_the_names_privately_and_leaves_no_temp_file(tmp_path: Path) -> None:
    saved = _saved_pair(tmp_path / "saved")
    output_dir = tmp_path / "out"

    copies = _copy(saved, output_dir)

    assert copies == SavedResult(
        markdown=output_dir / "20260702T123456.123456Z-input.pdf.md",
        json=output_dir / "20260702T123456.123456Z-input.pdf.json",
    )
    assert sorted(path.name for path in output_dir.iterdir()) == [
        "20260702T123456.123456Z-input.pdf.json",
        "20260702T123456.123456Z-input.pdf.md",
    ]
    assert copies.markdown is not None
    assert copies.markdown.read_text(encoding="utf-8") == "# saved"
    if os.name == "posix":
        assert copies.markdown.stat().st_mode & 0o777 == 0o600


def test_copy_counts_a_file_with_the_same_content_and_writes_nothing(tmp_path: Path) -> None:
    saved = _saved_pair(tmp_path / "saved")
    first = _copy(saved, tmp_path / "out")
    assert first.markdown is not None
    inode = first.markdown.stat().st_ino

    again = _copy(saved, tmp_path / "out")
    in_place = _copy(saved, tmp_path / "saved")

    assert again == first
    assert first.markdown.stat().st_ino == inode
    assert in_place == saved
    assert len(list((tmp_path / "saved").iterdir())) == 2


def test_copy_uses_one_collision_suffix_for_both_files_of_a_pair(tmp_path: Path) -> None:
    saved = _saved_pair(tmp_path / "saved")
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    (output_dir / "20260702T123456.123456Z-input.pdf.json").write_text("other", encoding="utf-8")

    copies = _copy(saved, output_dir)

    assert copies == SavedResult(
        markdown=output_dir / "20260702T123456.123456Z-1-input.pdf.md",
        json=output_dir / "20260702T123456.123456Z-1-input.pdf.json",
    )
    assert (output_dir / "20260702T123456.123456Z-input.pdf.json").read_text() == "other"
    assert not (output_dir / "20260702T123456.123456Z-input.pdf.md").exists()


def test_copy_of_one_format_leaves_the_other_out(tmp_path: Path) -> None:
    saved = _saved_pair(tmp_path / "saved")

    copies = _copy(SavedResult(json=saved.json), tmp_path / "out")

    assert copies.markdown is None
    assert [path.name for path in (tmp_path / "out").iterdir()] == [
        "20260702T123456.123456Z-input.pdf.json"
    ]


def test_read_saved_of_a_missing_file_fails(tmp_path: Path) -> None:
    saved = _saved_pair(tmp_path / "saved")
    assert saved.json is not None
    saved.json.unlink()

    with pytest.raises(PersistenceError, match="Could not read saved result"):
        read_saved(saved)


@pytest.mark.skipif(os.name != "posix", reason="POSIX directory modes")
def test_save_uses_moxtral_home_and_keeps_its_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "shared"
    home.mkdir()
    home.chmod(0o755)
    monkeypatch.setenv("MOXTRAL_HOME", str(home))

    saved = ResultStore(clock=fixed_clock).save(make_result(), "ocr", OutputFormat.MD)

    assert saved.markdown is not None
    assert saved.markdown.parent == home / "ocr"
    assert home.stat().st_mode & 0o777 == 0o755
    assert (home / "ocr").stat().st_mode & 0o777 == 0o700
    assert not (tmp_path / ".moxtral").exists()


def test_prepare_fails_when_the_directory_takes_no_hard_link(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse_link(source: object, destination: object) -> None:
        raise OSError(errno.EPERM, "hard links are not supported")

    monkeypatch.setattr(storage.os, "link", refuse_link)

    with pytest.raises(PersistenceError, match="hard links are not supported"):
        ResultStore().prepare(Operation.OCR, tmp_path / "out")

    assert list((tmp_path / "out").iterdir()) == []


def test_prepare_leaves_no_probe_file(tmp_path: Path) -> None:
    ResultStore().prepare(Operation.OCR, tmp_path / "out")

    assert list((tmp_path / "out").iterdir()) == []


@pytest.mark.skipif(os.name != "posix", reason="POSIX symlinks")
def test_copy_does_not_count_a_symlink_as_the_copy(tmp_path: Path) -> None:
    saved = _saved_pair(tmp_path / "saved")
    assert saved.markdown is not None
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    (output_dir / saved.markdown.name).symlink_to(saved.markdown)

    copies = _copy(saved, output_dir)

    assert copies.markdown == output_dir / "20260702T123456.123456Z-1-input.pdf.md"
    assert not copies.markdown.is_symlink()


@pytest.mark.skipif(
    os.name != "posix" or os.geteuid() == 0, reason="needs a directory that cannot be searched"
)
def test_copy_into_a_directory_that_cannot_be_searched_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    saved = _saved_pair(tmp_path / "saved")
    contents = read_saved(saved)
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    destinations = storage._copy_destinations
    tried: list[int] = []

    def bounded(directory: Path, names: dict[str, str], suffix: int, name_max: int) -> object:
        tried.append(suffix)
        if len(tried) > 5:
            raise AssertionError("copy keeps trying new names")
        return destinations(directory, names, suffix, name_max)

    monkeypatch.setattr(storage, "_copy_destinations", bounded)
    output_dir.chmod(0o600)
    try:
        with pytest.raises(PersistenceError, match="Could not copy result"):
            ResultStore().copy(Operation.OCR, saved, contents, output_dir)
    finally:
        output_dir.chmod(0o700)

    assert tried == [0]


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="named pipes need POSIX")
def test_copy_treats_a_named_pipe_as_a_collision(tmp_path: Path) -> None:
    saved = _saved_pair(tmp_path / "saved")
    assert saved.markdown is not None
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    os.mkfifo(output_dir / saved.markdown.name)

    copies = _copy(saved, output_dir)

    assert copies.markdown == output_dir / "20260702T123456.123456Z-1-input.pdf.md"


def test_copy_with_a_collision_suffix_fits_a_long_saved_name(tmp_path: Path) -> None:
    filename = f"{'a' * 230}.pdf"
    saved = ResultStore(clock=fixed_clock, version=lambda: "v").save(
        make_result(filename=filename), "saved", OutputFormat.BOTH, tmp_path / "saved"
    )
    assert saved.markdown is not None
    assert saved.json is not None
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    (output_dir / saved.markdown.name).write_text("other", encoding="utf-8")

    copies = _copy(saved, output_dir)

    assert copies.markdown is not None
    assert copies.json is not None
    for path in (copies.markdown, copies.json):
        assert len(path.name.encode("utf-8")) <= 255
        assert "Z-1-" in path.name
        assert path.name.removesuffix(path.suffix).endswith(".pdf")
    assert copies.markdown.read_text(encoding="utf-8") == "saved"


def test_speaker_label_escapes_only_in_saved_markdown(tmp_path: Path) -> None:
    result = replace(
        make_result(
            Operation.TRANSCRIPTION,
            filename="call.mp3",
            response={"segments": [{"start": 0, "end": 1, "text": "Hi", "speaker_id": "*Li*"}]},
        ),
        request_metadata={"speaker_references_sha256": "a" * 64},
    )
    saved = ResultStore(tmp_path).save(
        result, format_transcription_markdown(result), OutputFormat.BOTH
    )
    assert saved.markdown and saved.json
    assert r"\*Li\*:** Hi" in saved.markdown.read_text("utf-8")
    envelope = json.loads(saved.json.read_text("utf-8"))
    assert envelope["request"] == result.request_metadata
    assert envelope["response"]["segments"][0]["speaker_id"] == "*Li*"
