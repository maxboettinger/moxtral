from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, cast

import click

from moxtral.cli.common import read_option_file
from moxtral.cli.options import global_options
from moxtral.cli.runner import (
    BatchPlan,
    batch_options,
    build_batch_options,
    run_batch,
    validate_options,
)
from moxtral.errors import InputError
from moxtral.formatters import format_transcription_markdown, has_labeled_segments
from moxtral.models import (
    DEFAULT_TRANSCRIPTION_MODEL,
    ApiResult,
    Operation,
    TimestampGranularity,
    TranscriptionRequest,
    transcription_request_factory,
    transcription_request_metadata,
)
from moxtral.services.transcription import (
    TranscriptionGateway,
    TranscriptionService,
)
from moxtral.sources import require_local_path, resolve_source
from moxtral.speakers import read_speakers
from moxtral.storage import ResultStore

if TYPE_CHECKING:
    from moxtral.cli.main import AppContext


# Tests and benchmarks patch these two factories.
def create_gateway(api_key: str) -> TranscriptionGateway:
    # The SDK import is slow. Commands that never call the API must not pay for it.
    from moxtral.mistral_client import MistralGateway

    return MistralGateway(api_key)


def create_result_store() -> ResultStore:
    return ResultStore()


def _read_context_bias_entries(path: Path) -> tuple[str, ...]:
    text = read_option_file("--context-bias-file", path)
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    entries = tuple(entry for line in lines if (entry := line.strip()))
    if not entries:
        raise InputError("--context-bias-file requires at least one entry.")
    return entries


def _require_local_recordings(sources: tuple[str, ...]) -> None:
    # Even an unprocessed URL would appear in the runner's abort records.
    for position, source in enumerate(sources, start=1):
        if not source:
            continue  # The runner reports empty recordings as per-source input errors.
        try:
            require_local_path(source)
        except InputError as error:
            raise InputError(f"--speaker source {position}: {error}") from None


def _speaker_warning(request: TranscriptionRequest, result: ApiResult) -> str | None:
    if request.speaker_references and not has_labeled_segments(result.response):
        return "The transcript lacks usable segments or speaker labels."
    return None


@click.command(
    short_help="Transcribe audio files.",
    epilog="\b\nExamples:\n  moxtral transcribe audio.mp3\n"
    "  moxtral transcribe --timestamps segment audio.mp3\n"
    "  moxtral transcribe meeting.mp3 --speaker Alice=alice.wav\n\n"
    "\b\nExit codes:\n"
    "  0    Success.\n"
    "  1    At least one source failed.\n"
    "  2    Usage error.\n"
    "  3    Setup failed, such as a missing API key or unreadable config.\n"
    "  130  Interrupted (Ctrl-C).\n\n"
    "Use --debug and --config before or after the command.",
)
@click.argument("sources", metavar="SOURCE...", nargs=-1, required=True)
@click.option(
    "--model",
    default=DEFAULT_TRANSCRIPTION_MODEL,
    show_default=True,
    help="Transcription model. The --timestamps rules depend on the Voxtral version.",
)
@click.option(
    "--language",
    help="Language code for the source audio.",
)
@click.option(
    "--temperature",
    type=float,
    help="Sampling temperature.",
)
@click.option(
    "--diarize",
    is_flag=True,
    help="Identify speakers in the transcription.",
)
@click.option(
    "--speaker",
    multiple=True,
    metavar="NAME=FILE",
    help=(
        "Match voices in local recordings on Voxtral Mini or Small 3. "
        "Repeat for up to 8 distinct names. Use local PCM WAV clips of 3 to 15 seconds, "
        "up to 8 MiB each. Implies --diarize and --timestamps segment."
    ),
)
@click.option(
    "--context-bias",
    multiple=True,
    help="Bias transcription toward terms or sentences (repeatable). Voxtral 2 takes at most 100.",
)
@click.option(
    "--context-bias-file",
    type=click.Path(path_type=Path, readable=False),
    metavar="FILE",
    help="Read extra context entries from a UTF-8 file, one entry per line.",
)
@click.option(
    "--timestamps",
    type=click.Choice(["segment", "word"], case_sensitive=False),
    multiple=True,
    help=(
        "Timestamp granularity to request (repeatable). "
        "On Voxtral 2, it cannot be combined with --language. "
        "Voxtral 3 supports only segment. "
        "On Voxtral 3, --diarize turns on segment."
    ),
)
@batch_options(stdout_help="Also write transcription Markdown to standard output.")
@global_options
@click.pass_obj
def transcribe(
    context: AppContext,
    sources: tuple[str, ...],
    model: str,
    language: str | None,
    temperature: float | None,
    diarize: bool,
    speaker: tuple[str, ...],
    context_bias: tuple[str, ...],
    context_bias_file: Path | None,
    timestamps: tuple[str, ...],
    output_dir: Path | None,
    output_format: str,
    timeout: float,
    retries: int,
    write_stdout: bool,
    write_json: bool,
    quiet: bool,
    no_save: bool,
    dry_run: bool,
    force: bool,
    dedupe_window: float,
) -> None:
    """Transcribe local audio files or HTTP(S) URLs into text.

    With --speaker, each API call sends the names and clips to Mistral.
    Use only audio you have permission to share. Names and paths can appear
    in shell history and process arguments. Matches do not verify identity.

    Voxtral Mini and Small 3 are in Public Preview without zero data retention.
    Mistral monitors API abuse for 30 rolling days by default, with exceptions.
    Reference billing is unspecified. The CLI suppresses SDK debug logging and
    Python warnings during reference calls. Use --dry-run to check inputs offline.
    """
    if speaker:
        validate_options(_require_local_recordings, sources)
    references = validate_options(read_speakers, speaker)
    selected_timestamps = cast("tuple[TimestampGranularity, ...]", timestamps)
    if context_bias_file is not None:
        context_bias += validate_options(_read_context_bias_entries, context_bias_file)

    with_source = validate_options(
        transcription_request_factory,
        model=model,
        language=language,
        temperature=temperature,
        diarize=diarize,
        speaker_references=references,
        context_bias=context_bias,
        timestamps=selected_timestamps,
        timeout_seconds=timeout,
        retries=retries,
    )

    def build_request(source_value: str) -> TranscriptionRequest:
        return with_source(resolve_source(source_value, Operation.TRANSCRIPTION))

    output, dedupe = build_batch_options(
        output_dir=output_dir,
        output_format=output_format,
        write_stdout=write_stdout,
        write_json=write_json,
        quiet=quiet,
        no_save=no_save,
        dry_run=dry_run,
        force=force,
        dedupe_window=dedupe_window,
    )
    run_batch(
        context,
        sources,
        BatchPlan(
            setup_debug_context="setting up transcription command",
            source_debug_prefix="Transcription source",
            operation=Operation.TRANSCRIPTION,
            build_request=build_request,
            request_metadata=transcription_request_metadata,
            create_service=lambda api_key: TranscriptionService(create_gateway(api_key)),
            create_store=create_result_store,
            format_markdown=format_transcription_markdown,
            result_warning=_speaker_warning,
        ),
        output,
        dedupe,
    )
