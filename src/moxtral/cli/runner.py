from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Generic, Literal, ParamSpec, Protocol, TypeVar

import click

from moxtral.cli.common import (
    candidate_secrets,
    extend_secrets,
    nonnegative_integer,
    positive_days,
    redact_json_mapping,
    redact_result,
    report_error,
    safe_terminal_text,
)
from moxtral.cli.interrupts import deferred_interrupt, interruptible
from moxtral.config import ConfigStore, check_data_directory
from moxtral.console import OutputWriteError
from moxtral.dedupe import (
    DEDUPE_INDEX_FILENAME,
    DedupeIndex,
    DedupeMatch,
    content_key,
    request_fingerprint,
)
from moxtral.errors import (
    EXIT_FAILURE,
    EXIT_SETUP,
    ApiError,
    ConfigError,
    InputError,
    PersistenceError,
    error_code,
    redact,
    translate_exception,
)
from moxtral.formatters import (
    build_dry_run_record,
    build_envelope,
    build_error_record,
    build_existing_result,
    build_not_processed_record,
    build_ok_record,
    build_skipped_record,
    build_summary_record,
    format_utc_datetime,
    serialize_ndjson,
)
from moxtral.models import (
    DEFAULT_RETRIES,
    ApiResult,
    InputSource,
    JSONValue,
    Operation,
    OutputFormat,
    SavedResult,
)
from moxtral.storage import ResultStore, get_cli_version, read_saved

if TYPE_CHECKING:
    from moxtral.cli.main import AppContext

_STDOUT_SEPARATOR = "\n\n---\n\n"

_Outcome = Literal["succeeded", "failed", "skipped"]


class _SetupFailedError(Exception):
    """The API key or the service could not be set up. The error is already reported."""


class SourcedRequest(Protocol):
    @property
    def source(self) -> InputSource: ...


RequestT = TypeVar("RequestT", bound=SourcedRequest)
RequestT_contra = TypeVar("RequestT_contra", bound=SourcedRequest, contravariant=True)
CommandT = TypeVar("CommandT", bound=Callable[..., object])
_P = ParamSpec("_P")
_T = TypeVar("_T")


class BatchService(Protocol[RequestT_contra]):
    def run(self, request: RequestT_contra) -> ApiResult: ...


@dataclass(frozen=True, slots=True)
class OutputOptions:
    """Where and how a batch command emits its results."""

    output_format: OutputFormat
    output_dir: Path | None
    write_markdown_stdout: bool
    write_json_stdout: bool
    quiet: bool
    no_save: bool
    dry_run: bool


@dataclass(frozen=True, slots=True)
class DedupeOptions:
    """Duplicate-result skipping options shared by every batch command."""

    force: bool
    window_days: float


def batch_options(stdout_help: str) -> Callable[[CommandT], CommandT]:
    """Declare the output and dedupe options that every batch command takes."""
    options = (
        click.option(
            "--output-dir",
            type=click.Path(path_type=Path, file_okay=False),
            help="Directory in which to save result files.",
        ),
        click.option(
            "--format",
            "output_format",
            type=click.Choice(["md", "json", "both"]),
            default="both",
            show_default=True,
            help="Select the format of saved files.",
        ),
        click.option(
            "--timeout",
            type=float,
            default=300.0,
            show_default=True,
            help="Request timeout in seconds.",
        ),
        click.option(
            "--retries",
            type=int,
            default=DEFAULT_RETRIES,
            show_default=True,
            callback=nonnegative_integer,
            help=(
                "Retry attempts for rate-limited, server-error, "
                "and connection failures (0 disables)."
            ),
        ),
        click.option(
            "--stdout",
            "write_stdout",
            is_flag=True,
            help=stdout_help,
        ),
        click.option(
            "--json",
            "write_json",
            is_flag=True,
            help="Write NDJSON result records to standard output (one per source).",
        ),
        click.option(
            "--quiet",
            is_flag=True,
            help="Suppress progress and summary output.",
        ),
        click.option(
            "--no-save",
            is_flag=True,
            help=(
                "Do not save result files. This option requires --json or --stdout, "
                "except with --dry-run."
            ),
        ),
        click.option(
            "--dry-run",
            is_flag=True,
            help="Validate sources and options without calling the API.",
        ),
        click.option(
            "--force",
            is_flag=True,
            help="Process the source even if an identical recent result exists.",
        ),
        click.option(
            "--dedupe-window",
            type=float,
            default=30.0,
            show_default=True,
            metavar="DAYS",
            callback=positive_days,
            help="Look-back window in days for skipping identical, already-saved results.",
        ),
    )

    def decorate(command: CommandT) -> CommandT:
        # Applied last to first, so --help lists the options in the order above.
        for option in reversed(options):
            command = option(command)
        return command

    return decorate


def validate_options(factory: Callable[_P, _T], *args: _P.args, **options: _P.kwargs) -> _T:
    """Run an option validator once and report a bad value as a usage error (exit 2)."""
    try:
        return factory(*args, **options)
    except InputError as error:
        raise click.UsageError(str(error)) from error


def build_batch_options(
    *,
    output_dir: Path | None,
    output_format: str,
    write_stdout: bool,
    write_json: bool,
    quiet: bool,
    no_save: bool,
    dry_run: bool,
    force: bool,
    dedupe_window: float,
) -> tuple[OutputOptions, DedupeOptions]:
    """Group the parsed values of `batch_options` for `run_batch`."""
    output = OutputOptions(
        output_format=OutputFormat(output_format),
        output_dir=output_dir,
        write_markdown_stdout=write_stdout,
        write_json_stdout=write_json,
        quiet=quiet,
        no_save=no_save,
        dry_run=dry_run,
    )
    return output, DedupeOptions(force=force, window_days=dedupe_window)


@dataclass(frozen=True, slots=True)
class BatchPlan(Generic[RequestT]):
    """The operation-specific pieces the shared batch runner composes."""

    setup_debug_context: str
    source_debug_prefix: str
    operation: Operation
    build_request: Callable[[str], RequestT]
    request_metadata: Callable[[RequestT], dict[str, JSONValue]]
    create_service: Callable[[str], BatchService[RequestT]]
    create_store: Callable[[], ResultStore]
    format_markdown: Callable[[ApiResult], str]
    result_warning: Callable[[RequestT, ApiResult], str | None] | None = None
    """Return what is missing from a paid result that is still worth keeping, if anything."""


@dataclass(frozen=True, slots=True)
class _Runtime(Generic[RequestT]):
    secrets: tuple[str, ...]
    service: BatchService[RequestT]


@dataclass(frozen=True, slots=True)
class _Duplicate:
    match: DedupeMatch
    markdown: str | None
    """The saved Markdown, read only when --stdout has to repeat it."""
    contents: dict[str, bytes] | None
    """The saved files that --format selects, read only when --output-dir needs copies."""


def _redact_optional(value: object | None, secrets: tuple[str, ...]) -> str | None:
    return None if value is None else redact(str(value), secrets)


def _existing_result(match: DedupeMatch, secrets: tuple[str, ...]) -> dict[str, JSONValue]:
    """Build the redacted saved-result payload for a duplicate match."""
    return build_existing_result(
        saved_at=match.saved_at,
        markdown=_redact_optional(match.markdown, secrets),
        json_path=_redact_optional(match.json, secrets),
        model=_redact_optional(match.model, secrets),
    )


def _validate_output_options(options: OutputOptions) -> None:
    if options.write_json_stdout and options.write_markdown_stdout:
        raise click.UsageError("--json cannot be combined with --stdout.")
    writes_stdout = options.write_json_stdout or options.write_markdown_stdout
    if options.no_save and not (writes_stdout or options.dry_run):
        raise click.UsageError("--no-save requires --json or --stdout.")
    if options.no_save and options.output_dir is not None:
        raise click.UsageError("--no-save cannot be combined with --output-dir.")


class _BatchRun(Generic[RequestT]):
    def __init__(
        self,
        context: AppContext,
        plan: BatchPlan[RequestT],
        options: OutputOptions,
        dedupe: DedupeOptions,
    ) -> None:
        self._context = context
        self._plan = plan
        self._options = options
        self._dedupe = dedupe
        self._outcomes: list[_Outcome] = []
        """The outcome of each source, counted from the first, that has one."""
        self._stdout_cut = False
        """Whether a write to stdout was interrupted, so a further record would be unparseable."""
        self._wrote_document = False
        self._store_is_ready = False
        self._runtime: _Runtime[RequestT] | None = None
        self._potential_secrets: tuple[str, ...] | None = None
        self._store_instance: ResultStore | None = None
        self._index_instance: DedupeIndex | None = None

    def _secrets(self) -> tuple[str, ...]:
        if self._runtime is not None:
            return self._runtime.secrets
        if self._potential_secrets is None:
            self._potential_secrets = candidate_secrets(*self._context.secret_config_paths)
        return self._potential_secrets

    def _store(self) -> ResultStore:
        if self._store_instance is None:
            self._store_instance = self._plan.create_store()
        return self._store_instance

    def _index(self) -> DedupeIndex:
        if self._index_instance is None:
            self._index_instance = DedupeIndex(self._store().base_dir / DEDUPE_INDEX_FILENAME)
        return self._index_instance

    def _commit(self, outcome: _Outcome | None, payloads: list[str]) -> None:
        """Record a source's outcome and write its stdout payloads, or neither on Ctrl-C.

        Build the payloads first. A list append is atomic, so the counts and the
        records cannot disagree.
        """
        with deferred_interrupt():
            if outcome is not None:
                self._outcomes.append(outcome)
            for payload in payloads:
                self._write_stdout(payload)

    def _document_payloads(self, markdown: str) -> list[str]:
        """Return the stdout payloads of one Markdown document, after a separator if needed."""
        payloads = [_STDOUT_SEPARATOR, markdown] if self._wrote_document else [markdown]
        self._wrote_document = True
        return payloads

    def _write_stdout(self, text: str) -> None:
        """Write to stdout. Ctrl-C during the write ends the stream there."""
        self._stdout_cut = True
        try:
            with interruptible():
                self._context.consoles.write_stdout(text)
        except KeyboardInterrupt:
            # The cut-off rest stays buffered, and the flush at exit would wait for the reader.
            self._context.consoles.discard_stdout()
            raise
        self._stdout_cut = False

    def _report_failure(
        self,
        error: Exception,
        source_value: str | None,
        secrets: tuple[str, ...] | None = None,
    ) -> None:
        known_secrets = self._secrets() if secrets is None else secrets
        report_error(
            self._context,
            error,
            secrets=known_secrets,
            setup_debug_context=self._plan.setup_debug_context,
            source_debug_prefix=self._plan.source_debug_prefix,
            source=source_value,
        )
        payloads: list[str] = []
        if self._options.write_json_stdout:
            translated = translate_exception(error)
            status_code = translated.status_code if isinstance(translated, ApiError) else None
            record = build_error_record(
                source=(None if source_value is None else redact(source_value, known_secrets)),
                code=error_code(translated),
                message=redact(str(translated), known_secrets),
                status_code=status_code,
            )
            payloads.append(serialize_ndjson(record))
        self._commit(None if source_value is None else "failed", payloads)

    def _create_runtime(self) -> _Runtime[RequestT]:
        try:
            if not self._options.no_save:
                # Without the index, every rerun would pay for the same result again.
                check_data_directory(self._store().base_dir)
            api_key = ConfigStore(self._context.config_path).resolve_api_key()
        except ConfigError as error:
            self._report_failure(error, None)
            raise _SetupFailedError from error
        secrets = extend_secrets(self._secrets(), api_key)
        try:
            return _Runtime(
                secrets=secrets,
                service=self._plan.create_service(api_key),
            )
        except Exception as error:
            self._report_failure(error, None, secrets=secrets)
            raise _SetupFailedError from error

    def _required_formats(self) -> tuple[bool, bool]:
        """Return (require_markdown, require_json) artifact coverage for this run."""
        if self._options.no_save:
            return self._options.write_markdown_stdout, False
        output_format = self._options.output_format
        require_markdown = (
            output_format in (OutputFormat.MD, OutputFormat.BOTH)
            or self._options.write_markdown_stdout
        )
        require_json = output_format in (OutputFormat.JSON, OutputFormat.BOTH)
        return require_markdown, require_json

    def _find_duplicate(self, *, key: str, fingerprint: str) -> _Duplicate | None:
        """Return the saved result that lets this run skip the source, if there is one."""
        require_markdown, require_json = self._required_formats()
        markdown: str | None = None
        contents: dict[str, bytes] | None = None
        unreadable: PersistenceError | None = None

        def can_replace_request(match: DedupeMatch) -> bool:
            nonlocal markdown, contents, unreadable
            read: dict[str, bytes] | None = None
            if self._options.output_dir is not None:
                try:
                    read = read_saved(self._selected_files(match))
                except PersistenceError as error:
                    if not isinstance(error.__cause__, FileNotFoundError):
                        unreadable = error
                    return False
            text: str | None = None
            if self._options.write_markdown_stdout:
                # Without readable Markdown there is nothing to write to stdout.
                if match.markdown is not None:
                    text = self._read_existing_markdown(match.markdown)
                if text is None:
                    return False
            markdown, contents = text, read
            return True

        def note_inaccessible(path: Path, error: OSError) -> None:
            nonlocal unreadable
            unreadable = PersistenceError(f"Could not read saved result '{path}': {error}.")

        try:
            match = self._index().lookup(
                operation=self._plan.operation,
                content_key=key,
                request_fingerprint=fingerprint,
                window_days=self._dedupe.window_days,
                require_markdown=require_markdown,
                require_json=require_json,
                accept=can_replace_request,
                on_inaccessible=None if self._options.output_dir is None else note_inaccessible,
            )
        except OSError as error:
            if not self._options.quiet:
                self._context.consoles.write_stderr(
                    safe_terminal_text(
                        f"Warning: duplicate check unavailable: {error}; processing anyway.\n",
                        self._secrets(),
                    )
                )
            return None
        if match is None and unreadable is not None:
            # Paying again would repeat a result that is already saved.
            raise PersistenceError(
                f"{unreadable} Use --force to process the source again."
            ) from unreadable
        return None if match is None else _Duplicate(match, markdown, contents)

    def _read_existing_markdown(self, path: Path) -> str | None:
        try:
            return path.read_text(encoding="utf-8")
        except (OSError, UnicodeError):
            return None

    def _selected_files(self, match: DedupeMatch) -> SavedResult:
        """Return the saved files of `match` that --format selects."""
        output_format = self._options.output_format
        return SavedResult(
            markdown=None if output_format is OutputFormat.JSON else match.markdown,
            json=None if output_format is OutputFormat.MD else match.json,
        )

    def _copy_duplicate(self, duplicate: _Duplicate) -> SavedResult:
        """Copy the saved files that --format selects into --output-dir, if it is given."""
        output_dir = self._options.output_dir
        if output_dir is None or duplicate.contents is None:
            return SavedResult()
        selected = self._selected_files(duplicate.match)
        return self._store().copy(self._plan.operation, selected, duplicate.contents, output_dir)

    def _report_saved(self, saved: SavedResult, secrets: tuple[str, ...]) -> None:
        if self._options.quiet:
            return
        for path in (saved.markdown, saved.json):
            if path is not None:
                safe_path = safe_terminal_text(str(path), secrets)
                self._context.consoles.write_stderr(f"Saved: {safe_path}\n")

    def _emit_duplicate_skip(
        self,
        source_value: str,
        duplicate: _Duplicate,
        copies: SavedResult,
        secrets: tuple[str, ...],
    ) -> None:
        match = duplicate.match
        if not self._options.quiet:
            saved_at_text = format_utc_datetime(match.saved_at)
            line = (
                f"Skipping duplicate: {source_value} "
                f"(existing result from {saved_at_text}; use --force to reprocess).\n"
            )
            self._context.consoles.write_stderr(safe_terminal_text(line, secrets))
            for path in (match.markdown, match.json):
                if path is not None:
                    safe_path = safe_terminal_text(str(path), secrets)
                    self._context.consoles.write_stderr(f"Existing: {safe_path}\n")
        self._report_saved(copies, secrets)
        payloads: list[str] = []
        if self._options.write_json_stdout:
            record = build_skipped_record(
                source=redact(source_value, secrets),
                existing=_existing_result(match, secrets),
                saved_markdown=_redact_optional(copies.markdown, secrets),
                saved_json=_redact_optional(copies.json, secrets),
            )
            payloads.append(serialize_ndjson(record))
        if duplicate.markdown is not None:
            payloads[:0] = self._document_payloads(safe_terminal_text(duplicate.markdown, secrets))
        self._commit("skipped", payloads)

    def _dry_run_source(self, source_value: str, request: RequestT) -> None:
        metadata = self._plan.request_metadata(request)
        secrets = self._secrets()
        duplicate: _Duplicate | None = None
        if not self._dedupe.force:
            try:
                key = content_key(request.source, secrets)
                fingerprint = request_fingerprint(metadata)
                duplicate = self._find_duplicate(key=key, fingerprint=fingerprint)
            except OutputWriteError:
                raise
            except Exception as error:
                self._report_failure(error, source_value)
                return

        payloads: list[str] = []
        if self._options.write_json_stdout:
            record = build_dry_run_record(
                source=redact(source_value, secrets),
                request_metadata=redact_json_mapping(metadata, secrets),
                duplicate=(
                    None if duplicate is None else _existing_result(duplicate.match, secrets)
                ),
            )
            payloads.append(serialize_ndjson(record))
        elif not self._options.quiet:
            if duplicate is None:
                line = f"Would process: {source_value} (model {metadata['model']})\n"
            else:
                saved_at_text = format_utc_datetime(duplicate.match.saved_at)
                line = (
                    f"Would skip (duplicate): {source_value} "
                    f"(existing result from {saved_at_text}).\n"
                )
            self._context.consoles.write_stderr(safe_terminal_text(line, secrets))
        self._commit("succeeded" if duplicate is None else "skipped", payloads)

    def _process_source(self, source_value: str, request: RequestT) -> None:
        metadata = self._plan.request_metadata(request)
        secrets = self._secrets()
        key: str | None = None
        fingerprint: str | None = None
        duplicate: _Duplicate | None = None
        skip_dedupe_entirely = self._options.no_save and self._dedupe.force
        try:
            if not skip_dedupe_entirely:
                key = content_key(request.source, secrets)
                fingerprint = request_fingerprint(metadata)
                if not self._dedupe.force:
                    duplicate = self._find_duplicate(key=key, fingerprint=fingerprint)
        except OutputWriteError:
            raise
        except Exception as error:
            self._report_failure(error, source_value)
            return

        if duplicate is not None:
            try:
                copies = self._copy_duplicate(duplicate)
            except Exception as error:
                self._report_failure(error, source_value)
                return
            self._emit_duplicate_skip(source_value, duplicate, copies, secrets)
            return

        if self._runtime is None:
            self._runtime = self._create_runtime()
        runtime = self._runtime
        secrets = runtime.secrets
        safe_source_value = safe_terminal_text(source_value, secrets)
        if not self._options.quiet:
            self._context.consoles.write_stderr(f"Processing: {safe_source_value}\n")
        try:
            if not self._options.no_save and not self._store_is_ready:
                self._store().prepare(self._plan.operation, self._options.output_dir)
                self._store_is_ready = True
            result = runtime.service.run(request)
        except Exception as error:
            self._report_failure(error, source_value)
            return
        # The result is paid for. Ctrl-C waits until it is saved, indexed and reported,
        # so that a rerun skips it instead of paying again.
        with deferred_interrupt():
            self._keep_result(source_value, request, metadata, result, key, fingerprint, secrets)

    def _keep_result(
        self,
        source_value: str,
        request: RequestT,
        metadata: dict[str, JSONValue],
        result: ApiResult,
        key: str | None,
        fingerprint: str | None,
        secrets: tuple[str, ...],
    ) -> None:
        try:
            safe_result = redact_result(result, secrets)
            markdown = safe_terminal_text(
                self._plan.format_markdown(safe_result),
                secrets,
            )
            if self._options.no_save:
                saved = SavedResult()
            else:
                saved = self._store().save(
                    safe_result,
                    markdown,
                    self._options.output_format,
                    output_dir=self._options.output_dir,
                )
        except Exception as error:
            self._report_failure(error, source_value)
            return

        if not self._options.no_save and key is not None and fingerprint is not None:
            model_value = metadata.get("model")
            try:
                self._index().record(
                    operation=self._plan.operation,
                    content_key=key,
                    request_fingerprint=fingerprint,
                    source=request.source,
                    model=model_value if isinstance(model_value, str) else None,
                    saved=saved,
                    secrets=secrets,
                )
            except OSError as error:
                if not self._options.quiet:
                    self._context.consoles.write_stderr(
                        safe_terminal_text(
                            f"Warning: could not record result for duplicate detection: {error}.\n",
                            secrets,
                        )
                    )

        if self._plan.result_warning is not None and not self._options.quiet:
            warning = self._plan.result_warning(request, result)
            if warning is not None:
                self._context.consoles.write_stderr(
                    safe_terminal_text(f"Warning: {source_value}: {warning}\n", secrets)
                )

        self._report_saved(saved, secrets)
        payloads: list[str] = []
        if self._options.write_json_stdout:
            try:
                record = build_ok_record(
                    source=redact(source_value, secrets),
                    envelope=build_envelope(safe_result, get_cli_version()),
                    saved_markdown=_redact_optional(saved.markdown, secrets),
                    saved_json=_redact_optional(saved.json, secrets),
                )
                payloads.append(serialize_ndjson(record))
            except (TypeError, ValueError) as error:
                self._report_failure(error, source_value)
                return
        if self._options.write_markdown_stdout:
            payloads[:0] = self._document_payloads(markdown)
        self._commit("succeeded", payloads)

    def _run_source(self, source_value: str) -> None:
        try:
            request = self._plan.build_request(source_value)
        except Exception as error:
            self._report_failure(error, source_value)
            return
        if self._options.dry_run:
            self._dry_run_source(source_value, request)
        else:
            self._process_source(source_value, request)

    def _finish(
        self,
        sources: tuple[str, ...],
        reason: Literal["setup_error", "interrupted"] | None,
    ) -> None:
        """Report every source without an outcome, then the summary.

        Ctrl-C waits until they are written.
        """
        with deferred_interrupt():
            unfinished = sources[len(self._outcomes) :]
            succeeded = self._outcomes.count("succeeded")
            failed = self._outcomes.count("failed")
            skipped = self._outcomes.count("skipped")
            writes_records = self._options.write_json_stdout and not self._stdout_cut
            if reason is not None and writes_records:
                secrets = self._secrets()
                for source_value in unfinished:
                    record = build_not_processed_record(
                        source=redact(source_value, secrets), reason=reason
                    )
                    self._write_stdout(serialize_ndjson(record))
            if not self._options.quiet:
                counts = f"{succeeded} succeeded, {failed} failed, {skipped} skipped"
                if unfinished:
                    counts += f", {len(unfinished)} not processed"
                self._context.consoles.write_stderr(f"Summary: {counts}.\n")
            if writes_records:
                record = build_summary_record(
                    succeeded=succeeded,
                    failed=failed,
                    skipped=skipped,
                    not_processed=len(unfinished),
                )
                self._write_stdout(serialize_ndjson(record))

    def run(self, sources: tuple[str, ...]) -> None:
        try:
            for source_value in sources:
                self._run_source(source_value)
        except _SetupFailedError as error:
            self._finish(sources, "setup_error")
            raise SystemExit(EXIT_SETUP) from error
        except KeyboardInterrupt:
            self._finish(sources, "interrupted")
            raise
        self._finish(sources, None)
        if "failed" in self._outcomes:
            raise SystemExit(EXIT_FAILURE)


def run_batch(
    context: AppContext,
    sources: tuple[str, ...],
    plan: BatchPlan[RequestT],
    options: OutputOptions,
    dedupe: DedupeOptions,
) -> None:
    """Run a batch command loop with the shared output and error contract."""
    _validate_output_options(options)
    _BatchRun(context, plan, options, dedupe).run(sources)
