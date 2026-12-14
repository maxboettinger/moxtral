from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, cast

import click

from moxtral.cli.common import nonnegative_integer, read_option_file
from moxtral.cli.options import global_options
from moxtral.cli.runner import (
    BatchPlan,
    batch_options,
    build_batch_options,
    run_batch,
    validate_options,
)
from moxtral.formatters import format_ocr_markdown, unusable_annotations
from moxtral.models import (
    ApiResult,
    Confidence,
    OcrRequest,
    Operation,
    TableFormat,
    ocr_request_factory,
    ocr_request_metadata,
)
from moxtral.services.ocr import OcrGateway, OcrService
from moxtral.sources import resolve_source
from moxtral.storage import ResultStore

if TYPE_CHECKING:
    from moxtral.cli.main import AppContext


# Tests and benchmarks patch these two factories.
def create_gateway(api_key: str) -> OcrGateway:
    # The SDK import is slow. Commands that never call the API must not pay for it.
    from moxtral.mistral_client import MistralGateway

    return MistralGateway(api_key)


def create_result_store() -> ResultStore:
    return ResultStore()


def _read_schema(option: str, path: Path | None) -> str | None:
    return None if path is None else validate_options(read_option_file, option, path)


def _annotation_warning(request: OcrRequest, result: ApiResult) -> str | None:
    kinds = unusable_annotations(
        result.response,
        document=request.document_schema is not None,
        images=request.image_schema is not None,
    )
    if not kinds:
        return None
    return f"{' and '.join(kinds)} missing or not valid JSON; use --force to request it again."


@click.command(
    short_help="Extract text from documents and images.",
    epilog="\b\nExamples:\n  moxtral ocr document.pdf\n  moxtral ocr --pages 0,2-4 document.pdf\n\n"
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
    default="mistral-ocr-latest",
    show_default=True,
    help="OCR model.",
)
@click.option(
    "--pages",
    help="Zero-based page numbers or ranges, such as 0,2-4.",
)
@click.option(
    "--table-format",
    type=click.Choice(["inline", "markdown", "html"]),
    default="inline",
    show_default=True,
    help="How tables are represented in the OCR response.",
)
@click.option(
    "--extract-header",
    is_flag=True,
    help="Extract page headers.",
)
@click.option(
    "--extract-footer",
    is_flag=True,
    help="Extract page footers.",
)
@click.option(
    "--include-images",
    is_flag=True,
    help="Include extracted image data in the response.",
)
@click.option(
    "--image-limit",
    type=int,
    callback=nonnegative_integer,
    help="Maximum number of images to extract (requires --include-images or --image-schema).",
)
@click.option(
    "--image-min-size",
    type=int,
    callback=nonnegative_integer,
    help="Minimum image height and width (requires --include-images or --image-schema).",
)
@click.option(
    "--include-blocks",
    is_flag=True,
    help="Include structured OCR blocks.",
)
@click.option(
    "--confidence",
    type=click.Choice(["none", "page", "word", "block"]),
    default="none",
    show_default=True,
    help="Confidence score granularity; block needs OCR 4.1 and turns on --include-blocks.",
)
@click.option(
    "--document-schema",
    type=click.Path(path_type=Path, readable=False),
    metavar="FILE",
    help="Extract the fields of this JSON Schema file from the document. "
    "Annotated pages cost more.",
)
@click.option(
    "--document-prompt",
    help="Instructions for the document extraction (requires --document-schema).",
)
@click.option(
    "--image-schema",
    type=click.Path(path_type=Path, readable=False),
    metavar="FILE",
    help="Describe each extracted image with the fields of this JSON Schema file. "
    "Annotated pages cost more.",
)
@batch_options(stdout_help="Also write OCR Markdown to standard output.")
@global_options
@click.pass_obj
def ocr(
    context: AppContext,
    sources: tuple[str, ...],
    model: str,
    pages: str | None,
    table_format: str,
    extract_header: bool,
    extract_footer: bool,
    include_images: bool,
    image_limit: int | None,
    image_min_size: int | None,
    include_blocks: bool,
    confidence: str,
    document_schema: Path | None,
    document_prompt: str | None,
    image_schema: Path | None,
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
    """Extract readable text from local documents, images, or HTTP(S) URLs."""
    selected_table_format = None if table_format == "inline" else cast(TableFormat, table_format)
    selected_confidence = None if confidence == "none" else cast(Confidence, confidence)

    with_source = validate_options(
        ocr_request_factory,
        model=model,
        pages=pages,
        table_format=selected_table_format,
        extract_header=extract_header,
        extract_footer=extract_footer,
        include_images=include_images,
        image_limit=image_limit,
        image_min_size=image_min_size,
        include_blocks=include_blocks,
        confidence=selected_confidence,
        document_schema=_read_schema("--document-schema", document_schema),
        document_prompt=document_prompt,
        image_schema=_read_schema("--image-schema", image_schema),
        timeout_seconds=timeout,
        retries=retries,
    )

    def build_request(source_value: str) -> OcrRequest:
        return with_source(resolve_source(source_value, Operation.OCR))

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
            setup_debug_context="setting up OCR command",
            source_debug_prefix="OCR source",
            operation=Operation.OCR,
            build_request=build_request,
            request_metadata=ocr_request_metadata,
            create_service=lambda api_key: OcrService(create_gateway(api_key)),
            create_store=create_result_store,
            format_markdown=format_ocr_markdown,
            result_warning=_annotation_warning,
        ),
        output,
        dedupe,
    )
