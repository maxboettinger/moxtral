# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A `moxtral` CLI wrapping Mistral OCR (documents/images → Markdown) and audio
transcription (audio → text). `src/` layout, packaged with uv_build, managed
with `uv`. Entry point: `moxtral.cli.main:cli`.

## Commands

```console
uv sync                              # install locked runtime + dev deps
uv run moxtral --help                # run the CLI in-tree
uv run --locked python scripts/check.py  # run all lint, format, type, test, lock, and build gates

uv run ruff check .                  # lint
uv run ruff format .                 # apply the formatter
uv run ty check                      # type check

uv run pytest                        # full test suite
uv run pytest tests/test_ocr_cli.py::test_name   # a single test
uv run pytest --cov=moxtral --cov-report=term-missing
```

Type checking is ty (`[tool.ty]` in pyproject.toml, `python-platform = "all"`,
includes `tests`). Every module uses `from __future__ import annotations`;
domain types are frozen, slotted dataclasses. Ruff selects
`E,F,I,UP,B,SIM,RUF,ANN,PYI` (`ANN` off in `tests/`), line length 100.

## Architecture

Strict layering, dependencies point inward. The request flow:

**CLI** (`cli/`) parses & validates → **services/** run the use case via a
`Protocol` gateway → **mistral_client.py** adapts the official `mistralai` SDK →
**formatters.py** renders Markdown, **storage.py** persists.

| Module | Role |
| --- | --- |
| `cli/main.py` | Root `click.group`; builds `AppContext` (config path, debug, consoles). |
| `cli/ocr.py`, `cli/transcribe.py`, `cli/config.py`, `cli/agent.py` | Click commands (`agent` prints the packaged guide/schema). |
| `cli/runner.py` | Shared options (`batch_options`) and batch loop: per-source errors, lazy runtime, save, index before stdout, Markdown/NDJSON stdout, `--quiet`/`--no-save`/`--dry-run`, exit codes. |
| `cli/common.py` | Shared secret handling, error reporting, redaction. |
| `schema.py` | JSON Schema for the `--json` NDJSON records (`moxtral agent --schema`). |
| `models.py` | SDK-independent request/result types + `build_*_request` validation. |
| `services/` | `OcrService` / `TranscriptionService` behind `*Gateway` protocols. |
| `mistral_client.py` | `MistralGateway`: the only place that touches `mistralai`, imported lazily inside `create_gateway` so non-API commands skip the SDK import cost. |
| `config.py` | `ConfigStore`: typed TOML, atomic writes, shared `create_private_directories` (`0700` on `~/.moxtral` from first write, `0600` files). |
| `sources.py` | Resolves a source string to a local-file or URL `InputSource` (rejects empty local files). |
| `formatters.py` | Result to Markdown, JSON envelopes, and `--json` NDJSON records. |
| `storage.py` | `ResultStore`: collision-safe atomic saves to `~/.moxtral/{ocr,transcriptions}/` (private `0700` dirs, `0600` files). |
| `dedupe.py` | `DedupeIndex`: content-addressed duplicate detection; NDJSON index under `~/.moxtral`. |
| `errors.py`, `console.py` | Translate, redact, and safely present failures. |

Services take a gateway `Protocol`, not the concrete SDK client; tests share
fakes and CLI test helpers in `tests/conftest.py` rather than mocking the
network. The command modules expose `create_gateway` and `create_result_store`
seams for the same reason. Keep SDK imports confined to `mistral_client.py` and
import it only inside `create_gateway` so commands that never call the API stay
fast.

## Two cross-cutting invariants

**1. Security boundary — everything user-facing is sanitized and redacted.**
Any string reaching the terminal or disk must pass through
`safe_terminal_text()` (cli/common.py): it strips terminal control sequences
(`sanitize_terminal_text`) *and* redacts every known secret variant. Results are
run through `redact_result()` before formatting/saving. Secrets are collected
progressively — `candidate_secrets()` (env + stored key) before setup,
then `extend_secrets()` once the real key is resolved in the runner — so
error output is always redacted even on early failures. The CLI **never** accepts
an API key as an argument (prompt, `--stdin`, or `MISTRAL_API_KEY` only).
`translate_exception()` maps external/SDK errors to safe `MoxtralError`
messages so untrusted exception text never leaks; raw detail appears only under
`--debug`, still redacted.

**2. stdout vs stderr discipline.** stdout carries *only* pipe-friendly results
(rendered Markdown with `--stdout`, or NDJSON records with `--json`, which are
mutually exclusive). All progress, saved-path notices, errors, and the run
summary go to stderr (`--quiet` suppresses the non-error lines). Batch commands
and `agent` write through `ConsoleBundle` (`write_stdout`/`write_stderr`), which
sanitizes on the way out; `config` subcommands write their plain messages, TOML,
and path to stdout with `click.echo`. NDJSON is serialized with
`ensure_ascii=True` (`serialize_ndjson`), so sanitization is a no-op on it and
control-character injection is impossible.

**Stable machine contract.** The NDJSON record shapes (record builders in
`formatters.py` + `schema.py`), the error codes (`errors.error_code`), and the
exit codes (`errors.EXIT_FAILURE`/`EXIT_USAGE`/`EXIT_SETUP` = 1/2/3, 0 =
success) are a public contract documented by `moxtral agent`; breaking changes
require bumping the record `schema_version`. Keep `src/moxtral/data/agent_guide.md`
in sync when the CLI surface changes.

## Command conventions

The command modules share batch options via `batch_options` (`cli/runner.py`),
normalize options (`--table-format inline` and `--confidence none` become
`None`), and delegate the loop to `run_batch()`. `run_batch()` owns per-source
`try/except` (a per-source failure never stops later sources, including option
validation errors from `build_*_request`), a duplicate check (`dedupe.DedupeIndex`)
that runs before API-key and runtime setup so an all-duplicate batch needs no
key, lazy API-key and runtime setup for the rest, dry-run short-circuiting
(which allows `--no-save` and counts would-be duplicates under `succeeded`),
recording the dedupe index before stdout emission, and the exit-code decision
(`SystemExit(EXIT_FAILURE)` on any source failure, `SystemExit(EXIT_SETUP)` on
setup failure with no summary record; skips count toward neither; `config`
subcommands exit 1 on a broken config). New request options are added to the
`build_*_request` validators in `models.py` and echoed into
`*_request_metadata()` so they land in the saved JSON envelope, the NDJSON
records, and `--dry-run` output.

## Notes

- `.recall/` holds a local session log (Recall); it's gitignored, not project code.
- Design/plan docs live in `docs/superpowers/`.
- Internal package notes live in `src/moxtral/docs.md`, `src/moxtral/cli/docs.md`,
  and `src/moxtral/services/docs.md`; `pyproject.toml` excludes them from wheels
  via `wheel-exclude = ["**/docs.md"]`.
- Plain `uv build` needs `uv >= 0.13.6` (matching `uv_build>=0.13.6,<0.14.0`);
  `scripts/check.py` builds `--sdist` and `--wheel` separately.
