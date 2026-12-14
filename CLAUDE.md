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
MOXTRAL_HOME=$(mktemp -d) uv run moxtral config path   # keep a manual run out of the real ~/.moxtral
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
| `cli/main.py` | Root `click.group` (`_RootGroup` redacts usage errors, maps Ctrl-C to exit 130). |
| `cli/options.py` | `AppContext` (config path, debug, consoles) and `global_options`, the `--config`/`--debug` pair every command repeats, so both work before or after the subcommand. |
| `cli/ocr.py`, `cli/transcribe.py`, `cli/config.py`, `cli/agent.py` | Click commands (`agent` prints the packaged guide/schema). |
| `cli/runner.py` | Shared options (`batch_options`), `validate_options`, and batch loop: per-source errors, lazy runtime, save, index before stdout, Markdown/NDJSON stdout, `--quiet`/`--no-save`/`--dry-run`, `not_processed` records after an abort, exit codes. |
| `cli/common.py` | Shared secret handling, error reporting, redaction. |
| `cli/interrupts.py` | `deferred_interrupt()`: holds back Ctrl-C until a block ends; a second Ctrl-C raises at once. Inside `interruptible()` the first one raises at once too. |
| `schema.py` | JSON Schema for the `--json` NDJSON records (`moxtral agent --schema`). |
| `models.py` | SDK-independent request/result types + `*_request_factory` validation. |
| `services/` | `OcrService` / `TranscriptionService` behind `*Gateway` protocols. |
| `mistral_client.py` | `MistralGateway`: the only place that touches `mistralai`, imported lazily inside `create_gateway` so non-API commands skip the SDK import cost. |
| `config.py` | `ConfigStore`: typed TOML, atomic writes, shared `create_private_directories` (`0700` on the moxtral home from first write, `0600` files). `MOXTRAL_HOME`, if set and not blank, replaces `~/.moxtral` for config, results, and index; `--config` overrides the config path alone. |
| `sources.py` | Resolves a source string to a local-file or URL `InputSource` (rejects empty local files). |
| `speakers.py` | Validates local speaker clips and rebuilds immutable PCM WAVs without ancillary metadata. |
| `formatters.py` | Result to Markdown, JSON envelopes, and `--json` NDJSON records. |
| `storage.py` | `ResultStore`: collision-safe atomic saves to `~/.moxtral/{ocr,transcriptions}/` (private `0700` dirs, `0600` files); `prepare` checks the directory before a paid call, `copy` puts a skipped duplicate's files into `--output-dir`. |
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
`--debug`, still redacted. `_RootGroup` (cli/main.py) applies the same
redaction to every Click usage error, because Click quotes rejected values.

**2. stdout vs stderr discipline.** stdout carries *only* pipe-friendly results
(rendered Markdown with `--stdout`, or NDJSON records with `--json`, which are
mutually exclusive). All progress, saved-path notices, errors, and the run
summary go to stderr (`--quiet` suppresses the non-error lines). Batch commands, `agent`,
and `config` write their results through `ConsoleBundle`
(`write_stdout`/`write_stderr`), which sanitizes on the way out. NDJSON is serialized with
`ensure_ascii=True` (`serialize_ndjson`), so sanitization is a no-op on it and
control-character injection is impossible. `cli/interrupts.deferred_interrupt()`
holds back the first Ctrl-C from the moment a paid result arrives until it is
saved, indexed, and reported, while a source's outcome and its stdout payloads
are committed (`_BatchRun._commit`), and while `_finish()` writes; a second
Ctrl-C raises at once. A Ctrl-C during the stdout write itself
(`_BatchRun._write_stdout`, inside `interruptible()`) raises at once, so a
stalled reader cannot block the user, and `_BatchRun` writes no further record,
because a record after a cut-off line would not parse.

**Stable machine contract.** The NDJSON record shapes (record builders in
`formatters.py` + `schema.py`), the error codes (`errors.error_code`), and the
exit codes (`errors.EXIT_FAILURE`/`EXIT_USAGE`/`EXIT_SETUP`/`EXIT_INTERRUPTED`
= 1/2/3/130, 0 = success) are a public contract documented by `moxtral agent`; breaking changes
require bumping the record `schema_version` (`formatters.RECORD_SCHEMA_VERSION`,
now 2; the saved envelope and the index entries keep their own 1). Keep `src/moxtral/data/agent_guide.md`
in sync when the CLI surface changes.

## Command conventions

Every command carries `@global_options` (`cli/options.py`), so `--config` and
`--debug` work before or after the subcommand. A new command adds the decorator.

The command modules share batch options via `batch_options` (`cli/runner.py`),
normalize options (`--table-format inline` and `--confidence none` become
`None`), validate the request options once through `validate_options()`, and
delegate the loop to `run_batch()`. `validate_options()` runs the
`*_request_factory` validator before any source; a bad value raises a usage
error (exit 2, no NDJSON). The factory returns a builder that adds each source.
`run_batch()` owns per-source `try/except` (a per-source failure, such as a bad
source, never stops later sources), a duplicate check (`dedupe.DedupeIndex`)
that runs before API-key and runtime setup so an all-duplicate batch needs no
key, a copy of the saved files into `--output-dir` on a duplicate skip
(`ResultStore.copy`, only from a match whose selected files are readable; if
no match has readable files, the source fails with `persistence_error`),
lazy setup for the rest (a data folder that is a file or a dangling symlink is a
setup failure, unless `--no-save`; then the API key and the runtime),
`ResultStore.prepare` once before the first paid call (not with `--no-save`),
dry-run short-circuiting (which allows `--no-save` and counts would-be duplicates
under `skipped`), recording the dedupe index before stdout emission, and the exit-code decision
(`SystemExit(EXIT_FAILURE)` on any source failure; `SystemExit(EXIT_SETUP)` on
setup failure; Ctrl-C exits `EXIT_INTERRUPTED`; skips count toward neither
successes nor failures; `config set`, `show`, and `unset` exit 3 on a broken config; `config path` only
prints the path and exits 0). After a
setup failure or Ctrl-C, `_finish()` writes one `not_processed` record per
source without an outcome, then the summary, so the summary exists after an
abort. It is missing only after a closed pipe, a failed write, or a stdout write
cut off by Ctrl-C. New request options are added to the `*_request_factory`
validators in `models.py` and echoed into `*_request_metadata()` so they land in
the saved JSON envelope, the NDJSON records, and `--dry-run` output. The metadata
is also the dedupe fingerprint, so a new key appears only when its option is used
and existing index entries still match. Annotation schemas are kept as compact JSON
text (the request stays immutable), and the metadata holds only SHA-256 digests of
schema and prompt. Option files (schemas, `--context-bias-file`) are read by
`read_option_file` (`cli/common.py`). `BatchPlan.result_warning` names what is
missing from a paid result that is still saved and indexed; `--quiet` hides it.

## Speaker references

With `--speaker`, check every recording with `require_local_path` before the
runner can echo a signed URL, even in a `not_processed` record. Keep filesystem
checks for recordings in the runner. Use `read_speakers` once per invocation.
Only `speaker_references_sha256` enters request metadata, and only on reference
requests. Preserve the digest of the name-to-clip mapping across retries.

The gateway sends clips inline and suppresses SDK debug logging and Python
warnings during reference calls. Keep error bodies, reference maps and encoded
clips out of diagnostics and results. Test with synthetic PCM and HTTPX2
`MockTransport`. Offline checks cannot establish live recognition or billing.

## Notes

- `.recall/` holds a local session log (Recall); it's gitignored, not project code.
- Design/plan docs live in `docs/superpowers/`.
- Internal package notes live in `src/moxtral/docs.md`, `src/moxtral/cli/docs.md`,
  and `src/moxtral/services/docs.md`; `pyproject.toml` excludes them from wheels
  via `wheel-exclude = ["**/docs.md"]`.
- Plain `uv build` needs `uv >= 0.13.6` (matching `uv_build>=0.13.6,<0.14.0`);
  `scripts/check.py` builds `--sdist` and `--wheel` separately.
