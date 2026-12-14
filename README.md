# moxtral

[![CI](https://github.com/maxboettinger/moxtral/actions/workflows/ci.yml/badge.svg)](https://github.com/maxboettinger/moxtral/actions/workflows/ci.yml)
[![Release](https://github.com/maxboettinger/moxtral/actions/workflows/release.yml/badge.svg)](https://github.com/maxboettinger/moxtral/actions/workflows/release.yml)
[![PyPI](https://img.shields.io/pypi/v/moxtral)](https://pypi.org/project/moxtral/)
[![Python versions](https://img.shields.io/pypi/pyversions/moxtral)](https://pypi.org/project/moxtral/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**A modern command-line interface for [Mistral OCR](https://docs.mistral.ai/studio-api/document-processing/basic_ocr) and [Voxtral audio transcription](https://docs.mistral.ai/studio-api/audio/speech_to_text/offline_transcription).**

> **Powered by [Mistral AI](https://mistral.ai)** — moxtral is an independent,
> open-source CLI built on the official Mistral AI platform APIs (Mistral OCR
> for documents, Voxtral for audio). It is **not affiliated with, endorsed by,
> or sponsored by Mistral AI.** See
> [About the name & trademarks](#about-the-name--trademarks).

Turn PDFs and images into structured Markdown, and turn audio into text — from
your terminal, in one command. Point it at a local file or a public URL; it
saves durable Markdown and JSON, processes batches, and keeps progress output
cleanly separated from pipe-friendly results.

```console
moxtral ocr report.pdf
moxtral transcribe interview.mp3
```

---

## Highlights

- **Two capabilities, one tool** — document OCR and speech-to-text behind a
  single `moxtral` command.
- **Local files or public URLs** — OCR sends local files as base64 data URLs and
  transcription uploads them as files; public HTTP(S) URLs are passed through.
- **Durable results** — every run saves timestamped Markdown and a stable JSON
  envelope you can diff, re-render, or feed to other tools.
- **Batch-friendly** — pass many sources at once; one failure never discards the
  successful results.
- **Skips duplicate work** — rerunning the same source with the same options
  within a recency window costs nothing: the CLI detects it and skips the API
  call; `--force` overrides.
- **Pipe-clean output** — Markdown goes to stdout on request; progress, paths,
  and errors stay on stderr.
- **Agent-ready** — `--json` streams stable NDJSON records for machine
  consumption, exit codes are documented and stable, and `moxtral agent`
  prints a compact usage guide and output schema for LLM agents.
- **Secure by default** — API keys are never passed as CLI arguments, are
  redacted from all output (including tracebacks), and are stored with
  restrictive file permissions.

## Requirements

- Python 3.11 or newer
- A [Mistral API key](https://console.mistral.ai/)

---

## Quickstart

**1. Install** from [PyPI](https://pypi.org/project/moxtral/) as an isolated
command with [uv](https://docs.astral.sh/uv/) (or
[pipx](https://pipx.pypa.io/)):

```console
uv tool install moxtral          # or: pipx install moxtral
```

Update later with `uv tool upgrade moxtral` (or `pipx upgrade moxtral`).

To install from source instead (e.g. to try unreleased changes):

```console
git clone https://github.com/maxboettinger/moxtral.git
uv tool install --reinstall --force ./moxtral
```

Then verify the installation:

```console
uv tool list          # the `moxtral` executable must be listed under `moxtral`
moxtral --version     # print the installed version
moxtral --help        # must show: agent, config, ocr, transcribe
```

> **Note:** don't confuse this tool with the PyPI package named `mistral`
> (OpenStack Mistral, a workflow service unrelated to Mistral AI) or with
> Mistral AI's own coding-agent CLI (`vibe`).

**2. Store your API key** (hidden, confirmed prompt):

```console
moxtral config set api-key
```

**3. Run it:**

```console
# Extract text from a PDF or image
moxtral ocr report.pdf

# Transcribe audio
moxtral transcribe interview.mp3
```

Results are saved to `~/.moxtral/ocr/` and `~/.moxtral/transcriptions/` as both
Markdown and JSON. Add `--stdout` to also print the Markdown for piping:

```console
moxtral ocr report.pdf --stdout | glow -
```

That's the whole loop. The sections below add detail as you need it.

---

## Usage

### OCR

Process a local PDF or image, or a publicly accessible URL:

```console
moxtral ocr report.pdf
moxtral ocr https://example.com/report.pdf
```

> Public URLs must be directly reachable by Mistral. Local files are read and
> sent as base64 data URLs. Local files are limited to 50 MB (they are sent
> inline as base64); larger documents should be hosted at a URL.

Common options:

```console
moxtral ocr report.pdf \
  --pages 0,2-4 \
  --table-format markdown \
  --extract-header \
  --extract-footer \
  --include-images --image-limit 20 --image-min-size 100 \
  --include-blocks \
  --confidence word
```

| Option | Description |
| --- | --- |
| `--pages TEXT` | Zero-based page numbers and ascending ranges, e.g. `0,2-4`. |
| `--table-format inline\|markdown\|html` | Table representation. Default: `inline`. |
| `--extract-header` / `--extract-footer` | Return those regions separately. |
| `--include-images` | Request base64 image data. |
| `--image-limit N` / `--image-min-size N` | Bound returned images (require `--include-images`; nonnegative). |
| `--include-blocks` | Request structured blocks and bounding boxes. |
| `--confidence none\|page\|word` | Confidence detail level. |
| `--model TEXT` | OCR model. Default: `mistral-ocr-latest`. |
| `--timeout SECONDS` | Positive request timeout. Default: `300`. |
| `--retries N` | Retry attempts for rate-limited, server-error, and connection failures, with exponential backoff. Default: `3`; `0` disables. |

Some options depend on model capabilities — see the
[official OCR documentation](https://docs.mistral.ai/studio-api/document-processing/basic_ocr).

### Transcription

Transcribe a local audio file or a public audio URL:

```console
moxtral transcribe interview.mp3
moxtral transcribe https://example.com/interview.mp3
```

Request speaker labels, contextual hints, and timestamps:

```console
moxtral transcribe interview.mp3 \
  --temperature 0.2 \
  --diarize \
  --context-bias Mistral --context-bias Voxtral \
  --timestamps segment
```

| Option | Description |
| --- | --- |
| `--language CODE` | Source language code. |
| `--temperature FLOAT` | Sampling temperature; must be finite. |
| `--diarize` | Request speaker identification. |
| `--context-bias TEXT` | Contextual hint; repeatable, up to 100 values. |
| `--timestamps segment\|word` | Repeatable; duplicates ignored. |
| `--model TEXT` | Transcription model. Default: `voxtral-mini-transcribe-3`. |
| `--timeout SECONDS` | Positive request timeout. Default: `300`. |
| `--retries N` | Retry attempts for rate-limited, server-error, and connection failures, with exponential backoff. Default: `3`; `0` disables. |

**Model families** — the rules depend on the model:

| Family | Models | Rules | Price |
| --- | --- | --- | --- |
| Voxtral 3 | `voxtral-mini-transcribe-3` (default), `voxtral-small-transcribe-3` | `--language` with `--timestamps segment` is allowed; `--timestamps word` is rejected; `--diarize` implies `--timestamps segment`. | mini $0.0035/min, small $0.004/min |
| Voxtral 2 | `voxtral-mini-latest`, `voxtral-mini-2602` | `--language` and `--timestamps` cannot be combined; `--timestamps word` is supported. | $0.003/min |

---

## Results & batch processing

Both commands share these output options:

| Option | Description |
| --- | --- |
| `--format md\|json\|both` | Which formats to save. Default: `both`. |
| `--output-dir DIRECTORY` | Override the default result directory. A duplicate skip copies the saved files here. |
| `--stdout` | Also write rendered Markdown to standard output. |
| `--json` | Write NDJSON result records to standard output (one per source; mutually exclusive with `--stdout`). |
| `--quiet` | Suppress progress and summary lines on stderr (errors still shown). |
| `--no-save` | Skip saving result files. Requires `--json` or `--stdout`, except with `--dry-run`. |
| `--dry-run` | Validate sources and options without calling the API — no key needed. |
| `--force` | Process a source even if an identical recent result already exists. |
| `--dedupe-window DAYS` | Look-back window for duplicate detection. Default: `30`. |

**Where results go.** By default, into per-command directories, named with a UTC
timestamp followed by the original source filename:

```text
~/.moxtral/ocr/20260703T121314.123456Z-report.pdf.md
~/.moxtral/ocr/20260703T121314.123456Z-report.pdf.json
~/.moxtral/transcriptions/...
```

- **Markdown** contains provenance and readable page or transcript content.
- **JSON** is a stable envelope: `schema_version`, `created_at`, source metadata,
  request options, the complete API response, and `cli_version`.

**Batch processing.** Pass multiple local files and URLs to process them
sequentially. Empty local files fail before upload:

```console
moxtral ocr chapter-1.pdf chapter-2.pdf https://example.com/appendix.pdf
moxtral transcribe part-1.mp3 part-2.mp3
```

A failure for one source does not discard successful results or stop later
sources, while a setup failure aborts the batch with exit code 3. Ctrl-C aborts
it with exit code 130. The final summary reports successes, failures, skips, and
sources that were not processed after an abort, and any failure produces a
nonzero exit status. With `--stdout` and multiple successes, Markdown documents
are separated by a horizontal rule.

**Duplicate skipping.** Before calling the API, each source is checked against
a local index of prior results and skipped if an identical, recent one already
exists — no charge, no network call:

- **Content** matches by SHA-256 of a local file's bytes (renames don't
  matter; different bytes never match) or by the literal value of a URL
  source (by its SHA-256 if the URL contains a known API key).
- **Options** must match too: the same model, language, diarization,
  timestamps, pages, table format, and other request options (`--timeout` and
  `--retries` are ignored).
- **Recency**: the existing result must be within `--dedupe-window DAYS`
  (default `30`).
- **Coverage**: the existing files must still be on disk and satisfy this
  run's `--format`/`--stdout` needs — a Markdown-only save doesn't dedupe a
  run that also needs the JSON envelope. With `--stdout` or `--output-dir`, the
  files this run uses must also be readable; otherwise the next older match is
  used. Without one, the source is processed again, except that `--output-dir`
  fails it with `persistence_error` and no API call when a file `--format`
  selects is unreadable; `--force` processes it again.

A skip prints `Skipping duplicate: SOURCE (existing result from TIMESTAMP;
use --force to reprocess).` plus one `Existing: PATH` line per artifact on
stderr, re-emits the saved Markdown under `--stdout`, and writes a
`status: "skipped"` record under `--json`. With `--output-dir`, the skip copies
the saved files that `--format` selects into that directory and prints a `Saved:`
line for each. A regular file of that name with the same content counts as the
copy; a symlink or another file type there is a collision. A failed copy fails the source. Pass `--force` to reprocess regardless (this still
records the new result). `--dry-run` runs the same check for free and reports
what it *would* skip, counting would-be duplicates under `skipped` in the
dry-run summary. Duplicate checks need no API key, so a run
where every source is a duplicate exits `0` without ever resolving a key.

The index lives at `~/.moxtral/index.ndjson` (`index.ndjson` in `MOXTRAL_HOME`
if set; created automatically, `0600`,
best-effort — a read/write problem falls back to processing normally with a
warning) and is never written to with `--no-save`. A result saved to a path that
contains a known API key is not indexed.

---

## Machine-readable output & agents

With `--json`, each command streams one NDJSON record per source to stdout.
`status: "ok"` records carry the full result envelope and saved paths,
`status: "skipped"` records report a duplicate that was skipped instead of
billed (with the existing saved paths, the timestamp, and `saved`, the copies in
`--output-dir`), failures appear in-band as `status: "error"` records with
stable error codes (`input_error`, `config_error`, `api_error`,
`persistence_error`, `unexpected_error`), and a run ends with a
`status: "summary"` record. After a setup failure or Ctrl-C, one
`status: "not_processed"` record per source without an outcome comes first, with
reason `setup_error` or `interrupted`. A source whose API call Ctrl-C ended may
have been billed. Ctrl-C after the result arrived waits until the result is
saved, indexed, and reported, so a rerun skips it; Ctrl-C before or between the
final records waits until they are written; Ctrl-C while a record is written to
stdout ends the stream there; a second Ctrl-C stops at once. The summary is
missing after a closed pipe, a failed write to stdout, or Ctrl-C during a write
to stdout. Every record has `schema_version` 2; the saved envelope keeps
`schema_version` 1. Output is ASCII-encoded, so it is immune to
terminal-control injection and always parses. Stderr lines are for humans and
are not a stable format; scripts and agents should parse stdout only:

```console
moxtral ocr --json --quiet report.pdf \
  | jq -r 'select(.status=="ok") | .envelope.response.pages[].markdown'
```

Exit codes are part of the stable contract:

| Code | Meaning |
| --- | --- |
| `0` | Every source succeeded or was skipped as a duplicate (or validated under `--dry-run`). |
| `1` | At least one source failed. |
| `2` | Usage error: a bad flag, choice, or flag combination, or a bad option value such as `--pages` or an incompatible `--timestamps`. It fails once before any source and writes no NDJSON to stdout. |
| `3` | Setup failure: missing API key, unreadable config, or a data folder (`MOXTRAL_HOME` or `~/.moxtral`) that is a file or a dangling symlink, in `ocr`, `transcribe`, `config set`, `config show`, and `config unset`. `config path` only prints the path and exits 0. `--dry-run` needs no API key and ignores config errors. |
| `130` | Ctrl-C, in every command. |

For LLM agents and other tooling, `moxtral agent` prints a compact usage guide
and `moxtral agent --schema` prints the JSON Schema for the NDJSON records.
Use `--dry-run --json` to validate a batch without an API key or network
calls — it also reports sources that would be skipped as duplicates.

---

## Configuration

### API key

The key is resolved from `MISTRAL_API_KEY` first, then the stored config.

Store it via a hidden, confirmed prompt:

```console
moxtral config set api-key
```

For automation, pass a single line over stdin (no echo, not in the arg list).
Without `--stdin`, `config set api-key` fails with exit 2 when stdin is not a
terminal:

```console
read -r -s MISTRAL_KEY
printf '%s\n' "$MISTRAL_KEY" | moxtral config set api-key --stdin
unset MISTRAL_KEY
```

Or override per-invocation with the environment variable:

```console
MISTRAL_API_KEY="..." moxtral ocr report.pdf
```

Inspect or change the stored configuration without exposing the key:

```console
moxtral config show
moxtral config path
moxtral config unset api-key
```

### Config file

The default path is `~/.moxtral/config.toml`. On POSIX systems the CLI creates
`~/.moxtral` and its default subdirectories with mode `0700` on first write (and
repairs broader permissions on `~/.moxtral`), creates config, result, and index
files with mode `0600`, and writes config updates atomically. The key is stored
as **plaintext**, so protect the account and any backups that contain this file.

Select a different file with the `--config` option, before or after the
subcommand. Given more than once, the last `--config` is used, and the keys of
every named file stay redacted:

```console
moxtral --config ./private-config.toml config set api-key
moxtral config set api-key --config ./private-config.toml
```

Set `MOXTRAL_HOME` to use another directory in place of `~/.moxtral` for the
config file, results, and index. A blank value is ignored, and a relative value
is taken from the current directory. `--config` still overrides the config path
alone. Directories that moxtral creates get mode `0700`; an existing directory
named by `MOXTRAL_HOME` keeps its permissions.

### Shell completion

Click provides tab completion for commands and options. Add the line for
your shell to its startup file:

```console
eval "$(_MOXTRAL_COMPLETE=zsh_source moxtral)"     # ~/.zshrc
eval "$(_MOXTRAL_COMPLETE=bash_source moxtral)"    # ~/.bashrc
_MOXTRAL_COMPLETE=fish_source moxtral | source     # ~/.config/fish/config.fish
```

---

## Errors, debugging & security

Expected input, configuration, network, API, and persistence failures are
reported concisely, without a traceback. Add the `--debug` flag, before or after
the command, to include diagnostic tracebacks:

```console
moxtral --debug transcribe interview.mp3
moxtral transcribe interview.mp3 --debug
```

Transient failures that fail fast — HTTP 429 rate limits, 5xx server errors,
refused connections — are retried automatically with exponential backoff
(`--retries`, default 3). Requests that fail slowly (e.g. timeouts) exhaust
the retry budget and are not retried. A request that never succeeded is
never billed.

Security properties:

- The CLI **never** accepts an API key as a command-line value. Use the hidden
  prompt, `--stdin`, or `MISTRAL_API_KEY`.
- Known API keys are **redacted** from terminal output and persisted results,
  including debug output.
- Avoid embedding credentials in source URLs — URLs are recorded as result
  provenance.

---

## About the name & trademarks

moxtral (**M**istral **O**CR + Vo**xtral**) is an independent, open-source
project. It is not affiliated with, endorsed by, or sponsored by Mistral AI.
"Mistral", "Mistral OCR", and "Voxtral" are trademarks of their respective
owner and are used here only to identify the APIs this tool talks to.

The CLI deliberately does not claim the bare `mistral` command: that name
belongs to other projects (the OpenStack Mistral client on PyPI installs a
`mistral` executable) and plausibly to Mistral AI's own tooling in the future
(their coding agent currently installs `vibe`). `moxtral` installs alongside
all of them without conflict.

> Historical note: this project was named `mistral-cli` (command `mistral`)
> up to version 0.3.0.

---

## Development

Install locked runtime and development dependencies (plain `uv build` requires
`uv >= 0.13.6`):

```console
uv sync
uv run moxtral --help
```

Run all quality gates with one command:

```console
uv run --locked python scripts/check.py
```

This runs `ruff check .`, `ruff format --check .`, `ty check`, `pytest`,
`uv lock --check`, `uv build --sdist`, and `uv build --wheel` in CI order. CI
runs the same checks with `uv sync --locked` and `uv build`. For a local
coverage report, run `uv run pytest --cov=moxtral --cov-report=term-missing`.

### Releasing

Releases are fully automated via
[Trusted Publishing](https://docs.pypi.org/trusted-publishers/) (OIDC — no
API tokens). Every push to `main` checks whether the `pyproject.toml`
version already has a `v<version>` tag; if not, it runs the full CI matrix,
publishes to PyPI, and then tags the commit and creates a GitHub release
with the built artifacts. So a release is just a version bump:

```console
uv version --bump minor          # or: patch / major — updates pyproject.toml + uv.lock
# update CHANGELOG.md, then:
git commit -am "release: v$(uv version --short)"
git push
```

The tag is created only after a successful PyPI upload, so a failed release
leaves nothing tagged and simply retries on the next push (or via a manual
re-run of the workflow).

### Architecture

The package uses a `src/` layout with clear boundaries between the CLI surface,
domain models, use cases, and the SDK adapter:

| Module | Responsibility |
| --- | --- |
| `cli/` | Click commands, root options (`options.py`), shared batch options and loop (`runner.py`), and sanitized console reporting. |
| `models.py` | SDK-independent request and result types. |
| `services/` | OCR and transcription use cases behind gateway protocols. |
| `mistral_client.py` | Adapter for the official Mistral Python SDK, imported lazily inside `create_gateway` to keep non-API startup fast. |
| `config.py` | Typed TOML configuration and secure atomic writes. |
| `sources.py` | Resolves local files and URLs into request inputs. |
| `formatters.py` | Renders Markdown and builds JSON envelopes and `--json` NDJSON records. |
| `schema.py` | JSON Schema for `--json` NDJSON records (`moxtral agent --schema`). |
| `storage.py` | Persists collision-safe output atomically. |
| `dedupe.py` | Content-addressed duplicate detection via `index.ndjson` in the moxtral home. |
| `errors.py`, `console.py` | Translate, redact, and safely present failures. |

The request flow starts in **CLI** (option parsing and validation), passes
through **services** (use cases behind gateway protocols) and
**mistral_client** (SDK calls), and ends in **formatters** and **storage**
(rendering and persistence). Tests share fake gateways and CLI test helpers in
`tests/conftest.py` to cover command behavior, mapping, formatting,
configuration, security boundaries, and persistence.

See [CHANGELOG.md](CHANGELOG.md) for release history.

---

## References

- [Mistral OCR](https://docs.mistral.ai/studio-api/document-processing/basic_ocr)
- [Mistral offline transcription](https://docs.mistral.ai/studio-api/audio/speech_to_text/offline_transcription)
- [Mistral audio transcription endpoint](https://docs.mistral.ai/api/endpoint/audio/transcriptions)
- [Click documentation](https://click.palletsprojects.com/)
