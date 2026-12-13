# moxtral CLI — agent usage guide

`moxtral` wraps two Mistral capabilities: `ocr` (documents/images -> Markdown/JSON)
and `transcribe` (audio -> text). Both commands share one output and error model.

## Core facts

1. Results are saved to disk by default (`.md` and `.json` under
   `~/.moxtral/ocr/` or `~/.moxtral/transcriptions/`, or `--output-dir`).
   Use `--no-save` with `--json`, `--stdout`, or `--dry-run` to skip saving
   files.
2. stdout carries only results: rendered Markdown with `--stdout`, or NDJSON
   records with `--json` (mutually exclusive). Progress, saved paths, errors,
   and the summary go to stderr in human-readable lines that are not a stable
   format. Parse stdout only. `--quiet` hides non-error lines on stderr.
3. Identical, recent sources are skipped for free before any API call: same
   operation, content, and request options within `--dedupe-window` days
   (default `30`), with existing files still covering this run's needs.
   Skips need no API key; a run where every source is a duplicate exits `0`
   with no network calls. `--force` bypasses (and still records the new
   result).

## Setup

API key resolution: `MISTRAL_API_KEY` environment variable, else
`~/.moxtral/config.toml` (override with root `--config PATH`).

    printf '%s\n' "$KEY" | moxtral config set api-key --stdin

Never pass the key as a CLI argument; the CLI refuses it. All output, including
`--debug` tracebacks, is redacted. `--dry-run` needs no API key and does not
read the config file.

## Commands

    moxtral [ROOT_OPTIONS] ocr [OPTIONS] SOURCE...
    moxtral [ROOT_OPTIONS] transcribe [OPTIONS] SOURCE...

`SOURCE...` mixes local paths and HTTP(S) URLs. Empty local files fail before
upload. Per-source failures do not stop later sources, but a setup failure
aborts the batch with exit 3.

Recommended agent invocation:

    moxtral ocr --json --quiet doc.pdf
    moxtral transcribe --json --quiet --diarize call.mp3

Root options (place before the subcommand): `--config PATH`, `--debug`,
`--version`.

`ocr` options: `--pages 0,2-4` (zero-based), `--table-format inline|markdown|html`,
`--include-images`, `--image-limit N` and `--image-min-size N` (require
`--include-images`), `--include-blocks`, `--confidence none|page|word`,
`--extract-header`, `--extract-footer`, `--model` (default `mistral-ocr-latest`).

`transcribe` options: `--diarize`, `--timestamps segment|word` (repeatable),
`--language CODE`, `--temperature FLOAT`, `--context-bias TEXT` (repeatable),
`--model` (default `voxtral-mini-transcribe-3`).
Voxtral 3 models (default) allow `--language` with `--timestamps segment`, reject
`--timestamps word`, and turn on `segment` when `--diarize` is set. Voxtral 2
models (`voxtral-mini-latest`, `voxtral-mini-2602`) reject `--language` with
`--timestamps`.

Shared options: `--json`, `--stdout`, `--quiet`, `--no-save`, `--dry-run`,
`--output-dir DIR`, `--format md|json|both` (saved files), `--timeout SECONDS`,
`--retries N` (default 3; 0 disables), `--force`, `--dedupe-window DAYS`.

## --json NDJSON contract (stable, schema_version 1)

One JSON object per line on stdout, streamed per source, ASCII-encoded.
Exit 2 writes no NDJSON to stdout. Get the full JSON Schema with
`moxtral agent --schema`.

Success:

    {"schema_version":1,"status":"ok","source":"doc.pdf",
     "envelope":{"schema_version":1,"created_at":"...","source":{...},
                 "request":{...},"response":{...},"cli_version":"..."},
     "saved":{"markdown":"/path.md","json":"/path.json"}}

Skipped (a duplicate of an existing recent result; the source is never sent
to the API):

    {"schema_version":1,"status":"skipped","source":"a.mp3","reason":"duplicate",
     "existing":{"saved_at":"...Z","markdown":"/abs.md","json":"/abs.json",
                 "model":"voxtral-mini-transcribe-3"}}

Failure (in-band; `source` is null for setup failures):

    {"schema_version":1,"status":"error","source":"bad.pdf",
     "error":{"code":"api_error","message":"...","status_code":429}}

Dry run (the `duplicate` object appears when the source would be skipped;
same shape as `existing` above):

    {"schema_version":1,"status":"dry_run","source":"doc.pdf","request":{...}}
    {"schema_version":1,"status":"dry_run","source":"doc.pdf","request":{...},
     "duplicate":{"saved_at":"...Z","markdown":"/abs.md","json":"/abs.json",
                  "model":"mistral-ocr-latest"}}

Final record of a completed run (omitted after a setup failure, Ctrl-C, or a
closed pipe; under `--dry-run`, would-be duplicates count toward `succeeded`
instead of `skipped`):

    {"schema_version":1,"status":"summary","succeeded":2,"failed":1,"skipped":0}

Error codes: `input_error`, `config_error`, `api_error`, `persistence_error`,
`unexpected_error`. The `error.status_code` field is always present and is
`null` when no HTTP status code applies.

## Exit codes (stable)

    0  every source succeeded or was skipped as a duplicate (or validated under --dry-run)
    1  at least one source failed, including per-source option errors from request validation
    2  Click usage error (bad flag, bad choice, or disallowed flag combination); no NDJSON on stdout
    3  setup failure in ocr or transcribe (missing API key or unreadable config; config subcommands exit 1)

## jq recipes

    # Plain OCR/transcript text from the raw API response
    moxtral transcribe --json --quiet a.mp3 | jq -r 'select(.status=="ok") | .envelope.response.text'
    moxtral ocr --json --quiet doc.pdf | jq -r 'select(.status=="ok") | .envelope.response.pages[].markdown'

    # Collect failures with codes
    ... | jq -c 'select(.status=="error") | {source, code: .error.code}'

    # Batch outcome
    ... | jq 'select(.status=="summary")'

## Cost and scope control

Duplicate skipping is the headline cost control: rerunning the same
operation on unchanged content with unchanged options inside the
`--dedupe-window` (default 30 days) is skipped before any API call, for
free. Reach for `--force` to deliberately reprocess (e.g. after an upstream
model update) and `--dedupe-window DAYS` to shrink or widen the recency
window.

OCR bills per page: restrict with `--pages`, and avoid `--include-images`,
`--include-blocks`, `--confidence` unless needed. Validate a batch first
with `--dry-run --json` (no network, no key; also reports would-be
duplicate skips).

Transient failures that fail fast (HTTP 429/5xx, refused connections) are
retried with exponential backoff (`--retries`, default 3). Slow failures
(e.g. timeouts) exhaust the retry budget and are not retried — but a
request that never succeeded is never billed.
