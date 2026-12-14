# moxtral CLI — agent usage guide

`moxtral` wraps two Mistral capabilities: `ocr` (documents/images -> Markdown/JSON)
and `transcribe` (audio -> text). Both commands share one output and error model.

## Core facts

1. Results are saved to disk by default (`.md` and `.json` under
   `~/.moxtral/ocr/` or `~/.moxtral/transcriptions/`, or `--output-dir`).
   `MOXTRAL_HOME`, if set and not blank, replaces `~/.moxtral` for config,
   results, and the index.
   Use `--no-save` with `--json`, `--stdout`, or `--dry-run` to skip saving
   files.
2. stdout carries only results: rendered Markdown with `--stdout`, or NDJSON
   records with `--json` (mutually exclusive). Progress, saved paths, errors,
   and the summary go to stderr in human-readable lines that are not a stable
   format. Parse stdout only. `--quiet` hides non-error lines on stderr.
3. Identical, recent sources are skipped for free before any API call: same
   operation, content, and request options within `--dedupe-window` days
   (default `30`), with existing files still covering this run's needs. With
   `--stdout` or `--output-dir`, those files must be readable, else an older
   match is used. With no readable match, the source is processed again.
   Only with `--output-dir` and an unreadable file that `--format` selects does
   it fail with `persistence_error` and no API call (`--force` processes it
   again).
   Skips need no API key; a run where every source is a duplicate exits `0`
   with no network calls. With `--output-dir`, a skip copies the saved files
   into that directory. `--force` bypasses (and still records the new
   result).

## Setup

API key resolution: `MISTRAL_API_KEY` environment variable, else
`~/.moxtral/config.toml` (override with `--config PATH`; it changes the
config path alone, not `MOXTRAL_HOME`).

    printf '%s\n' "$KEY" | moxtral config set api-key --stdin

Never pass the key as a CLI argument; the CLI refuses it. Without `--stdin`,
`config set api-key` fails with exit 2 when stdin is not a terminal. All output,
including `--debug` tracebacks, is redacted. `--dry-run` needs no API key and
ignores config errors.

## Commands

    moxtral [ROOT_OPTIONS] ocr [OPTIONS] SOURCE...
    moxtral [ROOT_OPTIONS] transcribe [OPTIONS] SOURCE...

`SOURCE...` mixes local paths and HTTP(S) URLs unless you use `--speaker`. Empty local files fail before
upload. Per-source failures do not stop later sources, but a setup failure
aborts the batch with exit 3. A bad option value is a usage error: it fails once
before any source, with exit 2 and no NDJSON.

Recommended agent invocation:

    moxtral ocr --json --quiet doc.pdf
    moxtral transcribe --json --quiet --diarize call.mp3

Root options: `--config PATH` and `--debug` work before or after the
subcommand (given more than once, the last `--config` wins, and the keys of
every named file stay redacted). `--version` goes before it.

`ocr` options: `--pages 0,2-4` (zero-based), `--table-format inline|markdown|html`,
`--include-images`, `--image-limit N` and `--image-min-size N` (require
`--include-images` or `--image-schema`), `--include-blocks`,
`--confidence none|page|word|block`, `--extract-header`, `--extract-footer`,
`--model` (default `mistral-ocr-latest`), `--document-schema FILE`,
`--image-schema FILE`, `--document-prompt TEXT` (requires `--document-schema`).

`transcribe` options: `--speaker NAME=FILE` (repeatable), `--diarize`, `--timestamps segment|word` (repeatable),
`--language CODE`, `--temperature FLOAT`, `--context-bias TEXT` (repeatable),
`--context-bias-file FILE` (one entry per line), `--model` (default `voxtral-mini-transcribe-3`).
Context bias entries can be terms or sentences. Voxtral 3 has no entry limit, but
the entries share the model's context window with the audio, and an oversized
request fails with HTTP 400. Voxtral 2 takes at most 100, flags and file together.
The entries are saved as given in the request metadata.
Voxtral 3 models (default) allow `--language` with `--timestamps segment`, reject
`--timestamps word`, and turn on `segment` when `--diarize` is set. Voxtral 2
models (`voxtral-mini-latest`, `voxtral-mini-2602`) reject `--language` with
`--timestamps`.

Shared options: `--json`, `--stdout`, `--quiet`, `--no-save`, `--dry-run`,
`--output-dir DIR`, `--format md|json|both` (saved files), `--timeout SECONDS`,
`--retries N` (default 3; 0 disables), `--force`, `--dedupe-window DAYS`.

## Named speakers in local recordings

Use only audio you have permission to share. Each paid call sends the recording,
names and base64 clips inline to Mistral. Names and paths can appear in shell history
and process arguments. Consider aliases. A match does not verify identity.
Both Voxtral models are in Public Preview and excluded from
[zero data retention](https://docs.mistral.ai/admin/monitor-comply/zero-data-retention).
Mistral's [privacy policy](https://legal.mistral.ai/terms/privacy-policy/) describes
30 rolling days of API abuse monitoring by default, with exceptions. Mini and Small
list at $0.21 and $0.24 per recorded hour respectively. Reference billing is
unspecified. Offline tests cover the request format. Live acceptance and matching
accuracy remain unverified.

Use local recordings only. Repeat `--speaker NAME=FILE` up to eight times.
Give each clip a unique, case-sensitive name. Spaces and Unicode work. The CLI
trims names, reserves `speaker_<digits>` for anonymous labels and splits at the
first equals sign. Each file must be a local uncompressed PCM WAV of 3 to 15
seconds inclusive, up to 8 MiB. Choose one voice with at least 85% speech.
The CLI checks the file and duration but cannot detect speech or enforce
Mistral's limit of ten speakers in the recording.

Use `voxtral-mini-transcribe-3` or `voxtral-small-transcribe-3`, or replace
the final `-3` with `-3-0` or `-latest`. The option enables diarization and
segment timestamps. Language and context bias work with it. Word timestamps
and URL sources fail before the batch starts.

    moxtral transcribe --dry-run --json --speaker Alice=alice.wav call.mp3
    moxtral transcribe --json --speaker Alice=alice.wav --speaker "Sam Lee=sam.wav" call.mp3

Every recording in the command uses the same clips. The CLI reads them once,
strips WAV metadata and keeps no voice profiles. It suppresses SDK debug logging
and Python warnings during reference calls, even with `--debug` and `MISTRAL_DEBUG=1`.
Request metadata adds only `speaker_references_sha256` for the references.
Changing a name, audio sample or pairing changes the digest. Moving a clip,
editing WAV tags or reordering flags preserves it. A keyless `--dry-run` validates
the clips and checks for duplicates without saving or sending anything.

Read returned labels in `envelope.response.segments[].speaker_id`. Anonymous
labels are valid. Missing labels or unusable segments trigger one warning per
result unless quiet. Invalid segment times make Markdown fall back to the full
text. The usual save and duplicate rules still apply.

## Structured extraction and block scores

    moxtral ocr --json --quiet --document-schema invoice.schema.json invoice.pdf
    moxtral ocr --json --quiet --image-schema chart.schema.json --image-min-size 200 report.pdf

A schema file holds a bare JSON Schema with `"type": "object"` at the top level.
moxtral adds the API wrapper in strict mode. `--document-schema` extracts fields
from the document, and `--document-prompt` adds instructions for that. It reads
the Markdown and only the first eight extracted images. `--image-schema`
describes each extracted image. It works without `--include-images`, and
`--image-min-size` and `--image-limit` choose the images.

The results are JSON strings or `null`, so parse them with `fromjson`:

- `envelope.response.document_annotation`
- `envelope.response.pages[].images[].image_annotation`

Markdown output shows them as fenced blocks. A missing or invalid
annotation writes a warning to stderr (not with `--quiet`). The source still
counts as `ok` and, unless `--no-save`, is indexed, so use `--force` to request it
again. The request metadata holds only SHA-256 digests of the schemas and the
prompt. With `--debug`, the API's reason for a rejected schema can quote the
schema. The extracted values are saved like any other result.

`--confidence block` needs OCR 4.1 and turns on `--include-blocks`. Each
`envelope.response.pages[].blocks[].confidence_scores` has
`average_content_confidence_score`, `minimum_content_confidence_score` (`null`
for a block without text) and `block_type_confidence_score`.

## --json NDJSON contract (stable, schema_version 2)

One JSON object per line on stdout, streamed per source, ASCII-encoded.
Exit 2 writes no NDJSON to stdout. Every record has `schema_version` 2, except
the saved `envelope`, which keeps `schema_version` 1. Get the full JSON Schema
with `moxtral agent --schema`.

Success:

    {"schema_version":2,"status":"ok","source":"doc.pdf",
     "envelope":{"schema_version":1,"created_at":"...","source":{...},
                 "request":{...},"response":{...},"cli_version":"..."},
     "saved":{"markdown":"/path.md","json":"/path.json"}}

Skipped (a duplicate of an existing recent result; the source is never sent
to the API). `saved` has the shape it has in an `ok` record: the copies in
`--output-dir`, or both paths `null` without it:

    {"schema_version":2,"status":"skipped","source":"a.mp3","reason":"duplicate",
     "existing":{"saved_at":"...Z","markdown":"/abs.md","json":"/abs.json",
                 "model":"voxtral-mini-transcribe-3"},
     "saved":{"markdown":"/out/a.md","json":"/out/a.json"}}

Failure (in-band; `source` is null for setup failures):

    {"schema_version":2,"status":"error","source":"bad.pdf",
     "error":{"code":"api_error","message":"...","status_code":429}}

Dry run (the `duplicate` object appears when the source would be skipped;
same shape as `existing` above):

    {"schema_version":2,"status":"dry_run","source":"doc.pdf","request":{...}}
    {"schema_version":2,"status":"dry_run","source":"doc.pdf","request":{...},
     "duplicate":{"saved_at":"...Z","markdown":"/abs.md","json":"/abs.json",
                  "model":"mistral-ocr-latest"}}

Not processed (a setup failure or Ctrl-C ended the run; one record per source
without an outcome, in input order, before the summary). `reason` is
`setup_error` or `interrupted`. Ctrl-C during an API call makes that source
`not_processed` with `interrupted`; it may have been billed. Ctrl-C after the
result arrived waits until the result is saved, indexed, and reported, so a
rerun skips it. A record and its count are written together, and Ctrl-C before
or between the final records waits until they are written. Ctrl-C while a record
is written to stdout ends the stream there, and a second Ctrl-C stops at once:

    {"schema_version":2,"status":"not_processed","source":"b.pdf","reason":"interrupted"}

Final record of a run, also after a setup failure or Ctrl-C. It is missing
after a closed pipe, a failed write to stdout, or Ctrl-C during a write to
stdout (the stream ends there, and no `not_processed` records follow). Under
`--dry-run`, would-be duplicates count under `skipped`. `not_processed` is
always present and is `0` for a completed run:

    {"schema_version":2,"status":"summary","succeeded":2,"failed":1,"skipped":0,
     "not_processed":0}

Error codes: `input_error`, `config_error`, `api_error`, `persistence_error`,
`unexpected_error`. The `error.status_code` field is always present and is
`null` when no HTTP status code applies.

## Exit codes (stable)

    0    every source succeeded or was skipped as a duplicate (or validated under --dry-run)
    1    at least one source failed (a bad source, an API error, a failed save)
    2    usage error: bad flag, bad choice, disallowed flag combination, or a bad option
         value such as --pages; no NDJSON on stdout
    3    setup failure: missing API key, unreadable config, or a data folder that is
         a file or a dangling symlink, in ocr, transcribe,
         config set, config show, and config unset (config path only prints
         the path and exits 0)
    130  Ctrl-C, in every command

## jq recipes

    # Plain OCR/transcript text from the raw API response
    moxtral transcribe --json --quiet a.mp3 | jq -r 'select(.status=="ok") | .envelope.response.text'
    moxtral ocr --json --quiet doc.pdf | jq -r 'select(.status=="ok") | .envelope.response.pages[].markdown'

    # Extracted document fields
    moxtral ocr --json --quiet --document-schema invoice.schema.json invoice.pdf | jq -c 'select(.status=="ok") | .envelope.response.document_annotation // empty | fromjson'

    # Image annotations
    moxtral ocr --json --quiet --image-schema chart.schema.json report.pdf | jq -c 'select(.status=="ok") | .envelope.response.pages[].images[] | .image_annotation // empty | fromjson'

    # Blocks with a low content score (blocks without text are left out)
    moxtral ocr --json --quiet --confidence block scan.pdf | jq -c 'select(.status=="ok") | .envelope.response.pages[].blocks[]? | select((.confidence_scores.minimum_content_confidence_score // 1) < 0.9) | {content, confidence_scores}'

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
`--include-blocks`, `--confidence` unless needed. Pages annotated with
`--document-schema` or `--image-schema` cost more than ordinary ones
(https://docs.mistral.ai/inference/pricing). Validate a batch first
with `--dry-run --json` (no network, no key; also reports would-be
duplicate skips).

The SDK retries transient failures such as HTTP 429/5xx and refused connections
with exponential backoff (`--retries`, default 3). Slow failures can exhaust the
retry budget. A timeout does not tell you whether Mistral processed the request.
