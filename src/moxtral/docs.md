# Noridoc: moxtral

Path: @/src/moxtral

### Overview

The complete implementation of `moxtral`, a Python 3.11+ command-line tool
that wraps the Mistral API for two use cases — OCR (document/image text
extraction) and audio transcription. It is distributed as the `moxtral` console
command whose entry point is `moxtral.cli.main:cli` (see
[`pyproject.toml`](../../pyproject.toml)). `__main__.py` provides the same entry
via `python -m moxtral`, and `__init__.py` exposes `__version__` resolved
from installed package metadata.

### How it fits into the larger codebase

The package is a layered hexagonal-style design where dependencies point inward
and only one module touches the vendor SDK:

```
        cli/ (Click commands, redaction, console)
          │  builds request objects, injects gateways;
          │  consults dedupe.py before this pipeline runs
          ▼
   services/ (OcrService / TranscriptionService)
          │  call a narrow gateway Protocol
          ▼
 mistral_client.py  ── the ONLY importer of `mistralai`
          │  returns plain-JSON mappings
          ▼
     ApiResult ──▶ formatters.py ──▶ storage.py (durable .md/.json)
                                          │
                                          ▼
                                    dedupe.py (records the save in
                                    ~/.moxtral/index.ndjson)

 supporting: models.py (types + validation), sources.py (input resolution),
             config.py (TOML + key resolution), errors.py + console.py (safe I/O)
```

Command modules in [`cli/`](cli/docs.md) orchestrate the flow; [`services/`](services/docs.md)
sit behind gateway protocols; `mistral_client.py` is the adapter. This isolation
is what lets the entire test suite run without live API calls by substituting
fake gateways.

### Core Implementation

Everything the internal code passes around is defined in
[`models.py`](models.py): the frozen `InputSource`, `OcrRequest`,
`TranscriptionRequest`, and the pivotal `ApiResult`/`SavedResult`, none of which
depend on Click or the SDK. The `ocr_request_factory` / `transcription_request_factory`
validators are the single validation gate. Each validates the options once and
returns a builder that adds the source, so a bad option fails before any source.
They normalize page ranges, enforcing the `--language`/`--timestamps`
incompatibility on Voxtral 2 models (Voxtral 3 allows `segment` with language
and rejects `word`), de-duplicating timestamp granularities, limiting
context-bias to 100 entries on Voxtral 2, turning on `include_blocks` for
`block` confidence, checking annotation schemas and keeping them as compact JSON
text, converting `--timeout` seconds to the SDK's `timeout_ms`, and rejecting a
negative `retries` (default `DEFAULT_RETRIES = 3`). `retries` is echoed into
`ocr_request_metadata()`/ `transcription_request_metadata()` alongside the other
saved options. Annotation schemas and the prompt appear there only as SHA-256
digests, and only when used, so that requests without them keep their
fingerprint.

[`speakers.py`](speakers.py) checks names, file sizes, PCM WAV structure and
duration before rebuilding the clips without ancillary chunks. Each frozen
`SpeakerReference` holds a name and clean WAV bytes. Both stay out of its repr.
For the recorded Voxtral 3 models, references imply diarization and segment
timestamps. Only these requests add `speaker_references_sha256`, the SHA-256
digest of a compact, sorted ASCII JSON map of names to clean WAV SHA-256 digests.
This keeps file paths and names out of the request metadata and the index.

`sources.py` resolves each raw argument into an `InputSource` for a given
`Operation`: Windows drive paths and scheme-less values become local files
(validated as readable, non-empty regular files); `http`/`https` values become
URLs; empty strings and other schemes are rejected. It also sanitizes the
derived filename and decides the OCR variant (`image_url` vs `document_url`)
from MIME type or URL suffix.

`mistral_client.MistralGateway` maps a request to SDK kwargs, opens the client
per call (it decodes the schemas into the strict `json_schema` wrapper and
always sends `include_blocks`, because the SDK default changed), and —
critically — converts the SDK response into a strict plain-JSON mapping via
`model_dump(mode="json", exclude_unset=True)` plus recursive validation, so no
SDK object ever escapes this module. Local OCR files are base64 data URLs; local
transcription files are streamed as open binary handles with their filename; URL
sources use the SDK's `file_url`. It is also the only place that maps the domain
`retries` count onto the SDK's retry behavior: `_retry_config()` converts an
attempt count into the SDK's time-budgeted exponential-backoff
`RetryConfig`/`BackoffStrategy` (there's no attempt-count knob, only a
`max_elapsed_time` budget), returning `None` — and omitting the `retries` kwarg
entirely — when the request's `retries` is `0`. Retries cover HTTP 429/5xx and
connection and timeout failures.

For reference calls the gateway encodes the clips as base64 in one multipart
field. It sets a no-op tracer on each reference client, even when the SDK uses
global telemetry by default. It serializes reference calls because it suppresses
logging and Python warnings across the process until the call ends.

If only the segments fail SDK validation on HTTP 200, the gateway validates
the other fields with the SDK and requires nonblank transcript text. It keeps
the original JSON for saving and duplicate detection without another request.
Both response paths remove echoed reference maps and redact encoded clips in
keys and values. The filter recognizes standard and URL-safe base64 tokens
starting with the 16 characters that encode the clip's RIFF header.
Other errors retain only safe categories and status codes.
Markdown prefers `speaker_id` and escapes label punctuation in reference mode.
The response keeps the original labels.

`formatters.py` deterministically renders `ApiResult` to Markdown (provenance
header + per-page or per-segment content, plus fenced annotation blocks), builds
`--json` NDJSON records (`RECORD_SCHEMA_VERSION = 2`: `ok`, `error`, `dry_run`,
`skipped` with `saved`, `not_processed`, and `summary` with `not_processed`),
and builds the stable JSON envelope (`schema_version`, `created_at`, `source`,
`request`, `response`, `cli_version`), omitting internal/secret-like request
keys and escaping DEL and C1 control characters in saved JSON. `storage.py`
writes those bytes atomically and collision-safely with UTC-timestamped
filenames.

`dedupe.py` gives each request a content-addressed identity: `content_key()`
hashes a local file's bytes (`sha256:<hex>`) or keys a URL source by its
literal value (by the URL's hash, `url-sha256:<hex>`, when it contains a known
key), and `request_fingerprint()` hashes the same
`*_request_metadata()` used for the JSON envelope (minus `timeout_ms` and
`retries`, with `timestamps` order-normalized so flag order never defeats a
match) — retry count is an execution detail, not part of a request's identity.
`DedupeIndex.lookup()` / `.record()` read and append the append-only
`index.ndjson` in the moxtral home (`~/.moxtral` by default) that the batch runner in [`cli/`](cli/docs.md) uses
to skip duplicates and then record new results. `lookup()` takes an `accept`
predicate: a rejected newest entry leaves the older ones in play, so an unreadable
newest file does not hide an older result under `--stdout` or `--output-dir`. `.record()` redacts known keys
from every descriptive field. It writes no entry, and raises `OSError`, when an
artifact path contains a known key.

### Things to Know

Several invariants are enforced structurally across this package:

- **Package name vs. module names**: the distribution/import package, console
  script, and data directory are `moxtral` (renamed from `mistral-cli` for
  0.4.0 — the bare `mistral` script collided with OpenStack's
  `python-mistralclient`, and the old name implied official affiliation with
  Mistral AI). Names that refer to the vendor API rather than the tool itself
  were deliberately left unrenamed: [`mistral_client.py`](mistral_client.py),
  `MistralGateway`, the `MISTRAL_API_KEY` env var, the `mistralai` SDK
  dependency, and the vendor model IDs (`mistral-ocr-latest`,
  `voxtral-mini-transcribe-3` as the default transcription model, and
  `voxtral-mini-latest` for Voxtral 2).
- **Timezone-aware timestamps**: `ApiResult.__post_init__` rejects naive
  datetimes, and both the service clock and storage clock produce UTC. Filenames
  use `YYYYMMDDTHHMMSS.ffffffZ-<source filename>`.
- **Secret handling** is defense-in-depth: keys are never accepted as CLI
  arguments (only hidden prompt, `--stdin`, or `MISTRAL_API_KEY`, with env taking
  precedence over stored config in [`config.py`](config.py); a piped stdin without
  `--stdin` is refused); results are scrubbed
  by `redact_result` before formatting/saving; and every terminal write passes
  through `safe_terminal_text` which both strips ANSI/control sequences
  ([`console.py`](console.py)) and redacts known secrets ([`errors.py`](errors.py)),
  including debug tracebacks.
- **Moxtral home**: `MOXTRAL_HOME`, if set and not blank, replaces `~/.moxtral` for
  the config file, results, and index (a relative value is taken from the current
  directory). `--config` overrides the config path alone.
- **Config safety**: `config.py` creates directories with mode `0700` via
  `create_private_directories` (shared by `storage.py` and `dedupe.py` so
  the moxtral home is `0700` from the first write and broader permissions on a
  default `~/.moxtral` are repaired; an existing `MOXTRAL_HOME` directory keeps
  its permissions), writes the file `0600` through a same-directory temp file + atomic
  `os.replace`, parses TOML strictly, and rejects unknown keys on load. The key
  is still stored as plaintext. `ConfigStore.stored_api_keys()` reads the key
  alone, so redaction works even when another field of the file is invalid. From
  a file that is not valid TOML it recovers every `api_key` line with a basic or
  literal string, for redaction only.
- **Atomic, non-clobbering persistence**: `storage.py` writes full content to a
  private temp file (`mkstemp`, `fsync`) in the destination directory, then
  `os.link`s it to each final name; `os.link` fails atomically on `FileExistsError`
  if the name is taken, so there's no separate existence check, lock file, or
  rename step. On collision it unlinks the sibling links/temp files created for
  that attempt and retries with an incrementing `-N` suffix. This gives the same
  two guarantees as before with less machinery: a file is never overwritten
  (enforced by `os.link`'s atomicity), and a visible file is always complete
  (enforced by writing + fsyncing before it's ever linked into a visible name).
  `ResultStore.prepare()` proves the result directory takes files and hard links
  before a paid call, and `ResultStore.copy()` puts the files of a skipped
  duplicate into `--output-dir` the same way: a regular file of that name with
  the same content counts as the copy, anything else takes the next `-N` suffix,
  and the names are fitted to the name limit as `save` fits them.
- **Best-effort duplicate index**: `dedupe.py`'s `index.ndjson` in the moxtral home is
  append-only (`O_APPEND` + `fsync`, mode `0600`, locked during an append on
  POSIX, waiting at most two seconds for another process; a line that was cut off is closed by the next append); a missing file
  means no duplicates, corrupt or unrecognized lines are ignored on read, and any
  `OSError` on lookup or record degrades to a stderr warning instead of
  failing the run. `--no-save` runs never write to it.
- **Error translation** in `errors.py` maps SDK/network/HTTP failures to concise
  domain messages (`ApiError`, `ConfigError`, `InputError`, `PersistenceError`)
  without leaking untrusted exception text. With `--debug`, reference calls
  still omit the original SDK error and its chain.
- **SDK types stay confined to `mistral_client.py`**: the `retries` field is a
  plain `int` everywhere else in the codebase (models, services, CLI); only
  `mistral_client.py` translates it into the SDK's `RetryConfig`/
  `BackoffStrategy`, matching the rule that `mistralai` is imported nowhere else.
  `cli/ocr.py` and `cli/transcribe.py` import `MistralGateway` lazily inside
  `create_gateway` so commands that never call the API avoid the SDK import cost.

Created and maintained by Nori.
