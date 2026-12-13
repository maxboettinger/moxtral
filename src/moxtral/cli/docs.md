# Noridoc: cli

Path: @/src/moxtral/cli

### Overview

The Click command layer and the outermost entry point of the `moxtral` console
script (`moxtral.cli.main:cli`). It defines the root group plus the `ocr`,
`transcribe`, `config`, and `agent` commands, wires together sources, services,
gateways, and storage for each source, and owns all user-facing terminal output
and its secret-redaction boundary.

### How it fits into the larger codebase

This is the top of the dependency graph: command modules import
[`sources.py`](../sources.py), [`models.py`](../models.py),
[`services/`](../services/docs.md), [`formatters.py`](../formatters.py),
[`storage.py`](../storage.py), [`dedupe.py`](../dedupe.py),
[`schema.py`](../schema.py), and [`config.py`](../config.py). `ocr.py` and
`transcribe.py` import [`mistral_client.py`](../mistral_client.py) lazily inside
`create_gateway` so commands that never call the API avoid paying the SDK import
cost. They build the request and hand everything else, including the duplicate
check, to the shared `runner.py` batch loop, which assembles the
request, duplicate-check, service, client, and storage flow. Batch commands and
`agent` write stdout and stderr through the [`ConsoleBundle`](../console.py)
held on the shared `AppContext`; `config` subcommands write their plain
messages, TOML, and path to stdout directly with `click.echo`. The
`create_gateway` / `create_result_store` factory functions in `ocr.py` and
`transcribe.py` are the seams tests patch to inject fakes.

### Core Implementation

`main.py` defines the root `cli` group with `--version`, `--debug`, and
`--config PATH`. It stores a frozen `AppContext` (config path, debug flag, and a
`ConsoleBundle`) on `ctx.obj`, which every subcommand receives via
`@click.pass_obj`.

`ocr.py` and `transcribe.py` are near-mirrors. Each declares its
operation-specific Click options, applies the shared `@batch_options` decorator
from `runner.py` (which owns `--output-dir`, `--format`, `--timeout`,
`--retries`, `--stdout`, `--json`, `--quiet`, `--no-save`, `--dry-run`,
`--force`, and `--dedupe-window`), converts sentinel choices (OCR
`--table-format inline` and `--confidence none` become `None`), and hands off to
`run_batch()` in `runner.py` with a `BatchPlan` (operation, request builder,
service/store factories, markdown formatter) plus `OutputOptions` and
`DedupeOptions` from `build_batch_options()`. The actual retry behavior against
the API lives in [`mistral_client.py`](../mistral_client.py), not here; this
layer only carries the `--retries` count through.

`agent.py` defines the `agent` command, printing `data/agent_guide.md` by
default or `schema.record_schema()` when `--schema` is passed.

`runner.py`'s `_BatchRun` then loops over `SOURCE...` values sequentially:

```
build_request (resolve_source + build_*_request) ─▶ [unless --force] index.lookup() — a
   match skips the source ─▶ else lazily build _Runtime: resolve api key,
   create service ─▶ service.run ─▶ redact_result ─▶ format_*_markdown ─▶
   store.save ─▶ index.record() ─▶ print "Saved:" paths (stderr) ─▶ stdout (--stdout or --json)
```

The result store and the duplicate index (`dedupe.DedupeIndex`, rooted at
`store.base_dir / index.ndjson`) are created lazily but independently of the
`_Runtime`, so the duplicate check runs and can skip a source before any API key
is resolved. Unless `--force`, a match on content hash, request fingerprint,
recency (`--dedupe-window`), and artifact coverage skips the source: a
`Skipping duplicate: …` stderr line, the cached Markdown re-emitted under
`--stdout`, and a `status: "skipped"` record under `--json`. The source is never
sent to the API. The `_Runtime` (secrets, service) is still created lazily, on
the first source that is neither invalid nor a duplicate, so a batch that is
entirely duplicates or invalid never resolves a key. After `store.save()`, the
index is recorded before writing `Saved:` lines or stdout so an early pipe close
cannot cause repeat billing. A per-source failure (including option validation
errors raised by `build_*_request`) is reported and counted while the loop
continues; a setup failure aborts the batch with `SystemExit(EXIT_SETUP)` (3)
and no summary. A final `Summary: N succeeded, M failed, K skipped.` prints to
stderr (with a matching `status: "summary"` record under `--json`), and any
source failure raises `SystemExit(EXIT_FAILURE)` (1); skips count toward neither
successes nor failures. `--dry-run` allows `--no-save` without an output stream,
runs the same free duplicate check, prints `Would skip (duplicate): …`, and
counts would-be duplicates under `succeeded` in the dry-run summary.

`config.py` defines the `config` group (`set`, `show`, `unset`, `path`).
`config set api-key` reads the secret only from a hidden confirmed prompt or
`--stdin`, never from an argument; `allow_extra_args`/`ignore_unknown_options`
plus an explicit `context.args` check reject positional values on both `set` and
`unset`, and `_SettingName` rejects unknown names without echoing the value.
Broken config files fail with `click.ClickException` (exit 1).

`common.py` holds the shared helpers all commands funnel through:
`candidate_secrets` (gathers env and configured keys to redact),
`extend_secrets`, `redact_result` (recursively scrubs an `ApiResult`),
`report_error` (translates via [`errors.py`](../errors.py) and writes safe
output), and `safe_terminal_text` (strips control sequences and redacts). API
key resolution lives on `ConfigStore.resolve_api_key` in
[`config.py`](../config.py). `common.py` also holds the shared Click option
validators `positive_days` and `nonnegative_integer` (used by `ocr.py` and
`runner.py`'s `batch_options`).

### Things to Know

Secret redaction is a strict invariant enforced here, not in the services. The
`ApiResult` is passed through `redact_result` *before* it is formatted, saved, or
echoed, so the persisted Markdown/JSON and the terminal both receive
already-scrubbed content; `safe_terminal_text` is applied again on every stderr/
stdout write as a second layer that also strips terminal control sequences.
`candidate_secrets` deliberately loads the configured key with `environ={}` and
swallows `ConfigError` so that a malformed config file cannot mask the real input
error the user is trying to diagnose. Progress, saved paths, summaries, and all
errors go to stderr; for batch commands, only `--stdout` Markdown (with multiple
documents separated by a `\n\n---\n\n` rule) or `--json` NDJSON records go to
stdout. The root `--debug` flag causes `report_error` to emit a redacted
traceback via [`errors.format_debug_exception`](../errors.py).

Duplicate skips are a third outcome, not a success or a failure: they need no
API key, never contribute to `SystemExit(EXIT_FAILURE)`, and are tallied
separately in both the stderr summary and the `status: "summary"` record's
`skipped` field.
`--no-save` runs never write to the duplicate index, and `--force` always
reprocesses (still recording the refreshed result) regardless of what the
index shows.

Created and maintained by Nori.
