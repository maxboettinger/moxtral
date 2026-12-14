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
request, duplicate-check, service, client, and storage flow. Batch commands,
`agent`, and `config` write their results through the
[`ConsoleBundle`](../console.py) held on the shared `AppContext`. The
`create_gateway` / `create_result_store` factory functions in `ocr.py` and
`transcribe.py` are the seams tests patch to inject fakes.

### Core Implementation

`main.py` defines the root `cli` group with `--version`, `--debug`, and
`--config PATH`. The group class `_RootGroup` redacts known keys and strips
terminal controls from every Click usage error, and maps Ctrl-C to exit 130
(`EXIT_INTERRUPTED`).

`options.py` holds the frozen `AppContext` (config path, debug flag, and a
`ConsoleBundle`, plus `given_config_paths`, every `--config` value, whose keys
`secret_config_paths` keeps redacted) that every subcommand receives via
`@click.pass_obj`, and the
`global_options` decorator. The root group and every command, including each
`config` subcommand and `agent`, carry `global_options`, so `--config` and
`--debug` work before or after the subcommand. Each option replaces the object on
the context and its parents; the last `--config` wins and `--debug` stays on.
`--config` checks nothing, so `ConfigStore` reports an unreadable file or a
directory as a setup error (exit 3), and `config path` prints the path anyway.
The default config path follows `MOXTRAL_HOME`.

`ocr.py` and `transcribe.py` are near-mirrors. Each declares its
operation-specific Click options, applies the shared `@batch_options` decorator
from `runner.py` (which owns `--output-dir`, `--format`, `--timeout`,
`--retries`, `--stdout`, `--json`, `--quiet`, `--no-save`, `--dry-run`,
`--force`, and `--dedupe-window`), converts sentinel choices (OCR
`--table-format inline` and `--confidence none` become `None`), validates the
request options once with `validate_options()` (the `*_request_factory` from
`models.py`; a bad value is a `click.UsageError`, exit 2, before any source and
with no NDJSON), and hands off to `run_batch()` in `runner.py` with a
`BatchPlan` (operation, request builder,
service/store factories, Markdown formatter and an optional `result_warning`
which `--quiet` hides) plus `OutputOptions` and
`DedupeOptions` from `build_batch_options()`. The actual retry behavior against
the API lives in [`mistral_client.py`](../mistral_client.py), not here; this
layer only carries the `--retries` count through.

`transcribe --speaker NAME=FILE` checks all recording arguments with
`require_local_path` before the batch can print or save a URL. Filesystem
failures for individual recordings still belong to the runner. The command
calls [`read_speakers`](../speakers.py) once and passes the immutable clips
to the request factory. Dry runs validate them without loading the SDK.
The warning callback uses the Markdown segment checks to flag missing labels
or unusable segments once per result. Anonymous labels count as valid. The
runner still saves and indexes the result unless saving is disabled.

`agent.py` defines the `agent` command, printing `data/agent_guide.md` by
default or `schema.record_schema()` when `--schema` is passed.

`runner.py`'s `_BatchRun` then loops over `SOURCE...` values sequentially:

```
build_request (resolve_source + the validated builder) ─▶ [unless --force] index.lookup() — a
   match skips the source (copying its files to --output-dir) ─▶ else lazily build
   _Runtime: check the data folder, resolve api key, create service ─▶ store.prepare (once) ─▶
   service.run ─▶ redact_result ─▶ format_*_markdown ─▶
   store.save ─▶ index.record() ─▶ print "Saved:" paths (stderr) ─▶ stdout (--stdout or --json)
```

The result store and the duplicate index (`dedupe.DedupeIndex`, rooted at
`store.base_dir / index.ndjson`) are created lazily but independently of the
`_Runtime`, so the duplicate check runs and can skip a source before any API key
is resolved. Unless `--force`, a match on content hash, request fingerprint,
recency (`--dedupe-window`), and artifact coverage skips the source: a
`Skipping duplicate: …` stderr line, the cached Markdown re-emitted under
`--stdout`, and a `status: "skipped"` record under `--json`. With `--output-dir`,
`ResultStore.copy()` first copies the saved files that `--format` selects into
that directory (a failed copy fails the source with `persistence_error`), and the
record's `saved` object names the copies. The `accept` predicate of the lookup
reads those files (`read_saved()`), so a match whose files cannot be read gives
way to an older one, in a dry run too. If none is readable, the source fails with
`persistence_error` and no API call; a file that no longer exists is no match. Unless `--no-save`, the `_Runtime` setup
first checks that the data folder is a directory or can be created
(`config.check_data_directory()`); a file or a dangling symlink there is a setup
failure, because the index could not record a paid result. The source is never sent to the API. The `_Runtime` (secrets, service) is still created lazily, on
the first source that is neither invalid nor a duplicate, so a batch that is
entirely duplicates or invalid never resolves a key. After `store.save()`, the
index is recorded before writing `Saved:` lines or stdout so an early pipe close
cannot cause repeat billing. A per-source failure (such as a bad source) is
reported and counted while the loop continues. A setup failure raises the
internal `_SetupFailedError`; Ctrl-C raises `KeyboardInterrupt`. Both stop the
loop, and `_finish()` then writes one `status: "not_processed"` record per source
without an outcome (reason `setup_error` or `interrupted`) and the summary.
`_BatchRun` builds and serializes a source's records first, then `_commit()`
appends its outcome to `_outcomes` and writes the records inside
`interrupts.deferred_interrupt()`, so the counts and the records always agree;
the sources after the first `len(_outcomes)` ones are the unfinished ones. The
same deferral covers a paid result from `service.run` until it is saved,
indexed, and reported (`_keep_result()`), and all of `_finish()`. A Ctrl-C in
such a block raises `KeyboardInterrupt` at its end; a second one raises at once.
`_write_stdout()` sets `_stdout_cut` and writes inside `interrupts.interruptible()`,
where the first Ctrl-C raises at once too, so a stalled reader cannot block the
user. A Ctrl-C held back before the write still waits for the end of the block.
A Ctrl-C during the API call still stops the run at once. The batch exits with
`SystemExit(EXIT_SETUP)` (3) after a setup failure, and Ctrl-C ends in exit 130.
If Ctrl-C hits during a write to stdout (`_stdout_cut`), `_finish()` writes no
further record. A final `Summary: N succeeded, M failed, K skipped.` prints to
stderr, plus `, J not processed` after an abort (with a matching
`status: "summary"` record, whose `not_processed` field is always present, under
`--json`), and any source failure raises `SystemExit(EXIT_FAILURE)` (1); skips
count toward neither successes nor failures. `--dry-run` allows `--no-save`
without an output stream, runs the same free duplicate check, prints
`Would skip (duplicate): …`, and counts would-be duplicates under `skipped` in
the dry-run summary.

`config.py` defines the `config` group (`set`, `show`, `unset`, `path`).
`config set api-key` reads the secret only from a hidden confirmed prompt or
`--stdin`, never from an argument. Without `--stdin` it fails with a usage error
(exit 2) when stdin is not a terminal; `allow_extra_args`/`ignore_unknown_options`
plus an explicit `context.args` check reject positional values on both `set` and
`unset`, and `_SettingName` rejects unknown names without echoing the value.
Broken config files fail with `_ConfigSetupError` (exit 3, `EXIT_SETUP`).

`common.py` holds the shared helpers all commands funnel through:
`candidate_secrets` (gathers env and configured keys to redact, from a config path),
`extend_secrets`, `redact_result` (recursively scrubs an `ApiResult`),
`report_error` (translates via [`errors.py`](../errors.py) and writes safe
output), and `safe_terminal_text` (strips control sequences and redacts). API
key resolution lives on `ConfigStore.resolve_api_key` in
[`config.py`](../config.py). `read_option_file` reads the schema files and the
`--context-bias-file` file as UTF-8, and a failure is a usage error. `common.py`
also holds the shared Click option
validators `positive_days` and `nonnegative_integer` (used by `ocr.py` and
`runner.py`'s `batch_options`).

### Things to Know

Secret redaction is a strict invariant enforced here, not in the services. The
`ApiResult` is passed through `redact_result` *before* it is formatted, saved, or
echoed, so the persisted Markdown/JSON and the terminal both receive
already-scrubbed content; `safe_terminal_text` is applied again on every stderr/
stdout write as a second layer that also strips terminal control sequences.
`candidate_secrets` reads the stored keys of every given config file through
`ConfigStore.stored_api_keys()`, which returns the key even when another field
of the file is invalid, recovers every `api_key = "..."` line, with the name bare
or quoted, from a file that
is not valid TOML, and returns nothing when the file cannot be read, so that a malformed config file cannot mask the real
input error the user is trying to diagnose. Progress, saved paths, summaries, and all
errors go to stderr; for batch commands, only `--stdout` Markdown (with multiple
documents separated by a `\n\n---\n\n` rule) or `--json` NDJSON records go to
stdout. The `--debug` flag, before or after the subcommand, causes `report_error` to emit a redacted
traceback via [`errors.format_debug_exception`](../errors.py).

Duplicate skips are a third outcome, not a success or a failure: they need no
API key, never contribute to `SystemExit(EXIT_FAILURE)`, and are tallied
separately in both the stderr summary and the `status: "summary"` record's
`skipped` field.
`--no-save` runs never write to the duplicate index, and `--force` always
reprocesses (still recording the refreshed result) regardless of what the
index shows.

Created and maintained by Nori.
