# Changelog

All notable changes to this project are documented in this file. The format
is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the
project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.8.0] - 2026-12-14

### Added

- `transcribe --speaker NAME=FILE` sends up to eight local PCM WAV clips to
  Mistral to label speakers in local recordings on Voxtral Mini and Small 3.

### Changed

- Require `mistralai>=3.11.0,<4` and replace HTTPX with `httpx2>=2.13.0,<3`.

## [0.7.0] - 2026-12-14

### Changed

- Remove the 100-entry limit of `--context-bias` on Voxtral 3 and unknown models.
  Voxtral 2 keeps it, including the alias `voxtral-mini-transcribe-26-02`.
- `--image-limit` and `--image-min-size` also work with `--image-schema`, without
  `--include-images`.
- Require `mistralai>=2.9.0`.

### Added

- Extract structured fields with `--document-schema`, guide the extraction with
  `--document-prompt`, and describe extracted images with `--image-schema`.
- Add `--confidence block` for scores on each layout block. It needs OCR 4.1 and
  turns on `--include-blocks`.
- Add `--context-bias-file` to read context entries from a file, one per line.

### Fixed

- Installs with Mistral SDK 2.7.2 or later received layout blocks without
  `--include-blocks`, because the SDK default changed. moxtral now always sends
  the option.

## [0.6.0] - 2026-12-14

### Changed

- **Breaking**: a bad option value, such as `--pages` or an incompatible
  `--timestamps`, now fails once before any source with exit 2 and no NDJSON on
  stdout. It used to fail each source with exit 1 and an `error` record. Treat
  exit 2 as a usage error.
- **Breaking**: every `--json` record has `schema_version` 2. The saved
  `envelope` and the index keep 1. Accept 2 in the records, and check the
  `envelope` against 1.
- **Breaking**: the `summary` record has a `not_processed` count, always
  present. A setup failure or Ctrl-C now ends with this summary, after one new
  `not_processed` record for each source without an outcome. It used to end the
  stream with no summary. Handle the new status, and do not read a summary as
  proof that every source ran.
- **Breaking**: `--dry-run` counts a would-be duplicate under `skipped`, not
  `succeeded`.
- **Breaking**: Ctrl-C exits 130 in every command, not 1.
- **Breaking**: `config set`, `config show`, and `config unset` exit 3, not 1,
  on a broken config file. `config path` only prints the path and exits 0.
- **Breaking**: a directory as `--config` is a configuration error like any other
  unusable config file: `config set|show|unset` exit 3, `ocr` and `transcribe`
  exit 3 only when they need the config file (not with `MISTRAL_API_KEY` set or
  when every source is a duplicate), a dry run ignores it, and `config path` prints it and exits 0. It used to fail
  with exit 2 as a usage error.
- **Breaking**: `config set api-key` without `--stdin` fails with exit 2 when
  stdin is not a terminal. It used to read the key from the pipe. Add `--stdin`.
- Import the Mistral SDK only when creating a gateway, cutting CLI startup time
  and memory on commands that do not call the API.
- Speed up duplicate-index lookups and terminal sanitization on clean text.
- Use uv, Ruff and ty for development and CI.
- Add a new logo and shorten the README around installation, examples and scripting.

### Added

- Report each source that a setup failure or Ctrl-C left without an outcome as a
  `not_processed` record, with reason `setup_error` or `interrupted`. A source
  whose API call Ctrl-C ended may have been billed. Ctrl-C after the result
  arrived waits until the result is saved, indexed, and reported, so a rerun
  skips it. Ctrl-C before or between the records of a source or the final
  records waits until they are written, so the counts match the records. Ctrl-C
  while a record is written to stdout ends the stream there, with no further
  record and no summary. A second Ctrl-C stops at once.
- Copy the saved files that `--format` selects into `--output-dir` when a
  duplicate is skipped, without an API call. A regular file of that name with the
  same content counts as the copy. Other content, a symlink, or another file type
  takes the next collision suffix.
  A failed copy fails the source with `persistence_error`.
- Add `saved` to the `skipped` record, shaped as in an `ok` record. Both paths
  are `null` without `--output-dir`.
- Accept `--debug` and `--config` before or after the subcommand. Given more
  than once, the last `--config` wins, and the keys of every named file stay
  redacted.
- Add `MOXTRAL_HOME`. When set and not blank, it replaces `~/.moxtral` for the
  config file, results, and index. `--config` still overrides the config path
  alone. Directories that moxtral creates get mode `0700`, and an existing
  directory keeps its permissions.

### Fixed

- Index saved results before writing to stdout so an early pipe close or
  interrupt does not cause repeat API billing.
- Replace unencodable stdout characters instead of crashing on non-UTF-8
  streams.
- Create `~/.moxtral`, its result subdirectories, and the duplicate index
  directory with mode `0700` on first write, and repair broader permissions on
  `~/.moxtral`.
- Create `~/.moxtral` privately before saving to an `--output-dir` that is this
  directory or lies inside it.
- Escape DEL and C1 control characters in saved JSON files.
- Stop echoing unknown setting names in `config set` and `config unset`, and
  reject extra arguments on `config unset`.
- Keep unknown subcommands and extra arguments out of configuration errors.
- Strip terminal controls and redact known API keys from `config path` output.
- Report a failed write of command output to stdout or stderr in one line without a
  traceback, and exit with code 1.
- Wait at most two seconds for the duplicate index lock instead of hanging
  while another process holds it.
- Report a configuration file in an unreadable directory as a configuration
  error instead of a traceback.
- Discard output to a stdout or stderr that is closed at start instead of
  crashing.
- Print a stderr hint when `config set api-key --stdin` reads from a terminal.
- Fail empty local files before upload and print the source path once in input
  errors.
- Allow `--dry-run` with `--no-save` without `--json` or `--stdout`.
- Show `--debug` in error hints, point HTTP 4xx errors at `--debug`, and clarify
  command `--help` text and examples.
- Check that the result directory takes files and hard links before the API
  call, so a dangling `--output-dir` symlink, a read-only directory, or a file
  system without hard links no longer loses a paid result.
- Redact known API keys and strip terminal controls in usage errors.
- Redact the stored API key even when another field of the configuration file is
  invalid, or when the file is not valid TOML: the value of every
  `api_key = "..."` or `api_key = '...'` line is redacted, also with the name
  quoted.
- Report an unreadable `--config` file as a setup error (exit 3), not a usage
  error (exit 2). A dry run ignores it, as it ignores other config errors.
- Use an older saved result under `--stdout` or `--output-dir` when a file of the
  newest one cannot be read, instead of calling the API again. A dry run predicts
  the same. Without a readable result, `--stdout` alone processes the source,
  and `--output-dir` fails it with `persistence_error` and no API call.
- Fail with exit 3 and `config_error` before the first API call when the data
  folder (`MOXTRAL_HOME` or `~/.moxtral`) is a file or a dangling symlink. The
  index could not record the result, so every rerun paid again.
- Keep known API keys out of the duplicate index. A key in a source URL or
  model name is redacted, and such a URL is matched by its hash.
  A result saved to a path that contains a key is not indexed, and a warning
  says so.
- Redact known API keys in the `request` object of `--dry-run --json` records.
- Write duplicate index entries completely when the system accepts only part of
  a write, and keep a line that was cut off from damaging the next entry.
- Skip only the damaged line of a duplicate index instead of crashing a dry run
  or failing the source.
- Report a source as a would-be duplicate under `--dry-run --stdout` only when
  the saved Markdown can be read, as the real run does.

## [0.5.0] - 2026-10-26

### Added

- Voxtral 3 model family rules: `--language` can be combined with
  `--timestamps segment`; `--timestamps word` is rejected; `--diarize`
  implies `--timestamps segment`. Voxtral 2 models keep the
  `--language`/`--timestamps` exclusion.
- `model_family` helper that classifies a transcription model as `v2`, `v3`,
  or `unknown`.

### Changed (breaking)

- The default transcription model changed from `voxtral-mini-latest` to
  `voxtral-mini-transcribe-3`. Pass `--model voxtral-mini-latest` to keep the
  old behaviour. Existing dedupe entries keyed on the old model stay valid for
  explicit runs.

## [0.4.0] - 2026-07-13

### Added

- PyPI publication as [`moxtral`](https://pypi.org/project/moxtral/), with a
  fully automated release workflow: pushing a version bump to `main` runs the
  full CI matrix, publishes to PyPI via Trusted Publishing (OIDC), then tags
  the commit and creates a GitHub release with the built artifacts.

### Changed (breaking)

- **Renamed the project `mistral-cli` → `moxtral`** (Mistral OCR + Voxtral).
  The distribution (`mistral-cli` → `moxtral`), console script
  (`mistral` → `moxtral`), import package (`mistral_cli` → `moxtral`),
  default data directory (`~/.mistral` → `~/.moxtral`, including
  `config.toml` and the dedupe index), and shell-completion variable
  (`_MISTRAL_COMPLETE` → `_MOXTRAL_COMPLETE`) all change. The rename avoids
  colliding with the `mistral` executable installed by OpenStack's
  `python-mistralclient` and makes clear this is an independent project,
  not an official Mistral AI tool. Migrate existing data with
  `mv ~/.mistral ~/.moxtral`. The NDJSON record shapes, error codes, and
  exit codes are unchanged (`schema_version` stays `1`; only the schema
  `title` string changed).

## [0.3.0] - 2026-07-12

### Added

- MIT license and complete packaging metadata (authors, keywords,
  classifiers, project URLs).
- `-h` as an alias for `--help` on every command.
- `--retries N` on `ocr` and `transcribe` (default 3): transient API
  failures (HTTP 429/5xx, connection errors) are retried with exponential
  backoff; `0` disables.
- Pre-flight size guard: local OCR sources larger than 50 MB fail fast with
  a clear error instead of an opaque API failure.
- GitHub Actions CI across Python 3.11–3.13 on Linux, macOS, and Windows.
- This changelog.

### Changed

- Removed the `rich` dependency; output is written directly to the standard
  streams (behavior unchanged).
- Rewrote result storage around atomic no-replace hard links — same
  collision-safety and durability guarantees, about a quarter of the code.
- Import the Mistral SDK client from its canonical module and upgrade
  `mistralai` to 2.6.0.
- Internal development docs are no longer shipped in the wheel.

### Fixed

- `mistral_cli.__version__` no longer crashes at import when distribution
  metadata is unavailable.

## [0.2.0] - 2026-07-03

### Added

- Content-addressed duplicate detection: identical recent sources are
  skipped before any API call (`--force`, `--dedupe-window`).
- `mistral agent` command with a packaged usage guide and
  `--schema` JSON Schema for the NDJSON output records.
- Stable NDJSON `--json` output contract and documented exit codes.

## [0.1.0] - 2026-07-02

### Added

- Initial release: `mistral ocr` (documents/images → Markdown/JSON) and
  `mistral transcribe` (audio → text) with batch processing, durable saved
  results, secure API-key handling, and stdout/stderr output discipline.
