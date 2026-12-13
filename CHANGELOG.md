# Changelog

All notable changes to this project are documented in this file. The format
is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the
project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed

- Import the Mistral SDK only when creating a gateway, cutting CLI startup time
  and memory on commands that do not call the API.
- Speed up duplicate-index lookups and terminal sanitization on clean text.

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
- Print a stderr note when a duplicate skip ignores `--output-dir`.
- Show root `--debug` before the subcommand in error hints, point HTTP 4xx
  errors at `--debug`, and clarify command `--help` text and examples.
- Check that the result directory takes files before the API call, so a dangling
  `--output-dir` symlink or a read-only directory no longer loses a paid result.
- Redact known API keys and strip terminal controls in usage errors.
- Redact the stored API key even when another field of the configuration file is
  invalid.
- Use an older saved result under `--stdout` when the newest Markdown file cannot
  be read, instead of calling the API again.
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
