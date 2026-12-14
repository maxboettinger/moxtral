# CLI contract decisions (issue #6)

Goal: implement Max's rulings on issue #6 and fix four open findings from the review of PR #7, in one PR.

## Rulings

| Point | Ruling |
| --- | --- |
| D1 | A bad option value fails once before the loop, exit 2, no NDJSON. |
| D2 | An aborted run emits one `not_processed` record per unprocessed source and then the summary. |
| D3 | Ctrl-C exits 130. |
| D4 | `config` subcommands exit 3 on a broken config file. |
| D5 | A duplicate skip with `--output-dir` copies the saved files there. |
| D6 | No source type check. Mistral lists .txt and many other types as OCR input. |
| D7 | The API's own 4xx message stays behind `--debug`. |
| D8 | `--debug` and `--config` work after the subcommand. `MOXTRAL_HOME` is added. No preflight command. |
| D9 | A dry run counts a would-be duplicate as `skipped`. |
| Piped key | `config set api-key` without `--stdin` fails with exit 2 when stdin is not a terminal. |
| uv version | No `required-version`. |
| Review findings | Fix the two `--output-dir` bugs, the stored-key leak and the hidden older result. The other six rare findings are won't fix. |

## Tasks

Each task is one commit with its tests, docs and changelog lines. Each bug fix starts with a failing test.

1. **Paid result lost.** `storage.py`, `runner.py`: check that the result directory exists and is writable before the API call. A dangling symlink fails as `persistence_error` with no API call. The link target is not created, because it may be an unmounted disk.
2. **Key in usage errors.** `cli/main.py`: a root group class redacts and sanitizes every Click error message before it is shown.
3. **Stored key leak.** `config.py`, `cli/common.py`: collect the stored key for redaction even when another config field is invalid.
4. **Hidden older result.** `dedupe.py`, `runner.py`: when the newest Markdown file cannot be read, try the next older match.
5. **Option errors (D1).** `models.py`, `cli/ocr.py`, `cli/transcribe.py`, `runner.py`: validate options once, separately from the source. This includes the rules that depend on the model family.
6. **Exit codes (D3, D4).** `errors.py`, `cli/main.py`, `cli/config.py`: `EXIT_INTERRUPTED = 130` for every command, exit 3 for a `ConfigError`. Ctrl-D at the prompt and a blank key keep exit 1.
7. **Aborted runs (D2).** `formatters.py`, `schema.py`, `runner.py`: new record and new summary field.
8. **Dry-run count (D9).** `runner.py`.
9. **Copy on skip (D5).** `storage.py`, `runner.py`, `formatters.py`, `schema.py`.
10. **Root options anywhere, `MOXTRAL_HOME` (D8).** `cli/main.py`, all subcommands, `config.py`, `storage.py`.
11. **Piped key.** `cli/config.py`.
12. **Close.** README, agent guide, CLAUDE.md and `docs.md` files agree with the code. `scripts/check.py` passes. `council code` reviews the branch.

## Record shapes

```json
{"schema_version":2,"status":"not_processed","source":"b.pdf","reason":"setup_error"}
{"schema_version":2,"status":"summary","succeeded":1,"failed":0,"skipped":0,"not_processed":1}
{"schema_version":2,"status":"skipped","source":"a.pdf","reason":"duplicate","existing":{},"saved":{"markdown":"/dir/a.md","json":"/dir/a.json"}}
```

- `reason` is `setup_error` or `interrupted`.
- `not_processed` in the summary is always present and is 0 for a completed run.
- `saved` in a skipped record has the shape it has in an `ok` record. Both paths are null without `--output-dir`.
- The saved envelope and the index entries keep their own `schema_version` 1, because their shapes do not change.

## Details

- A source that was running at Ctrl-C counts as `not_processed`. It may have been billed. If its result was already saved, a rerun skips it as a duplicate.
- If Ctrl-C hits while a record is being written to stdout, the stream ends there. Another record after a cut-off line would be unparseable.
- A closed pipe still ends the stream without a summary.
- The copy keeps the saved file's name. A file with that name and the same content counts as the copy, so a rerun writes nothing and no index entry is needed. Different content gets the next collision suffix.
- A failed copy fails the source with `persistence_error`. It does not call the API.
- When `--config` or `--debug` is given before and after the subcommand, the later `--config` wins and `--debug` is on.
- `MOXTRAL_HOME` replaces `~/.moxtral` for config, results and index. `--config` still overrides the config path alone. Directories that moxtral creates get mode 0700. The permissions of an existing `MOXTRAL_HOME` folder stay unchanged.

## Out of scope

- A release or version bump. Max decides when to release.
- SIGTERM handling.
- The won't-fix findings: an index that is a symlink, a URL billed again after a key rotation, a key rotated during a run, parallel index writes on Windows, a named pipe as saved Markdown, and a named pipe or deeply nested TOML as config.

## Stop conditions

Stop and ask Max if a task needs a change to the saved file layout, the index format or the config format, or a new dependency.
