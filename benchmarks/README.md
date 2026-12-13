# Benchmarks

`bench.py` measures a few metrics of the `moxtral` CLI on fixed inputs. It needs no network and no API key. It uses only the standard library and the project's own dependencies.

## Run

```console
uv run --no-sync python benchmarks/bench.py                  # all metrics, table on stdout
uv run --no-sync python benchmarks/bench.py --only startup_help_ms,ocr_dry_run_batch_ms
uv run --no-sync python benchmarks/bench.py --list           # metric names
uv run --no-sync python benchmarks/bench.py --json           # result JSON instead of the table
uv run --no-sync python benchmarks/bench.py --update-baseline   # full run only; also writes baseline.json
```

A full run takes about 40 seconds. Progress goes to stderr. Each run writes `benchmarks/results/latest.json` (gitignored). `benchmarks/baseline.json` is tracked and is recorded on a quiet machine.

Exit code 0 means the run completed. Exit code 1 means a measured command failed. The failing command and its stderr are printed, and nothing is written.

## What it measures

Every metric runs warmup rounds that are discarded, then N timed runs. The result is the median plus min, max and IQR.

| Metric | What it runs | Runs |
| --- | --- | --- |
| `interpreter_floor_ms` | `python -c pass`, the machine noise reference | 20 |
| `startup_help_ms`, `startup_version_ms`, `agent_schema_ms` | `python -m moxtral --help`, `--version`, `agent --schema` | 20 |
| `ocr_dry_run_batch_ms` | `moxtral ocr --dry-run --json` over 50 local files | 10 |
| `peak_rss_help_kb` | peak RSS of `moxtral --help` (`wait4` rusage, POSIX only) | 10 |
| `ocr_batch_fake_gateway_ms` | one in-process OCR run over 50 files, fake gateway, fresh home | 10 |
| `ocr_all_duplicates_ms` | the same 50 files again, home index holds them plus 2,000 other records | 10 |
| `transcribe_batch_fake_gateway_ms` | one in-process transcribe run over 20 files, fake gateway, fresh home | 10 |
| `test_suite_s` | `python -m pytest -q`, must exit 0 | 3 |
| `build_s` | `uv build --sdist` plus `uv build --wheel` | 3 |
| `wheel_kb`, `sdist_kb` | size of the artifacts from the last build | 1 |

Inputs are generated at the start into a temp dir. Each file has 64 KiB of `random.Random(seed)` bytes and a distinct seed, so the bytes are identical on every run and no two files are duplicates. The fake OCR result has 10 pages of about 2 KiB Markdown. The fake transcript has about 20 KiB of text split into segments.

In-process metrics call `CliRunner().invoke(cli, ...)` with the `create_gateway` and `create_result_store` seams replaced, as `tests/test_ocr_cli.py` does. They check the summary line, so a run that skips or fails instead of processing raises an error.

The duplicate index is built through `DedupeIndex.record`, after one real fake-gateway run saved the 50 results.

## Isolation

Subprocesses run with `HOME` and `USERPROFILE` set to an empty temp dir and `MISTRAL_API_KEY` removed. In-process runs set the same variables through `CliRunner(env=...)`, pass `--config` into the temp home and point the result store at it. The real `~/.moxtral` is never read or written. `uv build` keeps the real `HOME`, because uv's cache and config live there. It does not touch `~/.moxtral`.

Plain `uv build` unpacks the sdist to build the wheel. uv 0.10.7 cannot unpack the sdist that `uv_build` 0.13 writes, so the benchmark builds sdist and wheel as two commands.

## Read the verdict

Each metric gets `baseline` (the baseline median), `delta_pct` and a verdict in `latest.json` and the table.

- `slower` or `faster`. The change counts only when the median moved by more than the larger of the two IQRs and by more than 2% of the baseline median. Lower is better for every metric, including memory and size.
- `same`. The change is inside the noise or under 2%.
- `new`. The baseline has no entry for the metric.

The IQR comes from 10 runs inside one process. Two separate invocations can differ by 3 to 5% on the in-process batch metrics because of fsync and CPU state, so repeat a run before you trust a small `slower` or `faster`. Compare `interpreter_floor_ms` to see whether the machine itself changed. The script prints a warning on stderr when the baseline's `machine` block differs from the current one.

## Rules

- Never edit `baseline.json` or `latest.json` by hand. Record a baseline with `--update-baseline` on a quiet machine.
- Never change the workload (inputs, run counts, commands) in the same commit as an optimization. Change the workload first, record a new baseline, then optimize.
- Compare numbers only from the same machine.
