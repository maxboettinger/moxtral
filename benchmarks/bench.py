from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import json
import os
import platform
import random
import shlex
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Generator
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

from click.testing import CliRunner

import moxtral.cli.ocr as ocr_cli
import moxtral.cli.transcribe as transcribe_cli
from moxtral.cli.main import cli
from moxtral.dedupe import DEDUPE_INDEX_FILENAME, DedupeIndex
from moxtral.models import InputSource, JSONMapping, JSONValue, Operation, SavedResult, SourceKind
from moxtral.storage import ResultStore

ROOT = Path(__file__).resolve().parent.parent
BASELINE_PATH = ROOT / "benchmarks" / "baseline.json"
LATEST_PATH = ROOT / "benchmarks" / "results" / "latest.json"
SCHEMA_VERSION = 1
MOXTRAL = [sys.executable, "-m", "moxtral"]
PYTEST = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"]
FILE_BYTES = 64 * 1024
DOC_COUNT = 50
AUDIO_COUNT = 20
SYNTHETIC_INDEX_RECORDS = 2000
MIN_RELATIVE_CHANGE = 0.02
POSIX_RSS = hasattr(os, "wait4")


class BenchError(Exception):
    pass


@dataclass(frozen=True, slots=True)
class Stats:
    unit: str
    runs: int
    median: float
    min: float
    max: float
    iqr: float


@dataclass(frozen=True, slots=True)
class Comparison:
    baseline: float | None
    delta_pct: float | None
    verdict: str


@dataclass(slots=True)
class Env:
    tmp: Path
    docs: tuple[str, ...]
    audio: tuple[str, ...]
    artifacts: dict[str, Path] = field(default_factory=dict)

    def child_env(self) -> dict[str, str]:
        home = self.tmp / "home"
        home.mkdir(exist_ok=True)
        environ = _clean_environ()
        environ["HOME"] = environ["USERPROFILE"] = str(home)
        return environ

    def scratch(self) -> Path:
        return Path(tempfile.mkdtemp(dir=self.tmp))


Sample = Callable[[], float]
Prepare = Callable[[Env], Sample]


@dataclass(frozen=True, slots=True)
class Metric:
    name: str
    unit: str
    runs: int
    prepare: Prepare
    warmup: int = 2
    available: bool = True


def _clean_environ() -> dict[str, str]:
    environ = dict(os.environ)
    environ.pop("MISTRAL_API_KEY", None)
    return environ


def _fail(cmd: list[str], returncode: int, output: str) -> BenchError:
    return BenchError(f"{shlex.join(cmd)[:300]}\nexit code {returncode}\n{output.strip()}")


def _timed(cmd: list[str], environ: dict[str, str]) -> float:
    with tempfile.TemporaryFile(mode="w+t", encoding="utf-8", errors="replace") as output:
        start = time.perf_counter()
        proc = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=output,
            env=environ,
            cwd=ROOT,
            check=False,
        )
        elapsed = time.perf_counter() - start
        if proc.returncode != 0:
            output.seek(0)
            raise _fail(cmd, proc.returncode, output.read())
    return elapsed


def _command(argv: Callable[[Env], list[str]], scale: float = 1000.0) -> Prepare:
    def prepare(env: Env) -> Sample:
        cmd = argv(env)
        environ = env.child_env()
        return lambda: scale * _timed(cmd, environ)

    return prepare


def _moxtral(*args: str) -> Prepare:
    return _command(lambda _: [*MOXTRAL, *args])


def _peak_rss(env: Env) -> Sample:
    cmd = [*MOXTRAL, "--help"]
    environ = env.child_env()
    divisor = 1024 if sys.platform == "darwin" else 1

    def sample() -> float:
        with (
            tempfile.TemporaryFile(mode="w+t", encoding="utf-8", errors="replace") as output,
            subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=output,
                env=environ,
                cwd=ROOT,
            ) as proc,
        ):
            _, status, usage = os.wait4(proc.pid, 0)
            proc.returncode = os.waitstatus_to_exitcode(status)
            if proc.returncode != 0:
                output.seek(0)
                raise _fail(cmd, proc.returncode, output.read())
        return usage.ru_maxrss / divisor

    return sample


_WORDS = (
    "invoice", "total", "amount", "customer", "order", "delivery", "address", "payment",
    "account", "balance", "report", "summary", "section", "table", "figure", "quarter",
    "revenue", "cost", "margin", "forecast", "contract", "clause", "party", "term",
    "notice", "schedule", "item", "quantity", "price", "tax", "date", "reference",
)  # fmt: skip


def _text(rng: random.Random, size: int) -> str:
    words: list[str] = []
    length = 0
    while length < size:
        word = rng.choice(_WORDS)
        words.append(word)
        length += len(word) + 1
    return " ".join(words)


def _ocr_response() -> JSONMapping:
    rng = random.Random(1)
    pages: list[JSONValue] = []
    for index in range(10):
        paragraphs = [f"## Section {index}", *(_text(rng, 400) for _ in range(5))]
        pages.append(
            {
                "index": index,
                "markdown": "\n\n".join(paragraphs),
                "images": [],
                "dimensions": {"dpi": 200, "height": 2200, "width": 1700},
            }
        )
    return {
        "model": "mistral-ocr-latest",
        "pages": pages,
        "usage_info": {"pages_processed": 10, "doc_size_bytes": FILE_BYTES},
    }


def _transcription_response() -> JSONMapping:
    rng = random.Random(2)
    segments: list[JSONValue] = []
    texts: list[str] = []
    clock = 0.0
    while sum(len(text) + 1 for text in texts) < 20 * 1024:
        text = _text(rng, 100)
        end = round(clock + rng.uniform(2.0, 6.0), 2)
        segments.append({"text": text, "start": clock, "end": end})
        texts.append(text)
        clock = end
    return {
        "model": "voxtral-mini-transcribe-3",
        "language": "en",
        "text": " ".join(texts),
        "segments": segments,
        "usage": {"prompt_audio_seconds": clock},
    }


@dataclass(frozen=True, slots=True)
class FakeGateway:
    response: JSONMapping

    def ocr(self, request: object) -> JSONMapping:
        return self.response

    def transcribe(self, request: object) -> JSONMapping:
        return self.response


@dataclass(frozen=True, slots=True)
class Job:
    command: str
    module: ModuleType
    sources: tuple[str, ...]
    response: JSONMapping


def _invoke(job: Job, home: Path, *, saved: int, skipped: int) -> float:
    gateway = FakeGateway(job.response)
    environ = {"MISTRAL_API_KEY": "bench-key", "HOME": str(home), "USERPROFILE": str(home)}
    args = ["--config", str(home / "config.toml"), job.command, *job.sources]
    with (
        patch.object(job.module, "create_gateway", lambda _key: gateway),
        patch.object(
            job.module, "create_result_store", lambda: ResultStore(base_dir=home / ".moxtral")
        ),
    ):
        gc.collect()
        start = time.perf_counter()
        result = CliRunner().invoke(cli, args, env=environ)
        elapsed = time.perf_counter() - start
    summary = f"Summary: {saved} succeeded, 0 failed, {skipped} skipped."
    if result.exit_code != 0 or summary not in result.stderr:
        raise BenchError(
            f"moxtral {job.command} ({len(job.sources)} sources) in process\n"
            f"exit code {result.exit_code}, expected '{summary}'\n"
            f"{result.stderr.strip()}\n{result.exception!r}"
        )
    return elapsed * 1000


def _ocr_job(env: Env) -> Job:
    return Job("ocr", ocr_cli, env.docs, _ocr_response())


def _transcribe_job(env: Env) -> Job:
    return Job("transcribe", transcribe_cli, env.audio, _transcription_response())


def _fresh_batch(make_job: Callable[[Env], Job]) -> Prepare:
    def prepare(env: Env) -> Sample:
        job = make_job(env)

        def sample() -> float:
            home = env.scratch()
            try:
                return _invoke(job, home, saved=len(job.sources), skipped=0)
            finally:
                shutil.rmtree(home, ignore_errors=True)

        return sample

    return prepare


def _all_duplicates(env: Env) -> Sample:
    job = _ocr_job(env)
    home = env.scratch()
    _invoke(job, home, saved=len(job.sources), skipped=0)
    store_dir = home / ".moxtral"
    index = DedupeIndex(store_dir / DEDUPE_INDEX_FILENAME)
    for number in range(SYNTHETIC_INDEX_RECORDS):
        name = f"synthetic-{number:05d}"
        digest = hashlib.sha256(name.encode()).hexdigest()
        index.record(
            operation=Operation.OCR,
            content_key=f"sha256:{digest}",
            request_fingerprint=digest,
            source=InputSource(kind=SourceKind.FILE, value=f"{name}.pdf", filename=f"{name}.pdf"),
            model="mistral-ocr-latest",
            saved=SavedResult(
                markdown=store_dir / "ocr" / f"{name}.md", json=store_dir / "ocr" / f"{name}.json"
            ),
        )
    return lambda: _invoke(job, home, saved=0, skipped=len(job.sources))


def _build(env: Env) -> float:
    uv = shutil.which("uv")
    if uv is None:
        raise BenchError("uv not found on PATH")
    out = env.scratch()
    environ = _clean_environ()
    elapsed = 0.0
    # Plain `uv build` unpacks the sdist to build the wheel. uv 0.10.7 cannot unpack
    # the sdist that uv_build 0.13 writes, so the two artifacts are built separately.
    for kind in ("--sdist", "--wheel"):
        elapsed += _timed([uv, "build", kind, "--out-dir", str(out)], environ)
    env.artifacts = {"wheel": next(out.glob("*.whl")), "sdist": next(out.glob("*.tar.gz"))}
    return elapsed


def _build_time(env: Env) -> Sample:
    return lambda: _build(env)


def _artifact_kb(kind: str) -> Prepare:
    def prepare(env: Env) -> Sample:
        def sample() -> float:
            if not env.artifacts:
                _build(env)
            return env.artifacts[kind].stat().st_size / 1024

        return sample

    return prepare


METRICS = (
    Metric("interpreter_floor_ms", "ms", 20, _command(lambda _: [sys.executable, "-c", "pass"]), 3),
    Metric("startup_help_ms", "ms", 20, _moxtral("--help"), 3),
    Metric("startup_version_ms", "ms", 20, _moxtral("--version"), 3),
    Metric("agent_schema_ms", "ms", 20, _moxtral("agent", "--schema"), 3),
    Metric(
        "ocr_dry_run_batch_ms",
        "ms",
        10,
        _command(lambda env: [*MOXTRAL, "ocr", "--dry-run", "--json", *env.docs]),
    ),
    Metric("peak_rss_help_kb", "KiB", 10, _peak_rss, available=POSIX_RSS),
    Metric("ocr_batch_fake_gateway_ms", "ms", 10, _fresh_batch(_ocr_job)),
    Metric("ocr_all_duplicates_ms", "ms", 10, _all_duplicates),
    Metric("transcribe_batch_fake_gateway_ms", "ms", 10, _fresh_batch(_transcribe_job)),
    Metric("test_suite_s", "s", 3, _command(lambda _: PYTEST, 1.0), 1),
    Metric("build_s", "s", 3, _build_time, 1),
    Metric("wheel_kb", "KiB", 1, _artifact_kb("wheel"), 0),
    Metric("sdist_kb", "KiB", 1, _artifact_kb("sdist"), 0),
)


def _summarize(unit: str, samples: list[float]) -> Stats:
    if len(samples) > 1:
        q1, _, q3 = statistics.quantiles(samples, n=4, method="inclusive")
    else:
        q1 = q3 = samples[0]
    return Stats(
        unit=unit,
        runs=len(samples),
        median=round(statistics.median(samples), 3),
        min=round(min(samples), 3),
        max=round(max(samples), 3),
        iqr=round(q3 - q1, 3),
    )


def _measure(metric: Metric, env: Env) -> Stats:
    print(f"running {metric.name}...", file=sys.stderr, flush=True)
    sample = metric.prepare(env)
    for _ in range(metric.warmup):
        sample()
    return _summarize(metric.unit, [sample() for _ in range(metric.runs)])


def _write_files(directory: Path, stem: str, suffix: str, count: int, seed: int) -> tuple[str, ...]:
    directory.mkdir()
    paths = [directory / f"{stem}-{number:03d}{suffix}" for number in range(count)]
    for number, path in enumerate(paths):
        path.write_bytes(random.Random(seed + number).randbytes(FILE_BYTES))
    return tuple(str(path) for path in paths)


@contextlib.contextmanager
def _workload() -> Generator[Env]:
    with tempfile.TemporaryDirectory(prefix="moxtral-bench-", ignore_cleanup_errors=True) as name:
        tmp = Path(name)
        docs = _write_files(tmp / "docs", "doc", ".pdf", DOC_COUNT, 0)
        audio = _write_files(tmp / "audio", "clip", ".mp3", AUDIO_COUNT, 1000)
        yield Env(tmp=tmp, docs=docs, audio=audio)


def _git(*args: str) -> str | None:
    try:
        done = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return done.stdout.strip()


def _machine() -> dict[str, object]:
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
    }


def _load_baseline() -> tuple[dict[str, Stats], dict[str, object]] | None:
    if not BASELINE_PATH.exists():
        return None
    try:
        raw = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
        if raw["schema_version"] != SCHEMA_VERSION:
            raise ValueError(f"unsupported schema_version {raw['schema_version']!r}")
        metrics: dict[str, Stats] = {
            name: Stats(**values) for name, values in raw["metrics"].items()
        }
        machine: dict[str, object] = raw["machine"]
    except (OSError, ValueError, TypeError, KeyError) as error:
        raise BenchError(f"cannot read {BASELINE_PATH}: {error}") from error
    return metrics, machine


def _compare(current: Stats, baseline: Stats | None) -> Comparison:
    if baseline is None:
        return Comparison(None, None, "new")
    diff = current.median - baseline.median
    significant = abs(diff) > max(current.iqr, baseline.iqr) and (
        abs(diff) > MIN_RELATIVE_CHANGE * abs(baseline.median)
    )
    verdict = ("slower" if diff > 0 else "faster") if significant else "same"
    delta = None if baseline.median == 0 else round(diff / baseline.median * 100, 3)
    return Comparison(baseline.median, delta, verdict)


def _document(results: dict[str, Stats], commit: str | None, dirty: bool) -> dict[str, object]:
    return {
        "schema_version": SCHEMA_VERSION,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "git_commit": commit,
        "git_dirty": dirty,
        "machine": _machine(),
        "metrics": {name: asdict(stats) for name, stats in results.items()},
    }


def _table(results: dict[str, Stats], comparisons: dict[str, Comparison] | None) -> str:
    def cell(value: float | None) -> str:
        return "-" if value is None else f"{value:.3f}"

    lines = [f"{'metric':<34} {'baseline':>12} {'current':>12} {'delta %':>9}  verdict"]
    for name, stats in results.items():
        found = None if comparisons is None else comparisons[name]
        baseline = cell(found.baseline if found else None)
        delta = cell(found.delta_pct if found else None)
        verdict = found.verdict if found else "-"
        lines.append(f"{name:<34} {baseline:>12} {stats.median:>12.3f} {delta:>9}  {verdict}")
    return "\n".join(lines)


def _write(path: Path, document: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")


def _parse(argv: list[str] | None) -> tuple[argparse.Namespace, list[Metric]]:
    parser = argparse.ArgumentParser(description="Benchmark moxtral and compare with a baseline.")
    parser.add_argument("--only", help="comma-separated metric names to run")
    parser.add_argument("--list", action="store_true", help="print metric names and exit")
    parser.add_argument("--json", action="store_true", help="print result JSON instead of a table")
    parser.add_argument(
        "--update-baseline", action="store_true", help="also write benchmarks/baseline.json"
    )
    args = parser.parse_args(argv)
    available = {metric.name: metric for metric in METRICS if metric.available}
    if args.list:
        print("\n".join(available))
        raise SystemExit(0)
    names = args.only.split(",") if args.only else list(available)
    unknown = [name for name in names if name not in available]
    if unknown:
        parser.error(f"unknown or unavailable metrics: {', '.join(unknown)}")
    if args.update_baseline and args.only:
        parser.error("--update-baseline needs a full run; drop --only")
    return args, [available[name] for name in names]


def main(argv: list[str] | None = None) -> int:
    args, selected = _parse(argv)
    commit = _git("rev-parse", "--short", "HEAD") or None
    dirty = bool(_git("status", "--porcelain"))
    started = time.perf_counter()
    try:
        baseline = _load_baseline()
        with _workload() as env:
            results = {metric.name: _measure(metric, env) for metric in selected}
    except BenchError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    document = _document(results, commit, dirty)
    comparisons = None
    if baseline is not None:
        stored, machine = baseline
        comparisons = {name: _compare(stats, stored.get(name)) for name, stats in results.items()}
        if machine != document["machine"]:
            print(
                f"warning: baseline machine {machine} differs from {document['machine']}",
                file=sys.stderr,
            )
    latest = dict(document)
    latest["metrics"] = {
        name: {**asdict(stats), **(asdict(comparisons[name]) if comparisons else {})}
        for name, stats in results.items()
    }
    _write(LATEST_PATH, latest)
    if args.update_baseline:
        _write(BASELINE_PATH, document)

    print(json.dumps(latest, indent=2) if args.json else _table(results, comparisons))
    print(f"total {time.perf_counter() - started:.1f}s", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
