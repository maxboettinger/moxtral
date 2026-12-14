# Named speakers implementation plan

> **For agentic workers:** Use superpowers:executing-plans for task tracking. Max requires T3 delegates for implementation. The lead coordinates, verifies and reviews.

**Goal:** Identify known speakers in recorded audio with a repeatable CLI option.

**Architecture:** Keep Click parsing separate from binary input validation. Carry
immutable clips through the existing transcription service to the lazy SDK gateway.
Reuse the runner for duplicate checks, output, persistence and interruption handling.

**Tech stack:** Python 3.11+, uv, Click, standard library wave, mistralai 3.11.0, HTTPX2.

**Spec:** [Named speakers](../specs/2026-12-14-named-speakers.md). Approved by Max on 14 December 2026 for delegated implementation and offline checks.

## Global constraints

Base `f02729d`. Recheck remote main before implementation. Stop on overlapping
changes, an unapproved dependency, a privacy failure without an in-scope fix, or
a required contract change. Show the evidence to Max. No live calls, credentials,
real media, publication, version bump, local install, push or merge in this plan.
Keep synchronous behavior without references, NDJSON v2, envelope/index v1 and
exit codes 0/1/2/3/130. Use synthetic in-memory PCM and isolated temporary homes.
Short pytest IDs on Windows. The lead runs checks through maxapp remote on mxn.
Work sequentially in the assigned worktree. Each implementation task ends in a
local commit of just its changes, tests and docs. No release decision in this plan.

## Review focus

1. A response error quotes the multipart body even under SDK debug logging.
2. The reference file changes between the duplicate check and a retry.
3. A WAV header claims valid duration but the data ends early.
4. A signed URL follows a valid source and would appear in an abort record.
5. A paid result contains only anonymous labels or has broken segment times.

## Task 1: Migrate the SDK and preserve errors

Owner: T3 Astra, high effort. Modify `pyproject.toml`, `uv.lock`,
`src/moxtral/errors.py`, `tests/test_errors.py`, `tests/test_cli_root.py`,
`tests/test_mistral_client.py` and the unreleased dependency note in `CHANGELOG.md`.

- [ ] Update the dependency bounds to `mistralai>=3.11.0,<4` and
  `httpx2>=2.13.0,<3`. Resolve with uv, lock 3.11.0 and inspect the lock diff.
  Keep the lazy gateway factory and its injectable client contract.
- [ ] Move transport fixtures to `httpx2.MockTransport`. In
  `test_transport_failure_classification`, show that read timeouts and connect
  failures lose `api_error` before updating the lazy checks in `errors.py`.
  Check HTTP 401/422/429/503 translation, redaction and client closure.
  Assert CLI help and dry runs import neither HTTP client, Pydantic nor the SDK.
- [ ] Run the command below, capture the failing assertion, then migrate the two
  lazy exception checks. Preserve the existing HTTP status and retry logic.
  Test a 503 followed by a success with equal file payloads, exactly one request
  for retries=0 and explicit timeout propagation. Keep all existing OCR wire tests,
  large bias lists, local multipart and URL form assertions.

```sh
maxapp remote --host mxn uv run --locked pytest -q tests/test_errors.py tests/test_cli_root.py tests/test_mistral_client.py tests/test_ocr_cli.py tests/test_transcribe_cli.py
```

- [ ] Repeat until green. Commit `build: migrate Mistral requests and errors to HTTPX2`.

## Task 2: Validate and fingerprint reference clips

Owner: T3 Sonnet. Create `src/moxtral/speakers.py` and `tests/test_speakers.py`.
Modify `src/moxtral/models.py`, `src/moxtral/sources.py`,
`tests/test_sources.py`, `tests/test_models.py`, `tests/test_dedupe.py`
and `tests/conftest.py` for a small synthetic WAV factory.

- [ ] Start with failing tests for the spec's name, model and clip rules.
  Cover 0, 1, 8 and 9 references, blank and duplicate names, Unicode, extra
  equals signs in paths, invalid schemes, directories, missing and unreadable files.
  Test exactly 3 and 15 seconds and one frame outside each boundary. Include
  oversized, truncated, compressed and invalid headers. Never include bytes in IDs.
- [ ] In `models.py` define a frozen slotted `SpeakerReference(name: str, wav: bytes)`
  with both fields hidden from repr. Keep this module independent of file readers.
  In `sources.py` extract the Windows drive and scheme parsing from `resolve_source`.
  Expose `require_local_path(value: str) -> None` for option validation. Reject
  schemes and malformed URLs without printing input. Test unchanged URL resolution
  and Windows paths. Reuse this check for reference paths before opening them.
- [ ] Implement `read_speakers(values: tuple[str, ...]) ->
  tuple[SpeakerReference, ...]` in `speakers.py`. Validate count and names before
  file reads. Bound each read at 8 MiB plus one byte. Rebuild the PCM WAV in
  memory without extra chunks. Reject malformed dimensions before allocating
  from header values. Translate failures to safe positional `InputError` messages.
  Leave the UTF-8 helper alone.
- [ ] Append `speaker_references: tuple[SpeakerReference, ...] = ()` to
  `TranscriptionRequest` and the factory's keyword options. Restrict only
  reference requests to the six recorded IDs in the spec. Normalize diarization
  before the existing timestamp checks. Use the existing metadata builder for
  the optional digest. No path or raw name in the metadata.
- [ ] Run this command before and after the change. Pin a known digest independently
  of production helpers. Check aliases, v2, realtime, unknown models, language,
  timestamp rules, order, moved files, WAV tags, changed bytes and swapped names.
  Keep all prior digest fixtures unchanged.

```sh
maxapp remote --host mxn uv run --locked pytest -q tests/test_speakers.py tests/test_sources.py tests/test_models.py tests/test_dedupe.py
```

- [ ] Commit on green as `feat: validate and fingerprint speaker references`.

## Task 3: Protect reference requests and diagnostics

Owner: T3 Opus. Modify `src/moxtral/mistral_client.py`, `src/moxtral/errors.py`,
`tests/test_mistral_client.py` and `tests/test_errors.py`. Consume the validated
request from task 2. Preserve `MistralGateway.transcribe`'s public signature.

- [ ] Start with a failing gateway test for two names and a third
  anonymous speaker. Exercise the real gateway with HTTPX2 MockTransport and
  synthetic audio. Assert a single JSON multipart part named `speaker_references`
  with both exact name-to-base64 pairs, one primary audio part, diarization and
  segment timestamps. Assert absence on existing calls. Verify retries reuse
  identical clips after the source reference is replaced.
- [ ] Encode only at the SDK boundary. For reference requests use a silent
  SDK logger via the documented client constructor. Translate errors at that
  boundary to safe categories with status preserved and original chain suppressed.
  Omit advice to inspect unsafe bodies. Strip any echoed reference map and redact
  encoded clips in response keys and values before returning to the service.
  Exercise SDK validation failures, HTTP errors and a successful response with
  echoed data. Check `MISTRAL_DEBUG=1`, representations and formatted exception
  chains. Preserve KeyboardInterrupt and ordinary debug detail without references.

```sh
maxapp remote --host mxn uv run --locked pytest -q tests/test_mistral_client.py tests/test_errors.py
```

- [ ] Run before and after the change. Commit on green as
  `feat: send speaker references without exposing clips in diagnostics`.

## Task 4: Expose named speakers in the CLI

Owner: T3 Astra, high effort. Modify `src/moxtral/cli/transcribe.py` and
`src/moxtral/formatters.py`. Use the existing service and runner. Test in
`tests/test_{transcribe_cli,formatters,batch_cli,schema,agent_cli,storage}.py`.

- [ ] Start with a failing CLI test. Exercise the real gateway over mock HTTP
  with `--debug` and `MISTRAL_DEBUG=1`. Check logs, stderr, stdout, saved files
  and the index on success and failure for reference paths, bytes, base64, API
  keys and signed URLs. Only recognized names may appear in transcript output.
- [ ] Add repeatable `--speaker NAME=FILE` via Click. Call `validate_options`
  before `run_batch`. When references are supplied, call `require_local_path`
  for every recording. Reject a signed URL even after a valid path. Keep per-source
  filesystem checks in the runner. Pass the tuple from `read_speakers` to the factory.
- [ ] Reuse the segment formatter and its validity checks. For reference requests
  prefer `speaker_id` and escape Markdown metacharacters in labels. Check Unicode,
  anonymous-only, overlap, missing IDs and invalid times. Preserve raw response
  labels. Return a single safe warning through `BatchPlan.result_warning` for
  missing labels or unusable segments. Verify paid results still save, index and
  skip on rerun. Check quiet mode, no-save, mixed success, Ctrl-C and closed pipes.
- [ ] Include help, `README.md`, `src/moxtral/data/agent_guide.md`, `CHANGELOG.md`,
  `CLAUDE.md`, `src/moxtral/docs.md` and `src/moxtral/cli/docs.md` in this commit.
  Document limitations and privacy before the example. Test keyless dry-run,
  no-key duplicate skip, changed association, `--force`, malformed input exit 2
  with no stdout, and existing NDJSON, envelope, index and exit contracts.

```sh
maxapp remote --host mxn uv run --locked pytest -q tests/test_mistral_client.py tests/test_transcribe_cli.py tests/test_formatters.py tests/test_batch_cli.py tests/test_schema.py tests/test_agent_cli.py tests/test_storage.py tests/test_dedupe.py
```

- [ ] Run before implementation and after integration. Commit on green as
  `feat: name speakers in recorded transcripts with local WAV clips`.

## Task 5: Verify and independently review

Owner: lead orchestrator plus a fresh T3 reviewer. No implementation by the lead.

- [ ] Inspect all commits against the spec and run the complete gate on mxn.

```sh
maxapp remote --host mxn uv run --locked python scripts/check.py
```

- [ ] Require exit 0 for lint, formatting, types, tests, lock and builds. Delegate
  the committed branch review using the T3 final review brief and base `f02729d`.
  Ask reviewers to inspect the five risks above and unchanged behavior without flags.
- [ ] Delegate fixes within the approved scope. Repeat affected tests, the complete
  gate and independent review after fixes. Report unresolved findings to Max.
  Distinguish mock serialization from live recognition. Show the unreleased
  changelog and wait for separate authorization before any release action.
