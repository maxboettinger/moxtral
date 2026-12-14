# Named speakers for recorded audio

Approved by Max for delegated implementation, 14 December 2026. Baseline [v0.7.0](https://github.com/maxboettinger/moxtral/tree/f02729d).

## What the user gets

Give Mistral a sample of each known voice. The transcript uses names for matches and
keeps anonymous labels for everyone else. This is a transcription aid. A match does
not verify anyone's identity.

```console
moxtral transcribe meeting.mp3 --speaker Alice=alice.wav --speaker "Sam Lee=sam.wav"
moxtral transcribe --speaker Alice=alice.wav --dry-run --json call1.mp3 call2.mp3
```

Each invocation supplies its own references. All recordings in that invocation share
them. No profiles, implicit reuse, config changes or reference downloads. Names and
paths appear in shell history and process arguments. Use aliases when appropriate.
Only use recordings and clips you have permission to share.

## First version

* Repeat `--speaker NAME=FILE` up to eight times. Split at the first equals sign.
  Trim the name, preserve path whitespace, expand a leading tilde. Require a nonempty
  unique name, compared case-sensitively. Reject control characters, line breaks and
  the reserved generic labels `speaker_<digits>`. Preserve Unicode and spaces.
* Use local recordings with this option. Existing commands without it still accept
  files and URLs. The current URL identity and provenance can store a signed URL
  verbatim. Keeping URLs out of this new mode avoids a change to existing identities.
  Reject URL sources during option validation before the runner can echo them.
* Accept local uncompressed PCM WAV references up to 8 MiB each. This client limit
  bounds memory. It applies only to clips. Check the content with Python's
  [wave reader](https://docs.python.org/3.11/library/wave.html), read all advertised
  frames and require 3 through 15 seconds inclusive using integer frame counts.
  Reject malformed, truncated, empty, nonregular and unreadable inputs. Send a clean
  WAV containing the same PCM frames and audio parameters, without ancillary metadata.
  The service also accepts FLAC, MP3 and Opus. Those would need another decoder for
  comparable checks. No speech detector. Recommend one voice and at least 85% speech.
* Support the documented recorded [Mini](https://docs.mistral.ai/models/voxtral-mini-transcribe-3-0)
  and [Small](https://docs.mistral.ai/models/voxtral-small-transcribe-3-0) 3 IDs,
  including their `-3-0` and `-latest` aliases. Reject other models with references.
  Imply diarization and segment timestamps, as explicit diarization already does.
  Allow language, context bias and redundant flags. Reject word timestamps. The
  service enforces ten total speakers, which the CLI cannot count before inference.
* Invalid options fail once, exit 2, empty stdout, no service call. Identify the
  option and position without echoing the supplied value. Normal per-recording
  failures remain independent. Dry runs validate clips and predict duplicate skips
  without a key, SDK import, network request, result write or index update.

## Privacy and duplicate protection

Each paid request sends names and base64 clips inline. No Files API uploads.
Both models are in Public Preview, excluded from [zero data retention](https://docs.mistral.ai/admin/monitor-comply/zero-data-retention).
The [privacy policy](https://legal.mistral.ai/terms/privacy-policy/) describes 30 rolling
days of default API abuse monitoring, with exceptions. Disclose this in help and the
guide. List prices are $0.21 and $0.24 per recorded hour. Reference billing is unspecified.

Read each clip once before processing sources. Keep only the validated name and
clean WAV bytes in immutable memory for the run. Exclude both from diagnostic
representations. Hash the exact bytes that will be sent. The sole extra request
metadata field, `speaker_references_sha256`, is the SHA-256 hex digest of the
ASCII JSON object mapping names to lowercase SHA-256 hex digests, with sorted
keys, ASCII escapes and compact separators. Omit the field for zero references.
Renaming a file, changing WAV tags or reordering flags preserves a match. Changing
a name, sample, or association changes it. Existing request digests remain identical.

Names belong in the returned transcript and saved response when recognized. Keep
reference paths, clips, encoded data and the request map out of results, logs,
errors, traces and the index. Suppress SDK request logging for reference calls.
Restrict diagnostics for these calls to safe categories and status codes, including
under `--debug`. Never dump a body, exception chain or headers. Remove echoed
reference fields and redact echoed encoded clips before any downstream consumer.
Preserve normal API-key redaction. Avoid temporary media files.

## Output and compatibility

Preserve segment order and times. Render the returned `speaker_id` as literal text
in Markdown. Keep generic labels and overlapping segments. Never infer a name from
position. If labels or segments are unusable, preserve the paid response, existing
fallback, save and index behavior. Warn once via `BatchPlan.result_warning` unless
quiet. Generic labels alone are valid. Keep NDJSON v2, envelope and index v1,
exit codes 0/1/2/3/130, stdout separation, interruption handling and duplicate rules.

Use the official SDK. [3.3.0](https://github.com/mistralai/client-python/releases/tag/v3.3.0)
introduced the field. No compatible 2.x wheel has it. Adopt the tested 3.11.0
with [HTTPX2](https://github.com/mistralai/client-python/releases/tag/v3.0.0).
Avoid maintaining a second implementation of multipart requests, retries and errors.
Offline probes confirmed one JSON part for multiple names and exposed incorrect
timeout and connection error classification with the old HTTPX checks.

The [diarization guide](https://docs.mistral.ai/studio/audio/speech-to-text/diarize-speakers)
and [OpenAPI](https://docs.mistral.ai/openapi.yaml) describe recorded references.
The [overview](https://docs.mistral.ai/studio/audio/speech-to-text#features-by-mode)
leaves the offline cell blank. Offline tests cannot establish server acceptance,
matching accuracy or billing. No live test, private recording, upload, hosted batch,
retention change, release, publication or local install is authorized.
