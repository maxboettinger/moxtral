# OCR annotations, block confidence and Voxtral 3 context: design and plan

Status: approved by Max on 14 December 2026, with the raw JSON string in the envelope, the
`--context-bias-file` option, a PR that Max merges, and a live test of at most 10 synthetic pages.
Baseline: `e32103e` (v0.6.0), checked 14 December 2026.

## Facts this design rests on

Sources: [annotations guide](https://docs.mistral.ai/studio/document-processing/annotations),
[OpenAPI](https://docs.mistral.ai/openapi.yaml),
[block confidence note](https://docs.mistral.ai/resources/release-notes/2026-07-16-ocr-api-block-confidence-scores),
[bias guide](https://docs.mistral.ai/studio/audio/speech-to-text/bias-context-and-vocabulary),
and the published `mistralai` wheels.

| Fact | Evidence |
| --- | --- |
| Block confidence (enum and response types) first ships in SDK 2.9.0. 2.6.0 raises a `ValidationError` before HTTP. | Wheels 2.6.0 to 2.10.1 |
| The SDK default of `include_blocks` changed from false (2.7.0) to true (2.7.2 and later). | `mistralai/client/ocr.py` in each wheel |
| moxtral sends `include_blocks` only when the flag is set. moxtral 0.6.0 from PyPI resolves SDK 2.10.1, so those installs already get blocks nobody asked for. The lockfile hides this in development. | `mistral_client.py:180`, `pyproject.toml` |
| `block` returns the page scores plus `confidence_scores` on each block. `word` returns no block scores. | Release note, OpenAPI |
| Both annotation formats accept only `{"type": "json_schema", "json_schema": {...}}`. | Annotations guide |
| `document_annotation` and `pages[].images[].image_annotation` are JSON strings or null. | OpenAPI, SDK types |
| A prompt exists only for document annotation and needs `document_annotation_format`. | Annotations guide |
| Image annotation works without `include_image_base64`. `image_limit` and `image_min_size` decide which images are annotated. | Annotations guide |
| Document annotation reads the Markdown and the first eight extracted images. | Annotations guide |
| OCR 4.1 costs $4 per 1,000 pages, $5 annotated. `usage_info` has no annotated-page count. | Pricing page, SDK types |
| Voxtral 3 has no entry cap. Entries may be phrases, sentences or paragraphs. Above the context window the API returns 400 and shortens nothing. | Bias guide |
| Voxtral 2 keeps the documented 100-entry limit. | Voxtral 2 guide |

Not documented: the JSON Schema keywords the server accepts, whether `strict` needs
`additionalProperties: false`, when an annotation is null, and what `block` does with
`include_blocks: false`. The official pages disagree on the Voxtral 3 context window (32K or 65,536
tokens), so moxtral states no number and does no token estimate.

## 1. Structured extraction

```sh
moxtral ocr invoice.pdf --document-schema invoice.schema.json
moxtral ocr invoice.pdf --document-schema invoice.schema.json \
  --document-prompt "Amounts are in EUR. Use null for a missing field."
moxtral ocr report.pdf --image-schema chart.schema.json --image-min-size 200
```

- `--document-schema FILE`, `--document-prompt TEXT`, `--image-schema FILE` on `ocr`.
- A file holds a bare JSON Schema. moxtral adds the wrapper: `type: json_schema`, `strict: true`, and
  the fixed name `document_annotation` or `image_annotation`. The schema is sent unchanged.
- Both schemas work in one request and with every other OCR option.
- `--image-limit` and `--image-min-size` now need `--include-images` or `--image-schema`.

Validation, once, before any source, exit 2, also under `--dry-run`:

- unreadable file, invalid UTF-8, invalid JSON (including `NaN`)
- a top level that is not an object with `"type": "object"`. This catches a sample document passed as
  a schema, and the `response_format` wrapper, which gets its own message.
- `--document-prompt` without `--document-schema`, or blank
- Messages name the option and the position, never the content.

The API checks the rest of the schema. No JSON Schema dependency is added.

Request type: `OcrRequest` gets `document_schema: str | None`, `document_prompt: str | None` and
`image_schema: str | None`. The schemas are compact JSON text with the key order kept, so the request
stays immutable. The gateway decodes them.

Metadata (envelope `request`, dry run, fingerprint):

```json
"document_annotation": {"schema_sha256": "...", "prompt_sha256": null},
"image_annotation": {"schema_sha256": "..."}
```

- Each key exists only when its option is used. An unused option adds nothing, so every existing index
  entry still matches.
- The digest goes over the compact JSON, so whitespace changes do not force a paid rerun. A changed
  key order does, because it can change the output.
- Schema text, prompt text and file paths are not saved.

Output:

- JSON: `envelope.response` keeps the API's JSON strings. No contract change. jq:
  `.envelope.response.document_annotation | fromjson`.
- Markdown: a `## Document annotation` section with a fenced `json` block before the first page, and
  `### Image annotation: <id>` blocks at the end of the page that holds the image. Output without
  annotations stays byte-identical.
- Text that is not valid JSON is fenced as plain text, so a paid result is never lost.
- A missing or invalid document or image annotation writes a warning to stderr that names `--force`.
  The source still counts as succeeded and is indexed. `--quiet` hides the warning, as for the index
  warning.

## 2. Block confidence

```sh
moxtral ocr scan.pdf --confidence block --json --quiet
```

- `--confidence none|page|word|block`.
- `block` turns on `include_blocks`, as `--diarize` turns on segments on Voxtral 3. With and without
  `--include-blocks` give the same request and fingerprint.
- The gateway always sends `include_blocks` explicitly. This keeps today's documented behaviour on new
  SDKs and fixes the PyPI installs.
- No client check of the model. Help says it needs OCR 4.1.
- Dependency: `mistralai>=2.9.0,<3`, locked at 2.10.1, the version PyPI users get. 822 existing tests
  and ty pass on 2.9.0 and on 2.10.1.

## 3. Voxtral 3 context

```sh
moxtral transcribe call.mp3 --context-bias "Alder Creek Design" \
  --context-bias "A support call about a delayed headset order."
```

- The 100-entry limit applies to Voxtral 2 only.
- Unknown models get no limit, per the existing rule "unknown ids get no client-side rules".
- `voxtral-mini-transcribe-26-02`, a documented Voxtral 2 alias, joins the Voxtral 2 list. Without it
  that alias would lose its limit.
- Blank entries stay an error on every model.
- Entries are still saved as given in the request metadata, as today.

Vocabulary file: `--context-bias-file FILE`.

- UTF-8, one entry per line, outer whitespace removed, blank lines ignored, no comment syntax.
- Entries follow those of `--context-bias`. The Voxtral 2 limit counts both.
- A file without entries is a usage error.
- The same entries by flag or by file give the same fingerprint.

## Unchanged

NDJSON schema 2, envelope 1, index 1, exit codes, stdout and stderr rules, lazy SDK import, retries,
interrupt handling, duplicate protection. `moxtral agent --schema` needs no change, because `request`
and `response` are open objects there.

## Tasks

One worktree, one task at a time, because all tasks share `models.py`. One commit per task. Tests first.

| # | Task | Files | Agent |
| --- | --- | --- | --- |
| 1 | SDK floor, explicit `include_blocks`, `--confidence block` | `pyproject.toml`, `uv.lock`, `models.py`, `mistral_client.py`, `cli/ocr.py`, tests | Claude Sonnet 5.5 |
| 2 | Voxtral 3 context, plus `--context-bias-file` | `models.py`, `cli/transcribe.py`, `cli/common.py`, tests | GPT-6.2 Sol |
| 3 | Annotations: options, request, gateway, metadata, Markdown, warning | `models.py`, `mistral_client.py`, `cli/ocr.py`, `cli/runner.py`, `formatters.py`, tests | Claude Opus 5.5 |
| 4 | Guide, README, changelog, `CLAUDE.md`, package `docs.md` | docs only | Claude Sonnet 5.5 |
| 5 | `scripts/check.py` on mxn through `maxapp remote`, then one independent `council code` review, fixes, and a rerun | | Lead and council |

## Acceptance

- Offline tests send real SDK requests through an `httpx.MockTransport`: annotation bodies, `block`,
  explicit `include_blocks: false`, 101 and 1,000 context entries by upload and by URL, and nested
  block scores and image annotations through the response mapping.
- Invalid schemas, a lone or blank prompt, and 101 entries on Voxtral 2 exit 2 before any gateway or
  key lookup, also under `--dry-run`. Voxtral 3 and unknown models accept 101.
- Fingerprints of requests without new options equal digests pinned from `e32103e`.
- Each of the new options changes the fingerprint. Reformatted schema whitespace does not.
- Schema and prompt text appear in no saved file, dry run, index entry or stderr line without `--debug`.
- Markdown without annotations equals the current output.
- Every command in the guide, README and help runs under `--dry-run`.
- The full gate passes on mxn.

## Not in scope

Speaker references, hosted batching, realtime, TTS, embeddings, chat, SDK 3, schema validation of the
returned annotation, release, merge, local install.
