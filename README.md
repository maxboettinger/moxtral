<h1 align="center">
  <picture>
    <source srcset="docs/moxtral.png">
    <img src="https://raw.githubusercontent.com/maxboettinger/moxtral/main/docs/moxtral.png" alt="moxtral" width="588">
  </picture>
</h1>

<p align="center">
  <a href="https://github.com/maxboettinger/moxtral/actions/workflows/ci.yml"><img src="https://github.com/maxboettinger/moxtral/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://github.com/maxboettinger/moxtral/actions/workflows/release.yml"><img src="https://github.com/maxboettinger/moxtral/actions/workflows/release.yml/badge.svg" alt="Release"></a>
  <a href="https://pypi.org/project/moxtral/"><img src="https://img.shields.io/pypi/v/moxtral" alt="PyPI version"></a>
  <a href="https://pypi.org/project/moxtral/"><img src="https://img.shields.io/pypi/pyversions/moxtral" alt="Python versions"></a>
  <a href="https://github.com/maxboettinger/moxtral/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-green" alt="MIT license"></a>
</p>

<p align="center">
  Turn PDFs, images and audio into Markdown with Mistral OCR and Voxtral.
</p>

```sh
moxtral ocr report.pdf
moxtral transcribe interview.mp3
```

## Quick start

Install the [CLI](https://pypi.org/project/moxtral/) with [uv](https://docs.astral.sh/uv/)
and Python 3.11 or newer. Enter your [Mistral API key](https://console.mistral.ai/) at the prompt.

```sh
uv tool install moxtral
moxtral config set api-key
```

The prompt saves your key in plain text in `~/.moxtral/config.toml`.
If you've set `MISTRAL_API_KEY`, skip the second command. The environment
variable takes precedence.

## Examples

`ocr` and `transcribe` send local files or public URLs to Mistral for processing.
Use `--dry-run` to check inputs and options offline without an API key.

```sh
# Extract the first three pages and format tables as Markdown.
moxtral ocr report.pdf --pages 0-2 --table-format markdown

# Save a transcript with speaker labels and timestamps to one file.
moxtral transcribe interview.mp3 --diarize --stdout --no-save > interview.md

# Save all scan results in the notes directory.
moxtral ocr scans/*.png --output-dir notes

# Extract the fields of a JSON Schema from an invoice.
moxtral ocr invoice.pdf --document-schema invoice.schema.json

# Bias a transcript toward your own vocabulary, one entry per line.
moxtral transcribe interview.mp3 --context-bias-file vocabulary.txt
```

A schema file holds a bare JSON Schema of an object. Annotated pages cost more.

```json
{"type": "object", "properties": {"total": {"type": "number"}}, "required": ["total"]}
```

## Named speakers in recordings

Use only recordings and voice clips you have permission to share. Each API
call sends the names and clips inline with the recording to Mistral. Shell
history and process arguments can reveal the names and paths. Consider aliases.
Matches do not verify identity.

Voxtral Mini and Small 3 are in Public Preview and excluded from
[zero data retention](https://docs.mistral.ai/admin/monitor-comply/zero-data-retention).
Mistral's [privacy policy](https://legal.mistral.ai/terms/privacy-policy/)
describes 30 rolling days of API abuse monitoring by default, with exceptions.
Reference billing is unspecified. We tested the request format offline.
Live acceptance and recognition accuracy remain unverified.

Use local recordings and up to eight local PCM WAV clips. Each clip must be
uncompressed, 3 to 15 seconds long and at most 8 MiB. Choose one voice per
clip with at least 85% speech. Mistral allows ten speakers in total.
Repeat `--speaker NAME=FILE` for each distinct name. Check the files offline first.

```sh
moxtral transcribe meeting.mp3 --speaker Alice=alice.wav --speaker "Sam Lee=sam.wav" --dry-run
moxtral transcribe meeting.mp3 --speaker Alice=alice.wav --speaker "Sam Lee=sam.wav"
```

All recordings in one command share the clips. The CLI keeps no voice profiles.
It enables diarization and segment timestamps, keeps anonymous labels for other
voices and warns if segments or labels are missing. Changing a name, clip or
pairing makes a new request. Moving a clip or reordering the flags preserves
duplicate matches. See `moxtral agent` for supported model IDs and output fields.

## Results

By default, moxtral saves Markdown and JSON for each input. OCR results go in
`~/.moxtral/ocr/` and transcripts in `~/.moxtral/transcriptions/`.
Set `MOXTRAL_HOME` to change the base directory for results, configuration and the index.

If one file fails, moxtral continues with the rest. Rerun the same command to
retry failures. For 30 days, moxtral skips the API call when it finds a saved
result with matching file contents and request options. It matches URLs by
address, so use `--force` if the file at a URL has changed.

## Scripting

Use `--stdout` for Markdown or `--json` for newline-delimited JSON.
Both flags still save files unless you add `--no-save`. Progress goes to stderr.

Preview a batch and print just the summary with [jq](https://jqlang.org/).

```sh
moxtral ocr scans/*.png --dry-run --json --quiet | jq 'select(.status == "summary")'
```

Run `moxtral ocr --help` or `moxtral transcribe --help` for all options.
The [CLI guide](https://github.com/maxboettinger/moxtral/blob/main/src/moxtral/data/agent_guide.md)
covers JSON records and exit codes. `moxtral agent --schema` prints the schema
for your installed version.

## Development

Run the project checks in a local checkout.

```sh
uv run --locked python scripts/check.py
```

[Changelog](https://github.com/maxboettinger/moxtral/blob/main/CHANGELOG.md) ·
[MIT license](https://github.com/maxboettinger/moxtral/blob/main/LICENSE)

moxtral is an independent project. Mistral AI does not sponsor or endorse it.
