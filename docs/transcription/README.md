# CUTTO external transcription CLI v1

This reference describes the interface that a transcription executable implements
to integrate with CUTTO. The JSON schemas and synthetic examples come from the
CUTTO v1 contract. This project provides `cutto-transcribe info` and
`cutto-transcribe doctor`. The `transcribe` command and release-pair
verification are planned.

## Commands

```text
transcriber info
transcriber transcribe --input /path/to/audio.flac --output /path/to/transcript.json
transcriber doctor
```

`transcriber` stands for the selected executable. CUTTO launches it directly with
separate arguments and absolute paths, which may contain spaces or Unicode.

- `info` writes a single UTF-8 JSON object to stdout conforming to the
  [info schema](info.schema.json). It reads local metadata and effective settings
  without loading models, reading media or making network requests.
- `transcribe` reads the supplied audio without modifying it and writes a single
  UTF-8 JSON object conforming to the [transcript schema](transcript.schema.json).
  CUTTO supplies a fresh output path in a private temporary directory. It reads
  the file after the executable exits successfully. Independent CUTTO processes
  may invoke the executable concurrently.
- `doctor` checks local configuration and dependencies without processing media
  or initiating billable work.

Commands exit zero on success and nonzero on failure. Send diagnostics to stderr
and keep secrets out of diagnostics and JSON. CUTTO reads stdout only for `info`.
CUTTO allows 10 seconds for `info`, 2 minutes for excerpt transcription and 1 hour
for full transcription.

## Provider identity

| Field | Meaning |
| --- | --- |
| `protocol_version` | Exact CLI and JSON contract, `1` for this reference. |
| `module_id` | Globally unique module identifier, stable across releases and installations. |
| `module_version` | Executable's release version. |
| `model_id` | Effective model identifier suitable for display. |
| `cache_identity` | Stable identifier for the model, its pinned revision and output-affecting settings. |

Pin the model revision. Whenever weights, decoding, alignment, diarization,
punctuation or another effective setting changes result compatibility, change
`cache_identity`. Equivalent reinstalls and executable moves preserve it. Keep
machine-specific paths and secrets out of identity fields.

CUTTO compares `protocol_version`, `module_id`, `model_id` and `cache_identity`
with the saved selection before sending audio. The transcript's `provider` object
reports the effective identity and module release version. CUTTO checks the same
four fields again before accepting the transcript. It can reuse a compatible
cached transcript without invoking the executable.

## Audio and timestamps

The v1 input is mono 16 kHz FLAC. Time zero is the first decoded sample of that
file. Internal resampling, chunking and alignment must preserve timestamps on the
supplied file's clock. Use finite seconds and ensure each interval satisfies
`0 <= start_sec < end_sec <= decoded duration`. Sort `words` and `sound_events`
separately by nondecreasing start time. Overlapping intervals are allowed. Preserve
real gaps between items and leave silence without word entries.

## Transcript JSON

The transcript contains `provider`, `language` and `words`. A language code
contains two or three ASCII letters and may have an optional four-letter script
and a two-letter or three-digit region, joined by hyphens. Examples include `en`,
`pt-BR` and `zh-Hant-TW`. Use `und` for an undetermined language. Use an empty
`words` array when no speech is recognized.

Each word contains `text`, `start_sec` and `end_sec`. Attach punctuation to the
adjacent word it belongs to. Optional `leading_text` is whitespace before a word
or an empty string for adjacent words without a space. When omitted, CUTTO inserts
one space between words and leaves the first word without a prefix.

Optional `language_confidence` and word `confidence` values range from 0 to 1.
Omission indicates unknown confidence. Optional word `speaker_id` labels belong
to the result. Set the optional `end_doubtful` flag to true when the end estimate
is uncertain. The interval must still be valid. Optional `sound_events` contains
timed audible events with `text`, `start_sec` and `end_sec`. CUTTO merges words
and events by start time, preserves each array's order and places words first at
ties.

CUTTO validates the result against the supplied audio, restores timestamps to the
original source clock and owns the canonical transcript and cache. The executable
only needs access to the supplied audio and output paths.

- [Example `info` output](examples/info.json)
- [Minimal transcript](examples/transcript-minimal.json)
- [Transcript with optional fields](examples/transcript-rich.json)
