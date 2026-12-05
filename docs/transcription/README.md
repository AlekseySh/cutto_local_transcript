# Transcription CLI v1

The v1 interface consists of the following commands and their JSON formats.
Paths can contain spaces and Unicode. Pass each path as one argument.

```text
cutto-transcribe info
cutto-transcribe transcribe --input /path/to/audio.flac --output /path/to/transcript.json
cutto-transcribe doctor
```

- `info` writes a single UTF-8 JSON object to stdout conforming to the
  [info schema](info.schema.json). It reads local metadata and effective settings
  without loading models or reading media.
- `transcribe` reads the supplied audio and publishes a UTF-8 JSON object to
  the requested output path on success. The output conforms to the
  [transcript schema](transcript.schema.json). Use a different output path
  for each concurrent invocation.
- `doctor` checks the local CPU runtime, FFmpeg tools, native alignment helper
  and model bundle without processing media.

Commands exit zero on success and nonzero on failure. Diagnostics go to stderr.
The [installation guide](../../INSTALL.md) describes the `download-models` and
`self-test` maintenance commands.

## Optional progress

Set `CUTTO_TRANSCRIPTION_PROGRESS=1` for UTF-8 JSON Lines progress events on
stderr. Each event is flushed as one line of up to 4096 bytes before the newline.

```json
{"phase":"preparing"}
{"phase":"transcribing","processed_seconds":0,"total_seconds":2700}
{"phase":"transcribing","processed_seconds":900,"total_seconds":2700}
{"phase":"transcribing","processed_seconds":2700,"total_seconds":2700}
{"phase":"finalizing"}
```

Events appear in phase order. Recognition reports the handled position on the
input file's clock, with a fixed positive duration and nondecreasing position.
A silent input can go directly from preparation to finalization. Finalization
covers remaining processing such as alignment and speaker assignment. Read the
transcript after the command exits successfully.

## Provider identity

| Field | Meaning |
| --- | --- |
| `protocol_version` | CLI and JSON contract version, `1` for this reference. |
| `module_id` | Stable identifier of the module across releases and installations. |
| `module_version` | Module release version. |
| `model_id` | Effective model identifier for display. |
| `cache_identity` | Identifier of the pinned model and settings that affect output compatibility. |

The transcript's `provider` object contains the same fields as `info`.
Equivalent reinstalls and executable moves keep the same cache identity.

## Audio and timestamps

The input is mono 16 kHz FLAC. Time zero is the first decoded sample. Timestamps
are finite seconds on the input's clock. Each interval satisfies
`0 <= start_sec < end_sec <= decoded duration`. Words and sound events are each
sorted by nondecreasing start time. Intervals may overlap. Silence has no word
entries.

When a segment has no lexical acoustic support, or contains an isolated word
with a minimal alignment span and no supporting frames, the module rechecks
the same speech hypothesis after normalizing the audio. A segment still lacking
support may be omitted while recognition of the rest of the input continues.
For ordinary timings, the normalized pass can improve the alignment when it
supports letters from the hypothesis. An unusually long interval without
support in the original acoustic pass also needs a matching word or full
letter sequence in the normalized pass when at least one word uses the
alignment dictionary. The module uses the corroborating acoustic evidence to
check for a shorter placement near either boundary.
An interval without a unique supported placement keeps its timing and carries
`end_doubtful`.

## Transcript JSON

The required fields are `provider`, `language` and `words`. A language code
contains two or three ASCII letters and may have an optional four-letter script
and a two-letter or three-digit region, joined by hyphens. Examples include
`en`, `pt-BR` and `zh-Hant-TW`. The module recognizes Russian and English.
No recognized words yields an empty `words` array and language `und`.

Each word contains `text`, `start_sec` and `end_sec`. Punctuation stays with the
adjacent word it belongs to. Optional `leading_text` contains whitespace before
a word or an empty string for adjacent words without a space. Consumers may
render one space between words when the field is omitted, with no prefix on the
first word.

Optional `language_confidence` and word `confidence` values range from 0 to 1.
Omission indicates unknown confidence. Optional word `speaker_id` labels are
local to the result. An optional true `end_doubtful` flags an uncertain end with
a valid interval. Optional `sound_events` contains timed audible events with
`text`, `start_sec` and `end_sec`.

- [Example `info` output](examples/info.json)
- [Minimal transcript](examples/transcript-minimal.json)
- [Transcript with optional fields](examples/transcript-rich.json)
