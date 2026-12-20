# Transcription CLI v4

The v4 interface consists of the following commands and their JSON formats.
Paths can contain spaces and Unicode. Pass each path as one argument.

```text
cutto-transcribe info
cutto-transcribe transcribe --input /path/to/audio.flac --output /path/to/transcript.json --language <code>
cutto-transcribe doctor
```

- `info` writes a single UTF-8 JSON object to stdout conforming to the
  [info schema](info.schema.json). It reads local metadata and effective settings
  without network access, loading models or reading media.
- `transcribe` reads the supplied audio and publishes a UTF-8 JSON object to
  the requested output path on success. The output conforms to the
  [transcript schema](transcript.schema.json). Use a different output path
  for each concurrent invocation.
  Supply `--language` with a code from `info.supported_languages`. The module uses
  that language for recognition and word alignment. A missing or unsupported
  language is rejected before the module processes audio or loads models.
- `doctor` checks the local CPU runtime, FFmpeg tools, native alignment helper
  and model bundle without processing media or starting billable work. It verifies
  that the Whisper tokenizer has a matching language token for each declared
  alignment language.

Commands exit zero on success and nonzero on failure. Diagnostics go to stderr.
The [installation guide](../../INSTALL.md) describes the `download-models` and
`self-test` maintenance commands.

Older releases with automatic language detection can choose the wrong language, especially on
short or noisy excerpts. Pass the spoken language explicitly for excerpts and full recordings.
CLI v4 requires this for every transcription.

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

Emit `preparing` first and use only the fields shown for each phase. The first
`transcribing` event reports `processed_seconds: 0` and a finite positive
`total_seconds` equal to the input duration. Report the handled position on the
input file's clock, including skipped silence. Later updates must strictly
increase `processed_seconds` up to the same `total_seconds`. Repeated positions
do not count as progress.

With no speech, the module may go directly from `preparing` to `finalizing`.
Finalization covers remaining processing such as alignment and speaker
assignment. Read the transcript after the command exits successfully.

## Provider identity

| Field | Meaning |
| --- | --- |
| `protocol_version` | CLI and JSON contract version, `4` for this reference. |
| `module_id` | Stable identifier of the module across releases and installations. |
| `module_version` | Module release version. |
| `model_id` | Effective model identifier for display. |
| `cache_identity` | Identifier of the pinned model and settings that affect output compatibility. |
| `supported_languages` | Nonempty list of supported language codes, sorted lexicographically and without duplicates. The reserved result code `und` is excluded. |

The transcript's `provider` object contains the same fields as `info`.
Hosts must validate `protocol_version` independently of `module_version` and `cache_identity`.
Equivalent reinstalls and executable moves keep the same cache identity. The
CLI protocol version and its capability metadata do not enter the cache identity
calculation.

The module derives `supported_languages` from the pinned model manifest. A
language is supported when the manifest declares both `alignment/<language>/model.onnx`
and `alignment/<language>/metadata.json`. The directory code must have two or
three lowercase ASCII letters and match the Whisper language token exactly.
The current bundle supports `en` and `ru`.

## Audio and timestamps

The input is mono 16 kHz FLAC. Time zero is the first decoded sample. The module
processes the complete file, including its pauses. Timestamps are finite seconds
on the input's clock. Each interval satisfies
`0 <= start_sec < end_sec <= decoded duration`. Words and sound events are each
sorted by nondecreasing start time. Intervals may overlap. Digital silence
is skipped by recognition and produces neither words nor issues.

If the acoustic alignment lacks evidence for a recognition segment, the
module retries with normalized audio. It can omit an unsupported segment and
still return words from the rest of the recording on the original clock.
If a low-evidence segment also has an unusually long word interval,
the normalized audio must support one of its dictionary words or the combined
letter sequence of those words, when the dictionary can represent any of them.

A word stretched over a pause may move to a shorter interval when the model
supports exactly one placement near either edge of the original interval.
Without a unique placement, the module keeps the interval and sets
`end_doubtful`.

## Transcript JSON

The required fields are `provider`, `language`, `words` and
`transcription_issues`. A language code contains two or three ASCII letters
and may have an optional four-letter script and a two-letter or three-digit
region, joined by hyphens. Examples include
`en`, `pt-BR` and `zh-Hant-TW`. When the transcript contains words, `language`
reports the requested code from `provider.supported_languages`.
With an empty `words` array, the module returns the reserved code `und`.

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

The `transcription_issues` array lists affected recognition windows in
nondecreasing start time, using the same input clock and interval bounds as
words. It is empty when no issues are reported. Each issue contains
`start_sec`, `end_sec`, `type` and a nonblank `description`. Exactly one
issue is reported for each affected window. Its interval covers the entire
window.

| Type | Meaning |
| --- | --- |
| `decoder_limit` | Whisper reached its token limit without an end token. The window contributes no words and transcription continues with subsequent windows. |
| `suspected_loop` | Whisper completed a window with at least 10 consecutive copies of a word or phrase before alignment. The comparison extracts Unicode alphanumeric runs after NFC normalization, then casefolds each run and treats ё and е alike. The description includes the repeat count. The text goes through ordinary alignment and may contain genuine repetitions. |

Issues are preserved when alignment produces no words or every window fails.
Other processing failures still produce a nonzero exit.

- [Example `info` output](examples/info.json)
- [Minimal transcript](examples/transcript-minimal.json)
- [Transcript with optional fields](examples/transcript-rich.json)
