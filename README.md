# CUTTO Local Transcript

A standalone command-line transcriber for Russian and English audio. It uses the
CPU, runs offline and produces word timestamps and speaker labels. Its JSON
follows the [CUTTO external transcription CLI v1](docs/transcription/README.md).

## Setup

Use CPython 3.13 on macOS 14 or newer with Apple silicon, or on Windows x64. Install
FFmpeg with both `ffmpeg` and `ffprobe` on `PATH`. The CLI also checks common
Homebrew locations on macOS and the per-user WinGet links directory on Windows.

Place the complete `whisper-turbo-fp32-beam5-nemotron-v1` bundle at
`~/.local/share/cutto-local-transcript/models/whisper-turbo-fp32-beam5-nemotron-v1`.
Set `CUTTO_LOCAL_MODELS` to the directory containing `whisper`, `alignment`
and `diarization` if the bundle lives elsewhere. The
[bundle manifest](src/cutto_local_transcript/data/local-speech-manifest.json)
lists the pinned revision and expected files. The CLI uses local files only.
The wheel includes the Silero VAD model and CPython 3.13 alignment binaries
for macOS ARM64 and Windows x64. The local build tags the wheel as
`py3-none-any`, although it runs only on those two targets. Platform-specific
wheel tags are deferred to distribution.

Install the CLI from this checkout using [uv](https://docs.astral.sh/uv/).

```sh
uv sync --locked
uv run --locked cutto-transcribe info
uv run --locked cutto-transcribe doctor
uv run --locked cutto-transcribe transcribe --input audio.flac --output transcript.json
```

`info` writes one provider JSON object to stdout without opening model weights.
`doctor` verifies the installed runtime, FFmpeg tools, packaged VAD model and
alignment helper, and the model bundle's file sizes and SHA-256 hashes. It writes
diagnostics to stderr and exits nonzero on failure. Hashing the complete model
bundle can take several seconds.

`transcribe` takes mono 16 kHz FLAC. It verifies the local model bundle before
loading it, runs Silero voice activity detection, Whisper large-v3-turbo
recognition with beam size five, Wav2Vec2 word alignment and Nemotron speaker
diarization. Whisper uses up to three speech chunks to detect one primary
language per file. Use separate inputs for recordings that switch languages.
Audio without detected speech yields an empty transcript with language `und`.
An unsupported or unclear primary language, reaching the recognition token
limit before an end token, or failed word alignment causes a nonzero exit.
Alignment fails when relative acoustic logits are identical across all
frames or when every lexical word has a native alignment score of zero.

Timestamps refer to the supplied file. A word that starts in one padded Silero
speech region and spans the entire gap to the next region gets `end_doubtful`.
The transcriber preserves the aligned interval across the gap. The transcript
is written as UTF-8 JSON after successful processing. The engine allows up to 80%
of the logical CPUs available to each process, rounded down with a minimum of one.

Convert other audio formats to the required input with FFmpeg.

```sh
ffmpeg -i recording.wav -map 0:a:0 -ac 1 -ar 16000 audio.flac
```

## Use with CUTTO

Run the CLI's `doctor` first. Then print the provider selection with the absolute
path to the installed CLI (`.exe` on Windows).

```sh
uv run --locked cutto-transcribe cutto-config
```

Finish active CUTTO work and stop CUTTO MCP. Save the printed object as UTF-8 in
`~/.cutto/transcription-provider.json` on macOS or
`%USERPROFILE%\.cutto\transcription-provider.json` on Windows. Restart CUTTO MCP,
reconnect the chat and check `get_project_status` for the selected model and
executable availability. If you use a custom `CUTTO_LOCAL_MODELS` directory,
set the variable in the environment that launches MCP so the transcriber
inherits it. Run `cutto-config` again after moving the executable
or changing the provider identity. The command only prints JSON. See the
[provider selection contract](docs/transcription/README.md#provider-identity).

CUTTO gives the transcriber up to one hour for a full transcription and 120
seconds for an excerpt. The standalone CLI has no processing time limit and can
run longer recordings outside CUTTO.

To switch back, finish active work, stop CUTTO MCP and replace the same file
with `{"provider": "elevenlabs"}`. Restart MCP and reconnect. CUTTO keeps
compatible transcripts for both providers.

### Tested combination

On December 4, 2026, module 0.1.0 (CLI v1) and CUTTO development snapshot
`4a203f7d` were checked on macOS with isolated configuration and caches. On a
303.424 s recording, the default ElevenLabs selection reused a cached transcript
with 456 words. The external module generated 411 words in 104 s and attributed
409 to two speaker labels. An excerpt also passed validation. After switching
providers and making the external executable unavailable at its saved path,
both caches could be reused without a credential request. The check left the
live project untouched.

On the same date, CUTTO snapshot `4a203f7d` was checked on macOS again with
module 0.1.1 (algorithm 2, revision `b549fca`). The isolated configuration
used the output of `cutto-config`. The external provider passed validation on
a Russian excerpt from 12 to 32 s and transcribed the full 303.424 s recording
in 98.7 s. It produced 411 words, attributed 409 to two speakers and marked
four word ends `end_doubtful`. The default ElevenLabs Scribe v2 selection
reused its 456-word transcript byte for byte. The external cache also worked
with a deliberately invalid executable path. The credential loader received
zero requests. The user's provider configuration and Resolve session were
unchanged.

A third macOS check on December 4 used module 0.1.2 (algorithm 3) with CUTTO
snapshot `4a203f7d`. The isolated configuration used the printed
`cutto-config` selection. The external provider passed validation on a
20 s Russian excerpt and transcribed the full 303.424 s recording in 95.6 s.
It produced 411 words, attributed 409 to two speakers and flagged four word
ends with `end_doubtful`. Switching back to ElevenLabs reused the identical
456-word transcript. Switching to the external provider again reused its
cache with the executable unavailable. The credential loader received zero
requests. Windows and packaged release acceptance remain pending.

## Smoke test and private benchmarks

Use a mono 16 kHz FLAC with clear Russian or English speech and supply its
expected language. The smoke test runs `doctor`, `info` and `transcribe` as
subprocesses. It checks the v1 schemas, provider identity, recognized language,
nonempty words and interval bounds against the decoded audio duration.

```sh
make smoke AUDIO=.local/ru.flac LANGUAGE=ru
make smoke AUDIO=.local/en.flac LANGUAGE=en
```

For a private benchmark, prepare independent word annotations on each input
file's clock. Keep the FLACs, annotations, transcripts and scores under
`.local/`. For example, with `ru.flac`, `en.flac` and the two reference JSON
files in `.local/benchmark/`, run this from the repository root.

```sh
for lang in ru en; do
  uv run --locked cutto-transcribe transcribe \
    --input ".local/benchmark/${lang}.flac" --output ".local/benchmark/${lang}.json" &&
  make score-speech \
    SCORE_ARGS="--reference .local/benchmark/${lang}-reference.json --prediction .local/benchmark/${lang}.json" \
    > ".local/benchmark/${lang}-scores.json"
done
```

See [Score a transcript](docs/transcription/scoring.md) for the reference
format and [transcription measurements](docs/research/transcription-benchmarks.md)
for accuracy and speed comparisons.

See [Development](DEVELOPMENT.md) for checks and benchmark data handling, and
[Native alignment](tools/native_alignment.md) for provenance and rebuild steps.
