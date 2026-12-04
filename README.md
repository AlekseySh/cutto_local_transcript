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
The wheel includes CPython 3.13 alignment binaries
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
`doctor` verifies the installed runtime, FFmpeg tools, packaged alignment
helper, and the model bundle's file sizes and SHA-256 hashes. It writes
diagnostics to stderr and exits nonzero on failure. Hashing the complete model
bundle can take several seconds.

`transcribe` takes mono 16 kHz FLAC. It verifies the local model bundle before
loading it. Whisper large-v3-turbo processes the entire file with beam size
five in contiguous windows of up to 28 seconds. A low-energy boundary near
the end of a window helps avoid splitting words. Each sample belongs to exactly
one window, including pauses and quiet audio. Whisper uses up to three windows
containing nonzero samples to detect one primary language per file. In mixed
files Whisper also processes all-zero windows. Their generated tokens are
discarded because digital silence cannot contain words. Even one nonzero
sample keeps the window eligible for transcription. Wav2Vec2
aligns words and Nemotron assigns speaker labels.

Use separate inputs for recordings that switch languages. All-zero PCM and
results without recognized words yield an empty transcript with language `und`.
An unsupported or unclear primary language, reaching the recognition token
limit before an end token, or failed word alignment causes a nonzero exit.
Alignment fails when relative acoustic logits are identical across all
frames or when every lexical word has a native alignment score of zero.

Timestamps refer to the supplied file and preserve aligned word intervals.
The transcript is written as UTF-8 JSON after successful processing. The engine allows up to 80%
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

CUTTO requests [progress events](docs/transcription/README.md#optional-progress-for-full-transcription)
for full files and allows 120 seconds for an excerpt. The standalone CLI has no processing time limit and can
run longer recordings outside CUTTO.

To switch back, finish active work, stop CUTTO MCP and replace the same file
with `{"provider": "elevenlabs"}`. Restart MCP and reconnect. CUTTO keeps
compatible transcripts for both providers.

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
format and metrics. For reproducible comparisons, record the model revision,
CPU, thread count, input duration and recognition window count.
Specify which stages you include in elapsed time and peak memory measurements.

See [Development](DEVELOPMENT.md) for checks and benchmark data handling, and
[Native alignment](tools/native_alignment.md) for provenance and rebuild steps.
