# CUTTO Local Transcript

A standalone command-line transcriber for Russian and English audio. It uses the
CPU, runs offline and produces word timestamps and speaker labels. Its JSON
follows the [CUTTO external transcription CLI v1](docs/transcription/README.md).

## Setup

Use CPython 3.13 on macOS 13 or newer with Apple silicon, or on Windows x64. Install
FFmpeg with both `ffmpeg` and `ffprobe` on `PATH`. The CLI also checks common
Homebrew locations on macOS and the per-user WinGet links directory on Windows.

Place the complete `whisper-turbo-fp32-beam5-nemotron-v1` bundle at
`~/.local/share/cutto-local-transcript/models/whisper-turbo-fp32-beam5-nemotron-v1`.
Set `CUTTO_LOCAL_MODELS` to the directory containing `whisper`, `alignment`
and `diarization` if the bundle lives elsewhere. The
[bundle manifest](src/cutto_local_transcript/data/local-speech-manifest.json)
lists the pinned revision and expected files. The CLI uses local files only.
The wheel includes the Silero VAD model and native alignment helper.

Install the CLI from this checkout using [uv](https://docs.astral.sh/uv/).

```sh
uv sync --locked
uv run cutto-transcribe info
uv run cutto-transcribe doctor
uv run cutto-transcribe transcribe --input audio.flac --output transcript.json
```

`info` writes one provider JSON object to stdout without opening model weights.
`doctor` verifies the installed runtime, FFmpeg tools, packaged VAD model and
alignment helper, and the model bundle's file sizes and SHA-256 hashes. It writes
diagnostics to stderr and exits nonzero on failure. Hashing the complete model
bundle can take several seconds.

`transcribe` takes mono 16 kHz FLAC. It verifies the local model bundle before
loading it, runs Silero voice activity detection, Whisper large-v3-turbo
recognition with beam size five, Wav2Vec2 word alignment and Nemotron speaker
diarization. Timestamps refer to the supplied file. The transcript is written as
UTF-8 JSON after successful processing. The engine allows up to 80% of the
logical CPUs available to each process, rounded down with a minimum of one.

Convert other audio formats to the required input with FFmpeg.

```sh
ffmpeg -i recording.wav -map 0:a:0 -ac 1 -ar 16000 audio.flac
```

Use [the speech scorer](docs/transcription/scoring.md) to measure word error
rate, exact-match timing and speaker labels against your own annotated audio.
See [transcription measurements](docs/research/transcription-benchmarks.md) for
accuracy and speed comparisons and the experiments behind the CPU pipeline.

See [Development](DEVELOPMENT.md) for checks and benchmark data handling, and
[Native alignment](tools/native_alignment.md) for provenance and rebuild steps.
