# CUTTO Local Transcript

A standalone Python project for on-device word-timed transcription. It targets the
[CUTTO external transcription CLI v1](docs/transcription/README.md) and has no CUTTO
installation dependency.

The current package provides `info` and `doctor`. The `transcribe` command and
CUTTO release-pair verification are planned.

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

Use [uv](https://docs.astral.sh/uv/) and Make for development.

```sh
uv sync --locked
uv run cutto-transcribe info
uv run cutto-transcribe doctor
make check
```

`info` writes one provider JSON object to stdout without opening model weights.
`doctor` verifies the installed runtime, FFmpeg tools, packaged VAD model and
alignment helper, and the model bundle's file sizes and SHA-256 hashes. It writes
diagnostics to stderr and exits nonzero on failure. Hashing the complete model
bundle can take several seconds.

See [Development](DEVELOPMENT.md) for checks and benchmark data handling, and
[Native alignment](tools/native_alignment.md) for provenance and rebuild steps.
