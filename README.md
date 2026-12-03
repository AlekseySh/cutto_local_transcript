# CUTTO Local Transcript

A standalone Python project for on-device word-timed transcription. It targets the
[CUTTO external transcription CLI v1](docs/transcription/README.md) and has no CUTTO
installation dependency.

This repository currently contains the package scaffold, compatibility reference and
validation tooling. The transcription CLI and local inference are planned.

The intended runtime uses Python 3.13, ONNX Runtime and FFmpeg (`ffmpeg` and
`ffprobe` on `PATH`). Use [uv](https://docs.astral.sh/uv/) and Make for development.

```sh
uv sync --locked
make check
```

See [Development](DEVELOPMENT.md) for focused checks and benchmark data handling.
