# CUTTO Local Transcript

A standalone CPU transcriber for Russian and English audio. It runs offline
after setup and writes UTF-8 JSON with word timestamps and speaker labels.

This repository is a reference implementation of the
[CUTTO transcription CLI and JSON contract](docs/transcription/README.md).
Use it as a starting point for a local fork with GPU acceleration or a
separate adapter for another local model or cloud transcription service.
Match the protocol version, command behavior and output formats required by
your CUTTO version, including word timestamps on the input audio clock.
Give the fork or adapter its own `module_id` and a `cache_identity` that
reflects its model and settings affecting output compatibility.

## Install

The [installation guide](INSTALL.md) installs v0.4.0 with CLI v4 on macOS 14 or
later with Apple silicon or on Windows x64. Setup installs CPython 3.13 and
locked dependencies with uv and downloads the verified model bundle separately.
Use v0.4.0 with CUTTO 0.8.2 for macOS. For CLI v3 hosts, including CUTTO 0.8.1
for Windows, use the [v0.3.0 installation guide](https://github.com/AlekseySh/cutto_local_transcript/blob/v0.3.0/INSTALL.md).

## Transcribe

The input is mono 16 kHz FLAC. Convert another audio format with FFmpeg, then
run the CLI from the installed checkout.

```sh
ffmpeg -i recording.wav -map 0:a:0 -ac 1 -ar 16000 audio.flac
uv run --locked --no-dev cutto-transcribe transcribe --input audio.flac --output transcript.json --language en
```

Timestamps use the input file's clock. The transcriber covers the whole input in
contiguous windows. Every transcription requires `--language` with one of the
codes listed by `cutto-transcribe info`. Digital silence and results with no
recognized words produce an empty transcript with language `und`.
The result includes the time ranges of decoder limits and suspected text loops.
Processing continues after a decoder limit.

See the [v4 CLI and JSON reference](docs/transcription/README.md) for command,
output and progress details. See [Development](DEVELOPMENT.md) for contributor
checks and the [scorer](docs/transcription/scoring.md) for transcript comparison.

## License

The module's own code and documentation are under the [MIT License](LICENSE).
The bundled native alignment helper and its dependencies retain their
[third-party notices](src/cutto_local_transcript/data/native_alignment/notices)
and [corresponding source](tools/native_alignment.md#redistribution). Model
weights and release audio and annotations have their own terms. See the
[model notices](https://huggingface.co/Lexibender/cutto-local-speech/blob/28674f9c393a7655da3211494b40b89671654d23/licenses/NOTICE.md)
and the fixture archive's `README.txt`.
