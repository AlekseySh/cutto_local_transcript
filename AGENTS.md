# Repository instructions

- Run commands from the repository root. Follow [Development](DEVELOPMENT.md) for checks and data handling.
- Keep the package independent of CUTTO, Resolve and GUI runtimes. Treat the [v1 CLI contract](docs/transcription/README.md) as the integration boundary.
- Keep code typed and simple. Prefer composition, named operational constants and `pathlib`. Let existing operations surface their own errors.
- Keep recorded media, benchmark transcripts and results from private runs, external model files and credentials out of Git. The licensed Silero VAD model is bundled.
- Run `make smoke AUDIO=.local/your-clip.flac LANGUAGE=ru` for a real CPU check. Use `LANGUAGE=en` for English. Regular tests need no model bundle or private fixture.
- Follow the [private RU and EN benchmark instructions](README.md#smoke-test-and-private-benchmarks) and [scorer reference](docs/transcription/scoring.md). Store reports and measurements only in the main private CUTTO repository. Include the exact module version and tested commit in each report.
- Use `cutto-transcribe cutto-config` to print an external selection. To change providers, finish active CUTTO work, stop MCP, update `~/.cutto/transcription-provider.json` and restart MCP. Save `{"provider": "elevenlabs"}` to switch back. See [Use with CUTTO](README.md#use-with-cutto).
