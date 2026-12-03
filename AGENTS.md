# Repository instructions

- Run commands from the repository root. Follow [Development](DEVELOPMENT.md) for checks and data handling.
- Keep the package independent of CUTTO, Resolve and GUI runtimes. Treat the [v1 CLI contract](docs/transcription/README.md) as the integration boundary.
- Keep code typed and simple. Prefer composition, named operational constants and `pathlib`. Let existing operations surface their own errors.
- Keep recorded media, benchmark transcripts and results from private runs, model files and credentials out of Git.
- Run `make score-speech` with the arguments in [Score a transcript](docs/transcription/scoring.md). Keep private inputs and scores under `.local/`.
