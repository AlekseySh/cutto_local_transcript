# Repository instructions

- Run commands from the repository root. Follow [Development](DEVELOPMENT.md) for checks and data handling.
- Keep the module standalone. The [v1 CLI contract](docs/transcription/README.md) defines its public interface.
- Keep code typed and simple. Prefer composition, named operational constants and `pathlib`. Let existing operations surface their own errors.
- Keep working audio, transcripts, measurements, external model files and credentials out of Git.
- Use the [installation samples](INSTALL.md#4-run-both-installation-samples) for a real CPU check. Regular tests need no model bundle.
