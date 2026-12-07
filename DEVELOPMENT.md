# Development

Use the CPython version in `.python-version`, uv and Make. Run commands from the
repository root. See [Install](INSTALL.md) for runtime setup and verification.

| Command | Purpose |
| --- | --- |
| `uv sync --locked` | Install the locked environment including development dependencies. |
| `make check` | Run lint, type checking and tests. |
| `make lint` | Check formatting, Ruff rules, import cycles and dead code. |
| `make typecheck` | Run basedpyright with all diagnostics enabled. |
| `make test` | Run pytest with eight workers. |
| `make test PYTEST_ARGS=tests/test_protocol.py PYTEST_WORKERS=0` | Run the protocol tests sequentially. |
| `make fix` | Apply Ruff's safe fixes and formatting. |
| `make build` | Build a wheel in `dist/`. |

Test public behavior with pytest. Keep runtime dependencies limited to the local
transcription stack. Update the [CLI contract](docs/transcription/README.md),
examples and tests together when the command or JSON interface changes.

Run `cutto-transcribe self-test` with the released samples on each supported
platform when checking an installation. To test another audio file, use
`make smoke AUDIO=.local/clip.flac LANGUAGE=ru` with a language listed by `info`.

The default Whisper regression tests use synthetic inputs and frozen reference values.
To repeat the full comparison with the previous extractor and tokenizer, install the
reference dependencies in an isolated uv run. With `CUTTO_LOCAL_MODELS` pointing to the
pinned bundle, this also compares decoding with its installed vocabulary.

```sh
make test \
  CHECK_RUN="uv run --locked --with tokenizers==0.21.4 --with transformers==4.52.3" \
  PYTEST_ARGS=tests/test_whisper_parity.py PYTEST_WORKERS=0
```

Keep model files, credentials, working recordings, annotations, transcripts and
measurements out of Git. Use `.local/` for local working data and synthetic
examples for tracked tests.
