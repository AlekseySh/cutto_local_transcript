# Development

Install Python 3.13, uv and Make. Run commands from the repository root.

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
transcription stack. The [v1 contract](docs/transcription/README.md) defines the JSON
and command boundary. Change the schema examples and their tests together when the
reference changes.

## Data handling

Keep model files and private benchmark inputs and outputs outside version control.
Use `.local/` for working data, including internal Russian-language benchmarks.
Keep media paths, raw transcripts and private run details out of public reports.
Use synthetic or explicitly shareable material for tracked fixtures and published
benchmarks. Describe the hardware, model revision, settings and measurement method
when reporting shareable results.
