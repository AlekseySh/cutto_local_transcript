.PHONY: build check dead-code fix import-lint lint ruff-lint score-speech smoke test typecheck

CHECK_RUN := uv run --locked
PYTHON_PATHS := src tests tools
PYTEST_WORKERS ?= 8
PYTEST_DIST ?= worksteal

check: lint typecheck test

build:
	uv build --wheel

lint: ruff-lint import-lint dead-code

ruff-lint:
	$(CHECK_RUN) ruff format --check $(PYTHON_PATHS)
	$(CHECK_RUN) ruff check $(PYTHON_PATHS)

import-lint:
	$(CHECK_RUN) lint-imports

dead-code:
	$(CHECK_RUN) vulture

typecheck:
	$(CHECK_RUN) basedpyright

test:
	$(CHECK_RUN) pytest -n $(PYTEST_WORKERS) --dist $(PYTEST_DIST) $(PYTEST_ARGS)

smoke: export CUTTO_SMOKE_AUDIO := $(AUDIO)
smoke: export CUTTO_SMOKE_LANGUAGE := $(LANGUAGE)
smoke:
	$(CHECK_RUN) pytest tests/test_cli.py::test_installed_transcription_smoke

score-speech:
	@$(CHECK_RUN) python tools/score_speech.py $(SCORE_ARGS)

fix:
	$(CHECK_RUN) ruff check --fix $(PYTHON_PATHS)
	$(CHECK_RUN) ruff format $(PYTHON_PATHS)
