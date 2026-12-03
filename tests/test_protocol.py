import json
from pathlib import Path
from typing import cast

import pytest
from jsonschema import validate
from referencing.jsonschema import DRAFT202012, EMPTY_REGISTRY

PROTOCOL = Path(__file__).resolve().parents[1] / "docs" / "transcription"


def _read_json(path: Path) -> dict[str, object]:
    return cast("dict[str, object]", json.loads(path.read_text(encoding="utf-8")))


def test_info_example_matches_v1_schema() -> None:
    schema = _read_json(PROTOCOL / "info.schema.json")
    validate(_read_json(PROTOCOL / "examples" / "info.json"), schema)


@pytest.mark.parametrize("example", ["transcript-minimal.json", "transcript-rich.json"])
def test_transcript_example_matches_v1_schema(example: str) -> None:
    schema = _read_json(PROTOCOL / "transcript.schema.json")
    info_schema = _read_json(PROTOCOL / "info.schema.json")
    registry = EMPTY_REGISTRY.with_resource(
        "info.schema.json", DRAFT202012.create_resource(info_schema)
    )
    validate(_read_json(PROTOCOL / "examples" / example), schema, registry=registry)
