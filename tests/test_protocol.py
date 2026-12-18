import json
from pathlib import Path
from typing import cast

import pytest
from jsonschema import ValidationError, validate
from referencing.jsonschema import DRAFT202012, EMPTY_REGISTRY

PROTOCOL = Path(__file__).resolve().parents[1] / "docs" / "transcription"


def _read_json(path: Path) -> dict[str, object]:
    return cast("dict[str, object]", json.loads(path.read_text(encoding="utf-8")))


def test_info_example_matches_v4_schema() -> None:
    schema = _read_json(PROTOCOL / "info.schema.json")
    validate(_read_json(PROTOCOL / "examples" / "info.json"), schema)


@pytest.mark.parametrize(
    "languages", [[], ["en", "en"], ["en_US"], ["en\n"], ["und"], ["UND"], "en", None]
)
def test_info_schema_requires_valid_unique_supported_languages(languages: object) -> None:
    info = _read_json(PROTOCOL / "examples" / "info.json")
    if languages is None:
        del info["supported_languages"]
    else:
        info["supported_languages"] = languages

    with pytest.raises(ValidationError, match=r"supported_languages|language"):
        validate(info, _read_json(PROTOCOL / "info.schema.json"))


def _validate_transcript(transcript: dict[str, object]) -> None:
    schema = _read_json(PROTOCOL / "transcript.schema.json")
    info_schema = _read_json(PROTOCOL / "info.schema.json")
    registry = EMPTY_REGISTRY.with_resource(
        "info.schema.json", DRAFT202012.create_resource(info_schema)
    )
    validate(transcript, schema, registry=registry)


@pytest.mark.parametrize("example", ["transcript-minimal.json", "transcript-rich.json"])
def test_transcript_example_matches_v4_schema(example: str) -> None:
    _validate_transcript(_read_json(PROTOCOL / "examples" / example))


def test_transcript_reserves_und_for_no_words() -> None:
    transcript = _read_json(PROTOCOL / "examples" / "transcript-minimal.json")
    transcript["language"] = "und"
    with pytest.raises(ValidationError):
        _validate_transcript(transcript)
    transcript["words"] = []
    _validate_transcript(transcript)


@pytest.mark.parametrize(
    "issues",
    [
        pytest.param(None, id="missing-array"),
        pytest.param({}, id="not-an-array"),
        pytest.param([dict[str, object]()], id="missing-fields"),
        pytest.param(
            [{"start_sec": 0, "end_sec": 1, "type": "other", "description": "An issue."}],
            id="unknown-type",
        ),
        pytest.param(
            [{"start_sec": 0, "end_sec": 1, "type": "decoder_limit", "description": " "}],
            id="blank-description",
        ),
        pytest.param(
            [
                {
                    "start_sec": 0,
                    "end_sec": 1,
                    "type": "decoder_limit",
                    "description": "Decoder limit.",
                    "extra": "not part of the contract",
                }
            ],
            id="extra-field",
        ),
    ],
)
def test_transcript_requires_valid_transcription_issues(issues: object) -> None:
    transcript = _read_json(PROTOCOL / "examples" / "transcript-minimal.json")
    if issues is None:
        del transcript["transcription_issues"]
    else:
        transcript["transcription_issues"] = issues
    with pytest.raises(ValidationError):
        _validate_transcript(transcript)
