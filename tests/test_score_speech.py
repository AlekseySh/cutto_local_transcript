import json
import subprocess
import sys
import unicodedata
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import cast

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _write(path: Path, data: object) -> Path:
    _ = path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _score(
    directory: Path,
    reference: Sequence[Mapping[str, object]],
    prediction: Sequence[Mapping[str, object]],
    *turn_arguments: str | Path,
) -> dict[str, object]:
    reference_path = _write(directory / "reference.json", {"duration": 5, "words": reference})
    provider_path = ROOT / "docs/transcription/examples/info.json"
    provider = cast("dict[str, object]", json.loads(provider_path.read_bytes()))
    prediction_path = _write(
        directory / "transcript.json",
        {"provider": provider, "language": "en", "words": prediction},
    )
    completed = subprocess.run(  # noqa: S603 - invoke the scorer from this checkout
        (
            sys.executable,
            ROOT / "tools/score_speech.py",
            "--reference",
            reference_path,
            "--prediction",
            prediction_path,
            *turn_arguments,
        ),
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    )
    return cast("dict[str, object]", json.loads(completed.stdout))


def test_cli_words_report_edits_timing_and_speaker_accuracy(tmp_path: Path) -> None:
    reference = [
        {"start": index, "end": index + 0.5, "text": text, "speaker": "a"}
        for index, text in enumerate(("one", "two", "three", "four"))
    ]
    prediction = [
        {"text": "ONE!", "start_sec": 0.1, "end_sec": 0.5, "speaker_id": "x"},
        {"text": "other", "start_sec": 1, "end_sec": 1.5, "speaker_id": "x"},
        {"text": "four", "start_sec": 3.2, "end_sec": 3.7},
        {"text": "extra", "start_sec": 4, "end_sec": 4.5, "speaker_id": "x"},
    ]
    score = _score(tmp_path, reference, prediction)
    assert score["wer"] == pytest.approx(0.75)
    assert (score["insertions"], score["deletions"], score["substitutions"]) == (1, 1, 1)
    timing = cast("dict[str, object]", score["word_timing"])
    assert timing["coverage"] == pytest.approx(0.5)
    assert timing["median_seconds"] == pytest.approx(0.15)
    assert timing["p90_seconds"] == pytest.approx(0.2)
    assert score["word_speakers"] == {
        "reference_labeled_exact_words": 2,
        "both_labeled_exact_words": 1,
        "accuracy": 0.5,
        "speaker_mapping": {"x": "a"},
    }
    assert "diarization" not in score


@pytest.mark.parametrize(
    ("reference_tokens", "prediction_tokens", "edits", "timing_error"),
    [
        pytest.param(("one", "two"), ("two", "one"), (1, 1, 0), 2, id="matches-then-deletion"),
        pytest.param(("one", "one"), ("one",), (0, 1, 0), 1, id="diagonal-over-deletion"),
        pytest.param(("one",), ("one", "one"), (1, 0, 0), 2, id="diagonal-over-insertion"),
        pytest.param((), ("one",), (1, 0, 0), None, id="empty-reference"),
        pytest.param(("one",), (), (0, 1, 0), None, id="empty-prediction"),
    ],
)
def test_alignment_preserves_matches_and_traceback_ties(
    tmp_path: Path,
    reference_tokens: tuple[str, ...],
    prediction_tokens: tuple[str, ...],
    edits: tuple[int, int, int],
    timing_error: int | None,
) -> None:
    reference = [
        {"text": token, "start": index, "end": index + 0.5, "speaker": None}
        for index, token in enumerate(reference_tokens)
    ]
    prediction = [
        {"text": token, "start_sec": 2 * index, "end_sec": 2 * index + 0.5}
        for index, token in enumerate(prediction_tokens)
    ]
    score = _score(tmp_path, reference, prediction)
    assert (score["insertions"], score["deletions"], score["substitutions"]) == edits
    assert score["exact_words"] == int(timing_error is not None)
    timing = cast("dict[str, object]", score["word_timing"])
    assert timing["mae_seconds"] == timing_error


def test_normalization_preserves_only_original_outer_boundaries(tmp_path: Path) -> None:
    reference = [
        {"text": "kind", "start": 0, "end": 0.4, "speaker": None},
        {"text": "of", "start": 0.4, "end": 0.6, "speaker": None},
        {"text": "Ёлка, uh-huh DON'T", "start": 1, "end": 2, "speaker": None},
    ]
    prediction = [
        {"text": "kind of", "start_sec": 0, "end_sec": 0.6},
        {"text": "елка", "start_sec": 1, "end_sec": 1.2},
        {"text": "uh", "start_sec": 1.2, "end_sec": 1.5},
        {"text": "huh", "start_sec": 1.5, "end_sec": 1.8},
        {"text": "don\u2019t", "start_sec": 1.8, "end_sec": 2},
    ]
    score = _score(tmp_path, reference, prediction)
    assert score["wer"] == 0
    assert score["exact_words"] == score["reference_words"] == score["hypothesis_words"]
    timing = cast("dict[str, object]", score["word_timing"])
    assert timing == {
        "reference_boundaries": 6,
        "exact_match_reference_boundaries": 6,
        "scored_boundaries": 4,
        "coverage": pytest.approx(2 / 3),
        "missing_hypothesis_boundaries": 2,
        "mae_seconds": 0,
        "median_seconds": 0,
        "p90_seconds": 0,
    }


def test_russian_yo_matches_decomposed_spelling(tmp_path: Path) -> None:
    decomposed = unicodedata.normalize("NFD", "Ёлка")
    reference = [{"text": decomposed, "start": 0, "end": 1, "speaker": None}]
    prediction = [{"text": "Ёлка", "start_sec": 0, "end_sec": 1}]

    score = _score(tmp_path, reference, prediction)

    assert score["wer"] == 0
    assert score["exact_words"] == 1


def test_separate_turns_score_overlap_misses_false_alarms_and_confusion(tmp_path: Path) -> None:
    reference = _write(
        tmp_path / "reference turns.json",
        [{"start": 0, "end": 2, "speaker": "a"}, {"start": 1, "end": 3, "speaker": "b"}],
    )
    prediction = _write(
        tmp_path / "predicted turns.json",
        [
            {"start": 0, "end": 1, "speaker": "x"},
            {"start": 1, "end": 2, "speaker": "y"},
            {"start": 2, "end": 4, "speaker": "x"},
        ],
    )
    score = _score(
        tmp_path, [], [], "--reference-turns", reference, "--prediction-turns", prediction
    )
    assert score["wer"] is None
    diarization = cast("dict[str, object]", score["diarization"])
    assert diarization["reference_speaker_seconds"] == pytest.approx(4)
    assert diarization["reference_overlap_seconds"] == 1
    assert diarization["missed_seconds"] == 1
    assert diarization["false_alarm_seconds"] == 1
    assert diarization["confusion_seconds"] == 1
    assert diarization["der"] == pytest.approx(0.75)
