import subprocess
from pathlib import Path

import pytest

from cutto_local_transcript.const import LocalSpeech
from cutto_local_transcript.identity import provider_info
from cutto_local_transcript.runtime import resolve_ffmpeg, resolve_ffprobe
from cutto_local_transcript.self_test import fixture_duration, fixture_failures
from cutto_local_transcript.transcript import Transcript


def _transcript() -> Transcript:
    return {
        "provider": provider_info(),
        "language": "ru",
        "transcription_issues": [],
        "words": [
            {"text": "Ежик,", "start_sec": 0.2, "end_sec": 0.4, "speaker_id": "speaker"},
            {"text": "вернись!", "start_sec": 0.5, "end_sec": 0.8},
        ],
    }


def test_self_test_accepts_text_with_punctuation_and_case_differences() -> None:
    assert not fixture_failures(_transcript(), language="ru", reference="ёжик вернись", duration=1)


def test_self_test_rejects_recognition_issues_when_text_matches() -> None:
    transcript = _transcript()
    transcript["transcription_issues"] = [
        {
            "start_sec": 0,
            "end_sec": 1,
            "type": "suspected_loop",
            "description": "10 consecutive copies.",
        }
    ]
    assert fixture_failures(transcript, language="ru", reference="ёжик вернись", duration=1) == [
        "transcript contains transcription issues"
    ]


def test_self_test_accepts_a_word_ending_at_the_last_sample(tmp_path: Path) -> None:
    try:
        ffmpeg = resolve_ffmpeg()
        _ = resolve_ffprobe()
    except FileNotFoundError as error:
        pytest.skip(str(error))

    samples = 12805
    rate = LocalSpeech.SAMPLE_RATE
    source = tmp_path / "fixture.flac"
    _ = subprocess.run(  # noqa: S603 - resolved FFmpeg, synthetic PCM and fixed options
        (
            ffmpeg,
            "-v",
            "error",
            "-f",
            "s16le",
            "-ac",
            "1",
            "-ar",
            str(rate),
            "-i",
            "pipe:0",
            source,
        ),
        input=bytes(2 * samples),
        check=True,
    )
    duration = fixture_duration(source)
    assert duration == samples / rate
    transcript = _transcript()
    transcript["words"][-1]["end_sec"] = samples / rate
    assert not fixture_failures(
        transcript, language="ru", reference="ёжик вернись", duration=duration
    )


@pytest.mark.parametrize(
    ("failure", "message"),
    [
        ("language", "expected language"),
        ("text", "text similarity"),
        ("out-of-clip", "word timestamps"),
        ("out-of-order", "word timestamps"),
        ("speakers", "no speaker labels"),
    ],
)
def test_self_test_identifies_unusable_inference(failure: str, message: str) -> None:
    transcript = _transcript()
    reference = "ёжик вернись"
    match failure:
        case "language":
            transcript["language"] = "en"
        case "text":
            reference = "сегодня солнечно"
        case "out-of-clip":
            transcript["words"][1]["end_sec"] = 1.1
        case "out-of-order":
            transcript["words"][0].update(start_sec=0.7, end_sec=0.9)
        case _:
            del transcript["words"][0]["speaker_id"]

    failures = fixture_failures(transcript, language="ru", reference=reference, duration=1)

    assert len(failures) == 1
    assert message in failures[0]
