from __future__ import annotations

import platform
import sys
from functools import partial
from typing import TYPE_CHECKING

import numpy as np
import pytest

from cutto_local_transcript.native import AlignedWord, load_native_alignment
from cutto_local_transcript.timing_repair import repair_stretched_word_timings

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from cutto_local_transcript.native import AlignedCharacter


@pytest.mark.skipif(
    (sys.platform, platform.machine().lower()) not in {("darwin", "arm64"), ("win32", "amd64")},
    reason="native alignment ships for macOS ARM64 and Windows x64",
)
@pytest.mark.parametrize(
    ("text", "language", "supported_frames", "expected"),
    [
        ("Still.", "en", (63,), (1.26, 1.44)),
        ("Всем!", "ru", (384,), (7.68, 7.82)),
        ("Всем!", "ru", (63, 384), None),
        ("Still.", "en", (), None),
        ("Still.", "en", (53, 384), (7.68, 7.86)),
    ],
    ids=["left", "right", "both", "neither", "preceding-word-excludes-left"],
)
def test_repair_requires_one_acoustically_supported_placement(
    text: str,
    language: str,
    supported_frames: tuple[int, ...],
    expected: tuple[float, float] | None,
) -> None:
    lexical = text[:-1].lower()
    dictionary = {
        "[pad]": 0,
        "|": 1,
        **{character: index for index, character in enumerate(dict.fromkeys(lexical), start=2)},
    }
    raw = np.full((500, len(dictionary)), -8, dtype=np.float32)
    raw[:, 0] = 0
    for first in supported_frames:
        for index, character in enumerate(lexical):
            raw[first + index * 2, dictionary[character]] = 8

    before: AlignedWord = {"word": "prior", "start": 0.8, "end": 1.2}
    stretched: AlignedWord = {"word": text, "start": 1.1, "end": 8.0}
    after: AlignedWord = {"word": "following", "start": 8.05, "end": 8.2}
    native = load_native_alignment()
    actual = repair_stretched_word_timings(
        (before, stretched, after),
        raw,
        segment_bounds=(0.0, 10.0),
        dictionary=dictionary,
        align_word=partial(native.align_lexical_word, language=language, dictionary=dictionary),
    )

    assert actual[0] is before
    assert actual[2] is after
    assert actual[1]["word"] == text
    if expected is None:
        assert actual[1] == {**stretched, "end_doubtful": True}
    else:
        assert (actual[1].get("start"), actual[1].get("end")) == pytest.approx(expected)
        assert "end_doubtful" not in actual[1]


@pytest.mark.skipif(
    (sys.platform, platform.machine().lower()) not in {("darwin", "arm64"), ("win32", "amd64")},
    reason="native alignment ships for macOS ARM64 and Windows x64",
)
@pytest.mark.parametrize(
    ("origin", "first_frame", "expected"),
    [
        (0.8004, 0, (0.8004, 0.9)),
        (0.8006, 495, (10.701, 10.8006)),
    ],
    ids=["native-rounds-start-down", "native-rounds-end-up"],
)
def test_repair_keeps_boundary_audio_with_native_millisecond_rounding(
    origin: float, first_frame: int, expected: tuple[float, float]
) -> None:
    end = origin + 10.0
    dictionary = {"[pad]": 0, "|": 1, "a": 2, "b": 3, "c": 4}
    raw = np.full((500, len(dictionary)), -8, dtype=np.float32)
    raw[:, 0] = 0
    for index, character in enumerate("abc"):
        raw[first_frame + index * 2, dictionary[character]] = 8
    stretched: AlignedWord = {"word": "abc", "start": origin, "end": end}
    native = load_native_alignment()

    (actual,) = repair_stretched_word_timings(
        (stretched,),
        raw,
        segment_bounds=(origin, end),
        dictionary=dictionary,
        align_word=partial(native.align_lexical_word, language="en", dictionary=dictionary),
    )

    assert (actual.get("start"), actual.get("end")) == pytest.approx(expected)
    assert "end_doubtful" not in actual


def test_repair_rejects_a_boundary_beyond_native_rounding() -> None:
    raw = np.full((500, 2), -8, dtype=np.float32)
    raw[:, 0] = 8
    raw[0] = (-8, 8)
    stretched: AlignedWord = {"word": "a", "start": 0.8, "end": 10.8}

    def align_outside_window(
        text: str, _raw: NDArray[np.float32], start: float, end: float
    ) -> tuple[AlignedCharacter, ...]:
        if start > 1.0:
            return ()
        return ({"char": text, "start": start - 0.001, "end": end},)

    (actual,) = repair_stretched_word_timings(
        (stretched,),
        raw,
        segment_bounds=(0.8, 10.8),
        dictionary={"[pad]": 0, "a": 1},
        align_word=align_outside_window,
    )

    assert actual == {**stretched, "end_doubtful": True}
