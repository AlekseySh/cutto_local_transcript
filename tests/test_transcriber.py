from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from cutto_local_transcript.audio import SpeechChunk
from cutto_local_transcript.const import LocalSpeech
from cutto_local_transcript.recognize import (
    Segment,
    _language_samples,  # pyright: ignore[reportPrivateUsage]
    _select_language,  # pyright: ignore[reportPrivateUsage]
)
from cutto_local_transcript.transcriber import (
    _lexical_frame_times,  # pyright: ignore[reportPrivateUsage]
    _segment_words,  # pyright: ignore[reportPrivateUsage]
)

if TYPE_CHECKING:
    from collections.abc import Iterator

    from cutto_local_transcript.native import AlignedWord


def test_language_samples_favor_spread_out_chunks_with_speech() -> None:
    rate = LocalSpeech.SAMPLE_RATE
    intro = SpeechChunk(((0, rate), (10 * rate, 11 * rate)))
    first = SpeechChunk(((18 * rate, 28 * rate),))
    middle = SpeechChunk(((30 * rate, 40 * rate),))
    last = SpeechChunk(((45 * rate, 52 * rate),))
    tail = SpeechChunk(((65 * rate, 66 * rate),))

    assert _language_samples((intro, first, middle, last, tail)) == (middle, last, first)


@pytest.mark.parametrize(
    ("samples", "expected"),
    [(("fr", "en", "en"), "en"), (("en", "ru", "ru"), "ru"), (("ru",), "ru")],
)
def test_language_selection_uses_supported_majority(
    samples: tuple[str, ...], expected: str
) -> None:
    assert _select_language(samples) == expected


def test_language_selection_stops_after_a_majority() -> None:
    def samples() -> Iterator[str]:
        yield "en"
        yield "en"
        pytest.fail("a third sample was requested after finding a majority")

    assert _select_language(samples()) == "en"


@pytest.mark.parametrize(
    ("samples", "message"),
    [(("ru", "fr", "fr"), "unsupported language 'fr'"), (("ru", "en", "fr"), "dominant language")],
)
def test_language_selection_fails_for_unsupported_or_split_vote(
    samples: tuple[str, ...], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        _ = _select_language(samples)


def test_lexical_frames_skip_blank_and_word_separator_winners() -> None:
    logits = np.array([[3, 0, 0], [0, 3, 0], [0, 0, 3], [3, 0, 0]], dtype=np.float32)
    assert _lexical_frame_times(logits, (2,), 0, 2) == (1.25,)


@pytest.mark.parametrize(
    ("start", "end", "lexical_frames", "expected", "doubtful"),
    [
        (0.75, 2.25, (0.9,), 1.0, True),
        (0.75, 2.25, (), 2.25, True),
        (0.75, 2.25, (2.1,), 2.25, True),
        (0.75, 2.25, (0.9, 2.1), 2.25, True),
        (0.75, 2.25, (0.4, 2.5), 2.25, True),
        (0.75, 1.95, (0.9,), 1.95, None),
        (1.25, 2.25, (2.1,), 2.25, None),
        (2.75, 4.25, (2.9,), 3.0, True),
    ],
)
def test_alignment_requires_lexical_frames_on_one_side_to_shorten_a_word_over_a_gap(
    start: float,
    end: float,
    lexical_frames: tuple[float, ...],
    expected: float,
    *,
    doubtful: bool | None,
) -> None:
    rate = LocalSpeech.SAMPLE_RATE
    segment = Segment(SpeechChunk(((0, rate), (2 * rate, 3 * rate), (4 * rate, 5 * rate))), "word")

    (word,) = _segment_words(
        segment, ({"word": "word", "start": start, "end": end},), lexical_frames
    )

    assert (word["text"], word["start_sec"], word["end_sec"]) == ("word", start, expected)
    assert word.get("end_doubtful") is doubtful


@pytest.mark.parametrize(
    ("aligned", "message"),
    [((), "returned no words"), (({"word": "word", "start": 0.5},), "invalid interval")],
)
def test_alignment_reports_unaligned_speech(aligned: tuple[AlignedWord, ...], message: str) -> None:
    segment = Segment(SpeechChunk(((0, LocalSpeech.SAMPLE_RATE),)), "word")
    with pytest.raises(ValueError, match=message):
        _ = _segment_words(segment, aligned, ())
