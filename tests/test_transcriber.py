from __future__ import annotations

import platform
import sys
from io import BytesIO
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import Mock

import numpy as np
import pytest

from cutto_local_transcript import recognize as recognition
from cutto_local_transcript.audio import AudioSource, SpeechChunk
from cutto_local_transcript.const import LocalSpeech, LocalSpeechFiles
from cutto_local_transcript.native import load_native_alignment
from cutto_local_transcript.recognize import (
    Segment,
    _language_samples,  # pyright: ignore[reportPrivateUsage]
    _select_language,  # pyright: ignore[reportPrivateUsage]
)
from cutto_local_transcript.transcriber import (
    _segment_words,  # pyright: ignore[reportPrivateUsage]
)

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from numpy.typing import NDArray

    from cutto_local_transcript.native import AlignedWord


@pytest.mark.parametrize(
    ("length", "eos"),
    [
        pytest.param(LocalSpeech.MAX_TOKENS, True, id="eos-padded"),
        pytest.param(5, False, id="short-without-eos"),
        pytest.param(LocalSpeech.MAX_TOKENS, False, id="limit-without-eos"),
    ],
)
def test_recognition_rejects_only_saturated_segments_without_eos(
    length: int, *, eos: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    vocabulary = {
        "hello": 0,
        "<|endoftext|>": 1,
        "<|startoftranscript|>": 2,
        "<|en|>": 3,
        "<|transcribe|>": 4,
        "<|notimestamps|>": 5,
    }
    decode = Mock(return_value="hello")
    tokenizer = SimpleNamespace(
        get_vocab=lambda: vocabulary,
        get_vocab_size=lambda: len(vocabulary),
        decode=decode,
    )
    features = SimpleNamespace(input_features=np.zeros((1, 1, 1), dtype=np.float32))
    monkeypatch.setattr(
        recognition, "Tokenizer", SimpleNamespace(from_file=Mock(return_value=tokenizer))
    )
    monkeypatch.setattr(
        recognition,
        "WhisperFeatureExtractor",
        SimpleNamespace(from_pretrained=Mock(return_value=Mock(return_value=features))),
    )
    _ = (tmp_path / LocalSpeechFiles.SUPPRESSION).write_text(
        '{"suppress_tokens": [], "suppress_blank": []}', encoding="utf-8"
    )

    prompt = [2, 3, 4, 5]
    generated = [0] * (length - len(prompt))
    if eos:
        generated[1:] = [1] * (len(generated) - 1)
    language = [2, 3, *([0] * (LocalSpeech.LANGUAGE_TOKENS - 2))]
    sequences = iter(
        (
            np.array([[language]], dtype=np.int32),
            np.array([[prompt + generated]], dtype=np.int32),
        )
    )

    def run(*_: object) -> list[NDArray[np.int32]]:
        return [next(sequences)]

    model = SimpleNamespace(run=run)
    monkeypatch.setattr(recognition, "load_session", Mock(return_value=model))

    rate = LocalSpeech.SAMPLE_RATE
    audio = AudioSource(BytesIO(np.zeros(rate, dtype=np.float32).tobytes()))
    chunks = (SpeechChunk(((0, rate),)),)
    if length == LocalSpeech.MAX_TOKENS and not eos:
        with pytest.raises(ValueError, match="token limit without an end token"):
            _ = recognition.recognize(audio, chunks, tmp_path, 1)
        decode.assert_not_called()
    else:
        assert recognition.recognize(audio, chunks, tmp_path, 1) == (
            (Segment(chunks[0], "hello"),),
            "en",
        )
        decode.assert_called_once_with([0], skip_special_tokens=True)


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


@pytest.mark.parametrize(
    ("start", "end", "doubtful"),
    [
        (0.75, 2.25, True),
        (0.75, 2.0, True),
        (0.75, 1.95, None),
        (1.25, 2.25, None),
        (2.75, 4.25, True),
    ],
)
def test_alignment_preserves_native_word_end_and_flags_full_speech_gap(
    start: float, end: float, *, doubtful: bool | None
) -> None:
    rate = LocalSpeech.SAMPLE_RATE
    segment = Segment(SpeechChunk(((0, rate), (2 * rate, 3 * rate), (4 * rate, 5 * rate))), "word")

    (word,) = _segment_words(segment, ({"word": "word", "start": start, "end": end},))

    assert (word["text"], word["start_sec"], word["end_sec"]) == ("word", start, end)
    assert word.get("end_doubtful") is doubtful


@pytest.mark.skipif(
    (sys.platform, platform.machine().lower()) not in {("darwin", "arm64"), ("win32", "amd64")},
    reason="native alignment ships for macOS ARM64 and Windows x64",
)
def test_native_alignment_can_place_a_character_after_a_gap_despite_blank_frame_winners() -> None:
    dictionary = {"[pad]": 0, "|": 1, "a": 2, "b": 3}
    logits = np.full((20, 4), -100, dtype=np.float32)
    logits[:, 0] = 50
    logits[3, 2] = 60
    logits[13, 3] = 49

    native = load_native_alignment()
    aligned = native.align("ab", logits, "en", dictionary, 0.0, 1.0)
    rate = LocalSpeech.SAMPLE_RATE
    segment = Segment(SpeechChunk(((0, 3 * rate // 10), (6 * rate // 10, rate))), "ab")

    assert _segment_words(segment, aligned) == [
        {"text": "ab", "start_sec": 0.15, "end_sec": 0.7, "end_doubtful": True}
    ]


@pytest.mark.parametrize(
    ("aligned", "message"),
    [((), "returned no words"), (({"word": "word", "start": 0.5},), "invalid interval")],
)
def test_alignment_reports_unaligned_speech(aligned: tuple[AlignedWord, ...], message: str) -> None:
    segment = Segment(SpeechChunk(((0, LocalSpeech.SAMPLE_RATE),)), "word")
    with pytest.raises(ValueError, match=message):
        _ = _segment_words(segment, aligned)
