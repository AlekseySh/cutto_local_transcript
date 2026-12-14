from __future__ import annotations

import json
import platform
import sys
from contextlib import nullcontext
from io import BytesIO
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast
from unittest.mock import Mock, call

import numpy as np
import pytest

from cutto_local_transcript import recognize as recognition
from cutto_local_transcript import transcriber as pipeline
from cutto_local_transcript.audio import AudioChunk, AudioSource
from cutto_local_transcript.const import LocalSpeech, LocalSpeechFiles, Whisper
from cutto_local_transcript.native import load_native_alignment
from cutto_local_transcript.recognize import (
    Segment,
    _decode,  # pyright: ignore[reportPrivateUsage]
    _language_samples,  # pyright: ignore[reportPrivateUsage]
    _select_language,  # pyright: ignore[reportPrivateUsage]
)
from cutto_local_transcript.transcriber import (
    _align,  # pyright: ignore[reportPrivateUsage]
    _segment_words,  # pyright: ignore[reportPrivateUsage]
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path

    from numpy.typing import NDArray

    from cutto_local_transcript.native import AlignedWord
    from cutto_local_transcript.transcriber import ProgressEvent
    from cutto_local_transcript.transcript import TranscriptionIssue, Word
    from cutto_local_transcript.whisper import WhisperTokenizer


@pytest.mark.parametrize(
    ("length", "eos"),
    [
        pytest.param(LocalSpeech.MAX_TOKENS, True, id="eos-padded"),
        pytest.param(5, False, id="short-without-eos"),
        pytest.param(LocalSpeech.MAX_TOKENS, False, id="limit-without-eos"),
    ],
)
@pytest.mark.parametrize("forced_language", [None, "fr"], ids=["detect", "force"])
def test_recognition_continues_after_adjacent_windows_without_eos(
    length: int,
    forced_language: str | None,
    *,
    eos: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = {
        "model": {"vocab": {"hello": 0}},
        "added_tokens": [
            {"content": content, "id": token, "special": True}
            for token, content in enumerate(
                (
                    Whisper.END_OF_TEXT,
                    "<|startoftranscript|>",
                    "<|fr|>",
                    "<|transcribe|>",
                    "<|notimestamps|>",
                ),
                start=1,
            )
        ],
    }
    _ = (tmp_path / LocalSpeechFiles.TOKENIZER).write_text(json.dumps(data), encoding="utf-8")
    _ = (tmp_path / LocalSpeechFiles.SUPPRESSION).write_text(
        '{"suppress_tokens": [], "suppress_blank": []}', encoding="utf-8"
    )

    prompt = [2, 3, 4, 5]
    generated = [0] * (length - len(prompt))
    if eos:
        generated[1:] = [1] * (len(generated) - 1)
    detection = [2, 3, *([0] * (LocalSpeech.LANGUAGE_TOKENS - 2))]
    votes = (np.array([[detection]], dtype=np.int32),) * 2 if forced_language is None else ()
    # Digital silence is skipped for language detection and decoding.
    sequences = iter(
        (
            *votes,
            np.array([[prompt + generated]], dtype=np.int32),
            np.zeros((1, 1, LocalSpeech.MAX_TOKENS), dtype=np.int32),
            np.array([[[*prompt, 0, 1]]], dtype=np.int32),
        )
    )

    def run(*_: object) -> list[NDArray[np.int32]]:
        return [next(sequences)]

    model = SimpleNamespace(run=run)
    monkeypatch.setattr(recognition, "load_session", Mock(return_value=model))

    rate = LocalSpeech.SAMPLE_RATE
    pcm = np.ones(4 * rate, dtype="<f4")
    pcm[2 * rate : 3 * rate] = 0
    audio = AudioSource(BytesIO(pcm.tobytes()))
    chunks = tuple(AudioChunk(i * rate, (i + 1) * rate) for i in range(4))
    report_position = Mock()
    segments, language, issues = recognition.recognize(
        audio,
        chunks,
        tmp_path,
        1,
        report_position=report_position,
        supported_languages=("fr",),
        forced_language=forced_language,
    )

    first_failed = length == LocalSpeech.MAX_TOKENS and not eos
    expected_segments = (Segment(chunks[3], "hello"),)
    expected_bounds = [(1.0, 2.0)]
    if first_failed:
        expected_bounds.insert(0, (0.0, 1.0))
    else:
        expected_segments = Segment(chunks[0], "hello"), *expected_segments
    assert segments == expected_segments
    assert language == "fr"
    assert [(issue["start_sec"], issue["end_sec"]) for issue in issues] == expected_bounds
    assert all(issue["type"] == "decoder_limit" and issue["description"] for issue in issues)
    assert next(sequences, None) is None
    assert report_position.call_args_list == [call(i * rate) for i in range(5)]


@pytest.mark.parametrize(
    ("answer", "eos", "copies"),
    [
        pytest.param("GO, go! " * 5, True, 10, id="word"),
        pytest.param(" ".join(["go"] * 9 + ["home", "go"]), True, 0, id="threshold"),
        pytest.param("wait " * 10, False, 0, id="short-without-eos"),
        pytest.param(
            "prefix " + "Ёж_2 в ДОМ не шёл! еж 2 в дом не шел… " * 5 + "suffix",
            True,
            10,
            id="long-unicode-phrase",
        ),
        pytest.param("İx i x " * 5, True, 0, id="casefold-keeps-word-boundaries"),
        pytest.param("ёж \u0435\u0308ж " * 5, True, 10, id="canonical-equivalence"),
        pytest.param("yes " * 11 + "well " * 12, True, 12, id="largest-count"),
    ],
)
def test_decoder_warns_about_completed_repetition_and_keeps_text(
    answer: str, copies: int, *, eos: bool
) -> None:
    tokenizer = cast("WhisperTokenizer", Mock(decode=Mock(return_value=answer)))
    sequence = [0, 1, 2, 3, 4, 5] if eos else [0, 1, 2, 3, 4]
    rate = LocalSpeech.SAMPLE_RATE
    text, issue = _decode(tokenizer, sequence, 4, 5, AudioChunk(3 * rate, 5 * rate + rate // 2))

    assert text == answer.strip()
    if copies:
        assert issue is not None
        assert issue["type"] == "suspected_loop"
        assert (issue["start_sec"], issue["end_sec"]) == (3.0, 5.5)
        assert str(copies) in issue["description"]
    else:
        assert issue is None


@pytest.mark.parametrize(
    ("seconds", "positions"),
    [
        pytest.param(35, (0, 24.05, 35), id="two-windows"),
        pytest.param(5, (0, 5), id="one-window"),
        pytest.param(0, (), id="empty"),
    ],
)
def test_progress_covers_supplied_file_before_alignment(
    seconds: int,
    positions: tuple[float, ...],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rate = LocalSpeech.SAMPLE_RATE
    audio = AudioSource(BytesIO(np.ones(seconds * rate, dtype=np.float32).tobytes()))
    monkeypatch.setattr(pipeline, "decoded_audio", Mock(return_value=nullcontext(audio)))
    monkeypatch.setattr(pipeline, "model_root", Mock(return_value=tmp_path))
    monkeypatch.setattr(pipeline, "verify_model_bundle", Mock())

    events: list[ProgressEvent] = []
    expected: list[ProgressEvent] = [
        {"phase": "transcribing", "processed_seconds": position, "total_seconds": seconds}
        for position in positions
    ]
    expected.append({"phase": "finalizing"})

    def recognize(
        _audio: AudioSource,
        chunks: tuple[AudioChunk, ...],
        _directory: Path,
        _threads: int,
        *,
        report_position: Callable[[int], None],
        supported_languages: list[str],
        forced_language: str | None,
    ) -> tuple[tuple[Segment, ...], str, list[TranscriptionIssue]]:
        assert supported_languages == ["en", "ru"]
        assert forced_language == "ru"
        assert not events
        report_position(0)
        for chunk in chunks:
            report_position(chunk.end)
        return tuple(Segment(chunk, "speech") for chunk in chunks), forced_language, []

    def align_after_finalizing(*_args: object) -> list[Word]:
        assert events == expected
        return []

    align = Mock(side_effect=align_after_finalizing)
    monkeypatch.setattr(pipeline, "recognize", recognize)
    monkeypatch.setattr(pipeline, "_align", align)

    transcript = pipeline.transcribe(
        tmp_path / "input.flac", threads=1, forced_language="ru", progress=events.append
    )

    assert events == expected
    if seconds:
        align.assert_called_once_with(
            audio,
            tuple(Segment(chunk, "speech") for chunk in audio.chunks()),
            "ru",
            tmp_path / LocalSpeechFiles.ALIGNMENT_DIRECTORY / "ru",
            1,
        )
    else:
        align.assert_not_called()
    assert transcript["words"] == []
    assert transcript["transcription_issues"] == []


@pytest.mark.parametrize("outcome", ["all-failed", "unaligned", "partial"])
def test_transcript_preserves_issues_regardless_of_alignment(
    outcome: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rate = LocalSpeech.SAMPLE_RATE
    audio = AudioSource(BytesIO(np.ones(2 * rate, dtype=np.float32).tobytes()))
    monkeypatch.setattr(pipeline, "decoded_audio", Mock(return_value=nullcontext(audio)))
    monkeypatch.setattr(pipeline, "model_root", Mock(return_value=tmp_path))
    monkeypatch.setattr(pipeline, "verify_model_bundle", Mock())

    issues: list[TranscriptionIssue] = [
        {
            "start_sec": 0,
            "end_sec": 2 if outcome == "all-failed" else 1,
            "type": "decoder_limit",
            "description": "Decoder limit.",
        }
    ]
    segments: tuple[Segment, ...] = ()
    if outcome != "all-failed":
        segments = (Segment(AudioChunk(rate, 2 * rate), "hello " * 10),)
        issues.append(
            {
                "start_sec": 1,
                "end_sec": 2,
                "type": "suspected_loop",
                "description": "10 consecutive copies.",
            }
        )
    words: list[Word] = []
    if outcome == "partial":
        words.append({"text": "hello", "start_sec": 1.1, "end_sec": 1.2})
    monkeypatch.setattr(pipeline, "recognize", Mock(return_value=(segments, "en", issues)))
    align = Mock(return_value=words)
    diarize = Mock(return_value=[])
    monkeypatch.setattr(pipeline, "_align", align)
    monkeypatch.setattr(pipeline, "diarize", diarize)

    transcript = pipeline.transcribe(tmp_path / "source.flac", threads=1)

    assert transcript["transcription_issues"] == issues
    assert transcript["words"] == words
    assert transcript["language"] == ("en" if words else "und")
    if segments:
        align.assert_called_once_with(
            audio, segments, "en", tmp_path / LocalSpeechFiles.ALIGNMENT_DIRECTORY / "en", 1
        )
    else:
        align.assert_not_called()
    assert diarize.call_count == bool(words)


@pytest.mark.parametrize("forced_language", [None, "ru"])
def test_zero_pcm_has_no_language_and_reports_complete_coverage(
    forced_language: str | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    audio = AudioSource(BytesIO(np.zeros(60 * LocalSpeech.SAMPLE_RATE, dtype="<f4").tobytes()))
    monkeypatch.setattr(pipeline, "decoded_audio", Mock(return_value=nullcontext(audio)))
    monkeypatch.setattr(pipeline, "model_root", Mock(return_value=tmp_path))
    monkeypatch.setattr(pipeline, "verify_model_bundle", Mock())
    events: list[ProgressEvent] = []
    transcript = pipeline.transcribe(
        tmp_path / "input.flac", threads=1, forced_language=forced_language, progress=events.append
    )
    assert transcript["language"] == "und"
    assert transcript["words"] == []
    assert transcript["transcription_issues"] == []
    assert events == [
        {"phase": "transcribing", "processed_seconds": 0, "total_seconds": 60},
        {"phase": "transcribing", "processed_seconds": 60, "total_seconds": 60},
        {"phase": "finalizing"},
    ]


def test_language_samples_are_spread_across_candidate_windows() -> None:
    chunks = tuple(AudioChunk(i, i + 1) for i in range(4))
    assert _language_samples(chunks) == (chunks[2], chunks[3], chunks[0])


@pytest.mark.parametrize(
    ("samples", "expected"),
    [(("fr", "en", "en"), "en"), (("en", "ru", "ru"), "ru"), (("ru",), "ru")],
)
def test_language_selection_uses_supported_majority(
    samples: tuple[str, ...], expected: str
) -> None:
    assert _select_language(samples, ("en", "ru")) == expected


def test_language_selection_stops_after_a_majority() -> None:
    def samples() -> Iterator[str]:
        yield "en"
        yield "en"
        pytest.fail("a third sample was requested after finding a majority")

    assert _select_language(samples(), ("en", "ru")) == "en"


@pytest.mark.parametrize(
    ("samples", "message"),
    [(("ru", "fr", "fr"), "unsupported language 'fr'"), (("ru", "en", "fr"), "dominant language")],
)
def test_language_selection_fails_for_unsupported_or_split_vote(
    samples: tuple[str, ...], message: str
) -> None:
    with pytest.raises(ValueError, match=rf"{message}.*Supported languages: de, it\."):
        _ = _select_language(samples, ("de", "it"))


@pytest.mark.parametrize("doubtful", [False, True])
def test_alignment_preserves_native_word_end(*, doubtful: bool) -> None:
    segment = Segment(AudioChunk(0, 5 * LocalSpeech.SAMPLE_RATE), "word")
    candidate: AlignedWord = {"word": "word", "start": 0.75, "end": 2.25, "end_doubtful": doubtful}
    expected: Word = {"text": "word", "start_sec": 0.75, "end_sec": 2.25}
    if doubtful:
        expected["end_doubtful"] = True
    assert _segment_words(segment, (candidate,)) == [expected]


@pytest.mark.skipif(
    (sys.platform, platform.machine().lower()) not in {("darwin", "arm64"), ("win32", "amd64")},
    reason="native alignment ships for macOS ARM64 and Windows x64",
)
@pytest.mark.parametrize(
    ("quiet_letter_score", "expected"),
    [
        pytest.param(
            7, {"text": "home.", "start_sec": 0.54, "end_sec": 0.68}, id="unique-placement"
        ),
        pytest.param(
            6,
            {"text": "home.", "start_sec": 0.54, "end_sec": 6.62, "end_doubtful": True},
            id="unconfirmed-placement",
        ),
    ],
)
def test_alignment_repairs_or_flags_a_word_stretched_across_a_pause(
    quiet_letter_score: int, expected: Word, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rate = LocalSpeech.SAMPLE_RATE
    audio = AudioSource(BytesIO(bytes(8 * rate * LocalSpeech.PCM_BYTES)))
    segment = Segment(AudioChunk(0, audio.samples), "go home.")
    dictionary = {
        symbol: index for index, symbol in enumerate(("[pad]", "|", "g", "o", "h", "m", "e"))
    }
    _ = (tmp_path / LocalSpeechFiles.ALIGNMENT_METADATA).write_text(
        json.dumps({"dictionary": dictionary}), encoding="utf-8"
    )
    logits = np.full((400, len(dictionary)), -8, dtype=np.float32)
    logits[:, dictionary["[pad]"]] = 8
    for frame, character in ((20, "g"), (22, "o"), (24, "|"), (27, "h"), (29, "o"), (31, "m")):
        logits[frame, dictionary[character]] = 12
    # A louder stray frame after the pause makes the initial alignment extend the word.
    logits[33, dictionary["e"]] = quiet_letter_score
    logits[330, dictionary["e"]] = 12
    run = Mock(return_value=[logits[None]])
    monkeypatch.setattr(pipeline, "load_session", Mock(return_value=SimpleNamespace(run=run)))

    assert _align(audio, (segment,), "en", tmp_path, 1) == [
        {"text": "go", "start_sec": 0.4, "end_sec": 0.48},
        expected,
    ]
    run.assert_called_once()


@pytest.mark.skipif(
    (sys.platform, platform.machine().lower()) not in {("darwin", "arm64"), ("win32", "amd64")},
    reason="native alignment ships for macOS ARM64 and Windows x64",
)
@pytest.mark.parametrize("recover", [True, False], ids=["quiet-word", "unsupported-word"])
def test_alignment_retries_compact_singleton_without_affecting_other_words(
    *, recover: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rate = LocalSpeech.SAMPLE_RATE
    audio = AudioSource(BytesIO(np.linspace(-0.01, 0.01, 2 * rate, dtype="<f4").tobytes()))
    segments = (Segment(AudioChunk(0, rate), "a"), Segment(AudioChunk(rate, 2 * rate), "a b"))
    _ = (tmp_path / LocalSpeechFiles.ALIGNMENT_METADATA).write_text(
        json.dumps({"dictionary": {"[pad]": 0, "|": 1, "a": 2, "b": 3}}), encoding="utf-8"
    )
    unsupported = np.full((20, 4), -100, dtype=np.float32)
    unsupported[:, 0] = 50
    unsupported[13, 3] = 60
    supported = unsupported.copy()
    supported[4, 2] = 60
    run = Mock(
        side_effect=[
            [unsupported[None]],
            [(supported if recover else unsupported)[None]],
            [supported[None]],
        ]
    )
    acoustic = SimpleNamespace(run=run)
    monkeypatch.setattr(pipeline, "load_session", Mock(return_value=acoustic))

    result = _align(audio, segments, "en", tmp_path, 1)

    assert run.call_count == len(segments) + 1
    assert result[-2:] == [
        {"text": "a", "start_sec": 1.2, "end_sec": 1.25},
        {"text": "b", "start_sec": 1.65, "end_sec": 1.7},
    ]
    assert result[:-2] == ([{"text": "a", "start_sec": 0.2, "end_sec": 0.25}] if recover else [])


@pytest.mark.skipif(
    (sys.platform, platform.machine().lower()) not in {("darwin", "arm64"), ("win32", "amd64")},
    reason="native alignment ships for macOS ARM64 and Windows x64",
)
@pytest.mark.parametrize(
    ("separator_frame", "evidence", "expected"),
    [
        pytest.param(89, ("c", "unrelated"), ((), 2), id="stretched-with-unrelated-winner"),
        pytest.param(89, ("a", "blank"), (("a", "b"), 2), id="stretched-corroborated"),
        pytest.param(89, ("ac", "constant"), ((), 2), id="retry-produces-unsupported-stretch"),
        pytest.param(9, ("ac", "unrelated"), (("a", "b"), 2), id="ordinary-uses-normalized-timing"),
        pytest.param(9, ("c", "unrelated"), ((), 2), id="ordinary-with-only-unrelated-winners"),
        pytest.param(9, ("", "blank"), ((), 2), id="ordinary-without-lexical-evidence"),
    ],
)
def test_alignment_confirms_stretched_hypothesis_when_raw_ctc_has_no_lexical_frames(
    separator_frame: int,
    evidence: tuple[str, str],
    expected: tuple[tuple[str, ...], int],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    supported_label, original_state = evidence
    rate = LocalSpeech.SAMPLE_RATE
    audio = AudioSource(BytesIO(np.linspace(-0.01, 0.01, 10 * rate, dtype="<f4").tobytes()))
    segments = (Segment(AudioChunk(0, audio.samples), "a b"),)
    dictionary = {"[pad]": 0, "|": 1, "a": 2, "b": 3, "c": 4}
    _ = (tmp_path / LocalSpeechFiles.ALIGNMENT_METADATA).write_text(
        json.dumps({"dictionary": dictionary}), encoding="utf-8"
    )
    original = np.full((100, len(dictionary)), -100, dtype=np.float32)
    original[:, 0] = 50
    original[1, 2] = original[separator_frame, 1] = original[separator_frame + 1, 3] = 45
    normalized = original.copy()
    if supported_label == "a":
        normalized[1, 2] = normalized[separator_frame, 1] = normalized[separator_frame + 1, 3] = 60
    elif supported_label == "ac":
        normalized[4, 2] = normalized[5, 4] = 60
    elif supported_label:
        normalized[4, 4] = 60
    if original_state == "constant":
        original[:, 1:] = -100
    elif original_state == "unrelated":
        original[5, 4] = 60
    run = Mock(side_effect=[[original[None]], [normalized[None]]])
    monkeypatch.setattr(pipeline, "load_session", Mock(return_value=SimpleNamespace(run=run)))

    words = _align(audio, segments, "en", tmp_path, 1)

    assert (tuple(word["text"] for word in words), run.call_count) == expected
    if supported_label == "a":
        assert words[0] == {"text": "a", "start_sec": 0.1, "end_sec": 0.2}
        assert words[1] == {"text": "b", "start_sec": 9.0, "end_sec": 9.1}
    if supported_label == "ac" and original_state == "unrelated":
        normalized_start = 0.4
        assert words[0]["start_sec"] == normalized_start


@pytest.mark.skipif(
    (sys.platform, platform.machine().lower()) not in {("darwin", "arm64"), ("win32", "amd64")},
    reason="native alignment ships for macOS ARM64 and Windows x64",
)
@pytest.mark.parametrize(
    "empty_frames",
    [1, 2, 20, None],
    ids=["single-frame", "two-blank-frames", "blank", "zero-scores"],
)
def test_alignment_skips_unconfirmed_fragment_and_preserves_neighbors(
    empty_frames: int | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rate = LocalSpeech.SAMPLE_RATE
    two_frames = 2
    gap_samples = {1: 512, two_frames: 800}.get(empty_frames or 20, rate)
    audio = AudioSource(
        BytesIO(np.linspace(-0.01, 0.01, 2 * rate + gap_samples, dtype="<f4").tobytes())
    )
    segments = (
        Segment(AudioChunk(0, rate), "ab"),
        Segment(
            AudioChunk(rate, rate + gap_samples), "hello" if empty_frames == two_frames else "a b"
        ),
        Segment(AudioChunk(rate + gap_samples, audio.samples), "ab"),
    )
    dictionary = {"[pad]": 0, "|": 1, "a": 2, "b": 3, "c": 4, "h": 5, "e": 6, "l": 7, "o": 8}
    _ = (tmp_path / LocalSpeechFiles.ALIGNMENT_METADATA).write_text(
        json.dumps({"dictionary": dictionary}), encoding="utf-8"
    )
    empty = np.full((empty_frames or 20, len(dictionary)), -100, dtype=np.float32)
    empty[:, 0] = 50
    if empty_frames is None:
        empty[4, 4] = 60
    elif empty_frames == two_frames:
        empty[1, 4] = -90
    near_blank = np.full((20, len(dictionary)), -100, dtype=np.float32)
    near_blank[:, 0] = 50
    near_blank[1, 2] = near_blank[2, 3] = 49.999
    run = Mock(side_effect=[[near_blank[None]], [empty[None]], [empty[None]], [near_blank[None]]])
    monkeypatch.setattr(pipeline, "load_session", Mock(return_value=SimpleNamespace(run=run)))

    assert _align(audio, segments, "en", tmp_path, 1) == [
        {"text": "ab", "start_sec": 0.05, "end_sec": 0.15},
        {
            "text": "ab",
            "start_sec": round(1.05 + gap_samples / rate, 3),
            "end_sec": round(1.15 + gap_samples / rate, 3),
        },
    ]
    assert run.call_count == len(segments) + 1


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
    assert aligned is not None
    rate = LocalSpeech.SAMPLE_RATE
    segment = Segment(AudioChunk(0, rate), "ab")

    assert _segment_words(segment, aligned) == [{"text": "ab", "start_sec": 0.15, "end_sec": 0.7}]


@pytest.mark.parametrize(
    ("aligned", "message"),
    [((), "returned no words"), (({"word": "word", "start": 0.5},), "invalid interval")],
)
def test_alignment_reports_unaligned_speech(aligned: tuple[AlignedWord, ...], message: str) -> None:
    segment = Segment(AudioChunk(0, LocalSpeech.SAMPLE_RATE), "word")
    with pytest.raises(ValueError, match=message):
        _ = _segment_words(segment, aligned)
