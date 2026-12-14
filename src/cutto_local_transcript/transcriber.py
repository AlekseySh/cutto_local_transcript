from __future__ import annotations

import json
import math
import unicodedata
from functools import partial
from typing import TYPE_CHECKING, Literal, TypedDict, cast

import numpy as np

from cutto_local_transcript.assets import model_root, verify_model_bundle
from cutto_local_transcript.audio import decoded_audio
from cutto_local_transcript.const import LocalSpeech, LocalSpeechFiles
from cutto_local_transcript.diarization import diarize
from cutto_local_transcript.identity import provider_info
from cutto_local_transcript.native import (
    has_lexical_frames,
    has_matching_ctc_word,
    load_native_alignment,
)
from cutto_local_transcript.onnx import load_session
from cutto_local_transcript.recognize import recognize
from cutto_local_transcript.timing_repair import repair_stretched_word_timings

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from numpy.typing import NDArray
    from onnxruntime import InferenceSession

    from cutto_local_transcript.audio import AudioSource
    from cutto_local_transcript.diarization import SpeakerTurn
    from cutto_local_transcript.native import AlignedWord
    from cutto_local_transcript.recognize import Segment
    from cutto_local_transcript.transcript import Transcript, Word


class _AlignmentMetadata(TypedDict):
    dictionary: dict[str, int]


class _ProgressPhase(TypedDict):
    phase: Literal["preparing", "finalizing"]


class _RecognitionProgress(TypedDict):
    phase: Literal["transcribing"]
    processed_seconds: float
    total_seconds: float


type ProgressEvent = _ProgressPhase | _RecognitionProgress
type Progress = Callable[[ProgressEvent], None]


def transcribe(
    path: Path,
    *,
    threads: int,
    forced_language: str | None = None,
    progress: Progress | None = None,
) -> Transcript:
    models = model_root().resolve()
    verify_model_bundle(models)
    provider = provider_info()
    with decoded_audio(path) as audio:
        chunks = audio.chunks()
        if not chunks:
            if progress is not None:
                progress({"phase": "finalizing"})
            return {
                "provider": provider,
                "language": "und",
                "words": [],
                "transcription_issues": [],
            }

        total_seconds = audio.samples / LocalSpeech.SAMPLE_RATE

        def report_position(samples: int) -> None:
            if progress is not None:
                progress(
                    {
                        "phase": "transcribing",
                        "processed_seconds": samples / LocalSpeech.SAMPLE_RATE,
                        "total_seconds": total_seconds,
                    }
                )

        segments, language, issues = recognize(
            audio,
            chunks,
            models / LocalSpeechFiles.WHISPER_DIRECTORY,
            threads,
            report_position=report_position,
            supported_languages=provider["supported_languages"],
            forced_language=forced_language,
        )
        if progress is not None:
            progress({"phase": "finalizing"})

        words = (
            _align(
                audio,
                segments,
                language,
                models / LocalSpeechFiles.ALIGNMENT_DIRECTORY / language,
                threads,
            )
            if segments
            else []
        )
        if words:
            turns = diarize(audio, models / LocalSpeechFiles.DIARIZATION_DIRECTORY, threads)
            _assign_speakers(words, turns)
        return {
            "provider": provider,
            "language": language if words else "und",
            "words": words,
            "transcription_issues": issues,
        }


def _align(
    audio: AudioSource, segments: tuple[Segment, ...], language: str, directory: Path, threads: int
) -> list[Word]:
    metadata = cast(
        "_AlignmentMetadata",
        json.loads((directory / LocalSpeechFiles.ALIGNMENT_METADATA).read_bytes()),
    )
    acoustic = load_session(directory / LocalSpeechFiles.MODEL, threads=threads)
    native = load_native_alignment()
    dictionary = metadata["dictionary"]
    align_word = partial(native.align_lexical_word, language=language, dictionary=dictionary)
    words: list[Word] = []
    for segment in segments:
        if not segment.text:
            continue
        crop = audio.read(segment.chunk.start, segment.chunk.end)
        crop = np.pad(crop, (0, max(0, LocalSpeech.ALIGN_MIN_SAMPLES - crop.size))).reshape(1, -1)
        first = segment.chunk.start / LocalSpeech.SAMPLE_RATE
        last = segment.chunk.end / LocalSpeech.SAMPLE_RATE
        bounds = first, last
        raw = _acoustic_logits(acoustic, crop)
        aligned = native.align(segment.text, raw, language, dictionary, first, last)
        stretched = aligned is not None and _has_stretched_word(_segment_words(segment, aligned))
        if aligned is None or not has_lexical_frames(raw, dictionary, bounds, text=segment.text):
            normalized = _normalized_logits(acoustic, crop)
            if not has_lexical_frames(normalized, dictionary, bounds, text=segment.text):
                continue
            if stretched:
                if not has_matching_ctc_word(segment.text, normalized, dictionary):
                    continue
            else:
                retry = native.align(segment.text, normalized, language, dictionary, first, last)
                if retry is not None and (
                    not _has_stretched_word(_segment_words(segment, retry))
                    or has_matching_ctc_word(segment.text, normalized, dictionary)
                ):
                    aligned = retry
            raw = normalized
        if aligned is None:
            continue
        aligned = repair_stretched_word_timings(
            aligned, raw, segment_bounds=bounds, dictionary=dictionary, align_word=align_word
        )
        words.extend(_segment_words(segment, aligned))
    words.sort(key=lambda word: word["start_sec"])
    return _attach_punctuation(words)


def _has_stretched_word(words: list[Word]) -> bool:
    return any(
        word["end_sec"] - word["start_sec"] > LocalSpeech.ALIGN_MAX_NORMAL_WORD_SECONDS
        for word in words
    )


def _acoustic_logits(acoustic: InferenceSession, crop: NDArray[np.float32]) -> NDArray[np.float32]:
    (logits,) = cast("list[NDArray[np.float32]]", acoustic.run(["logits"], {"input_values": crop}))
    return np.squeeze(logits, axis=0)


def _normalized_logits(
    acoustic: InferenceSession, crop: NDArray[np.float32]
) -> NDArray[np.float32]:
    centered = crop - crop.mean()
    deviation = math.sqrt(float(crop.var()) + LocalSpeech.ALIGN_NORMALIZATION_EPSILON)
    return _acoustic_logits(acoustic, np.divide(centered, np.float32(deviation)))


def _segment_words(segment: Segment, aligned: tuple[AlignedWord, ...]) -> list[Word]:
    first = segment.chunk.start / LocalSpeech.SAMPLE_RATE
    last = segment.chunk.end / LocalSpeech.SAMPLE_RATE
    words: list[Word] = []
    for candidate in aligned:
        text = candidate["word"]
        match candidate.get("start"), candidate.get("end"):
            case (float(start), float(end)) if (
                text.strip()
                and math.isfinite(start)
                and math.isfinite(end)
                and max(first, start) < min(last, end)
            ):
                start = max(first, start)
                end = min(last, end)
                word: Word = {"text": text, "start_sec": start, "end_sec": end}
                if candidate.get("end_doubtful"):
                    word["end_doubtful"] = True
                words.append(word)
            case _ if not any(character.isalnum() for character in text):
                continue
            case _:
                message = f"Local word alignment returned an invalid interval in the segment from {first:.2f} to {last:.2f} s."
                raise ValueError(message)
    match (
        any(character.isalnum() for character in segment.text),
        any(character.isalnum() for word in words for character in word["text"]),
    ):
        case True, False:
            message = f"Local word alignment returned no words for the segment from {first:.2f} to {last:.2f} s."
            raise ValueError(message)
        case _:
            return words


def _attach_punctuation(words: list[Word]) -> list[Word]:
    result: list[Word] = []
    prefix: list[str] = []
    for word in words:
        text = word["text"]
        categories = {unicodedata.category(character) for character in text}
        if any(not category.startswith("P") for category in categories):
            word["text"] = "".join(prefix) + text
            prefix.clear()
            result.append(word)
        elif result and not categories <= {"Pi", "Ps"}:
            separator = " " if categories == {"Pd"} else ""
            result[-1]["text"] += separator + text
        else:
            prefix.append(text)
    if prefix and result:
        result[-1]["text"] += "".join(prefix)
    return result


def _assign_speakers(words: list[Word], turns: tuple[SpeakerTurn, ...]) -> None:
    remaining = iter(turns)
    upcoming = next(remaining, None)
    active: list[SpeakerTurn] = []
    for word in words:
        start, end = word["start_sec"], word["end_sec"]
        active = [turn for turn in active if turn.end > start]
        while upcoming is not None and upcoming.start < end:
            active.append(upcoming)
            upcoming = next(remaining, None)
        scores: dict[str, float] = {}
        for turn in active:
            overlap = min(end, turn.end) - max(start, turn.start)
            if overlap > 0:
                scores[turn.speaker] = scores.get(turn.speaker, 0.0) + overlap
        if scores:
            word["speaker_id"] = max(sorted(scores), key=scores.__getitem__)
