from __future__ import annotations

import json
import math
import unicodedata
from bisect import bisect_left
from itertools import pairwise
from typing import TYPE_CHECKING, TypedDict, cast

import numpy as np

from cutto_local_transcript.assets import model_root, verify_model_bundle, verify_silero
from cutto_local_transcript.audio import decoded_audio
from cutto_local_transcript.const import LocalSpeech, LocalSpeechFiles
from cutto_local_transcript.diarization import diarize
from cutto_local_transcript.identity import provider_info
from cutto_local_transcript.native import load_native_alignment
from cutto_local_transcript.onnx import load_session
from cutto_local_transcript.recognize import recognize
from cutto_local_transcript.vad import SileroVAD

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray

    from cutto_local_transcript.audio import AudioSource, SpeechChunk
    from cutto_local_transcript.diarization import SpeakerTurn
    from cutto_local_transcript.native import AlignedWord
    from cutto_local_transcript.recognize import Segment
    from cutto_local_transcript.transcript import Transcript, Word


class _AlignmentMetadata(TypedDict):
    dictionary: dict[str, int]


def transcribe(path: Path, *, threads: int) -> Transcript:
    models = model_root().resolve()
    verify_model_bundle(models)
    verify_silero()
    provider = provider_info()
    with decoded_audio(path) as audio:
        chunks = audio.speech_chunks(SileroVAD())
        if not chunks:
            return {"provider": provider, "language": "und", "words": []}
        segments, language = recognize(
            audio, chunks, models / LocalSpeechFiles.WHISPER_DIRECTORY, threads
        )
        words = _align(
            audio,
            segments,
            language,
            models / LocalSpeechFiles.ALIGNMENT_DIRECTORY / language,
            threads,
        )
        if not words:
            return {"provider": provider, "language": "und", "words": []}
        turns = diarize(audio, models / LocalSpeechFiles.DIARIZATION_DIRECTORY, threads)
        _assign_speakers(words, turns)
        return {"provider": provider, "language": language, "words": words}


def _align(
    audio: AudioSource, segments: tuple[Segment, ...], language: str, directory: Path, threads: int
) -> list[Word]:
    metadata = cast(
        "_AlignmentMetadata",
        json.loads((directory / LocalSpeechFiles.ALIGNMENT_METADATA).read_bytes()),
    )
    lexical_tokens = tuple(
        token
        for character, token in metadata["dictionary"].items()
        if len(character) == 1 and character.isalnum()
    )
    acoustic = load_session(directory / LocalSpeechFiles.MODEL, threads=threads)
    native = load_native_alignment()
    words: list[Word] = []
    for segment in segments:
        if not segment.text:
            continue
        crop = audio.read(segment.chunk.start, segment.chunk.end)
        crop = np.pad(crop, (0, max(0, LocalSpeech.ALIGN_MIN_SAMPLES - crop.size))).reshape(1, -1)
        (logits,) = cast(
            "list[NDArray[np.float32]]", acoustic.run(["logits"], {"input_values": crop})
        )
        first = segment.chunk.start / LocalSpeech.SAMPLE_RATE
        last = segment.chunk.end / LocalSpeech.SAMPLE_RATE
        raw = cast("NDArray[np.float32]", logits[0])
        aligned = native.align(segment.text, raw, language, metadata["dictionary"], first, last)
        lexical_frames = (
            _lexical_frame_times(raw, lexical_tokens, first, last)
            if len(segment.chunk.regions) > 1
            else ()
        )
        words.extend(_segment_words(segment, aligned, lexical_frames))
    words.sort(key=lambda word: word["start_sec"])
    return _attach_punctuation(words)


def _lexical_frame_times(
    logits: NDArray[np.float32], lexical_tokens: tuple[int, ...], first: float, last: float
) -> tuple[float, ...]:
    frames = np.flatnonzero(np.isin(logits.argmax(axis=1), lexical_tokens))
    frame_duration = (last - first) / len(logits)
    return tuple(first + (int(frame) + 0.5) * frame_duration for frame in frames)


def _segment_words(
    segment: Segment, aligned: tuple[AlignedWord, ...], lexical_frames: tuple[float, ...]
) -> list[Word]:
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
                end = min(last, end)
                end, doubtful = _bound_word_end(segment.chunk, start, end, lexical_frames)
                word: Word = {"text": text, "start_sec": max(first, start), "end_sec": end}
                if doubtful:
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


def _bound_word_end(
    chunk: SpeechChunk, start: float, end: float, lexical_frames: tuple[float, ...]
) -> tuple[float, bool]:
    rate = LocalSpeech.SAMPLE_RATE
    for (region_start, region_end), (next_start, _) in pairwise(chunk.regions):
        boundary = region_end / rate
        if region_start / rate <= start < boundary and next_start / rate <= end:
            # CTC can assign a blank run to either edge of a word. Shorten the end
            # only when the word's lexical frames all lie before the gap.
            first = bisect_left(lexical_frames, start)
            stop = bisect_left(lexical_frames, end, lo=first)
            if first < stop and lexical_frames[stop - 1] < boundary:
                return boundary, True
            return end, True
    return end, False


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
