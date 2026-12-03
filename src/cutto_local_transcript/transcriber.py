from __future__ import annotations

import json
import math
import unicodedata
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

    from cutto_local_transcript.audio import AudioSource
    from cutto_local_transcript.diarization import SpeakerTurn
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
    acoustic = load_session(directory / LocalSpeechFiles.MODEL, threads=threads)
    native = load_native_alignment()
    words: list[Word] = []
    for segment in segments:
        if not segment.text:
            continue
        crop = audio.read(segment.start, segment.end)
        crop = np.pad(crop, (0, max(0, LocalSpeech.ALIGN_MIN_SAMPLES - crop.size))).reshape(1, -1)
        (logits,) = cast(
            "list[NDArray[np.float32]]", acoustic.run(["logits"], {"input_values": crop})
        )
        first = segment.start / LocalSpeech.SAMPLE_RATE
        last = segment.end / LocalSpeech.SAMPLE_RATE
        raw = cast("NDArray[np.float32]", logits[0])
        for word in native.align(segment.text, raw, language, metadata["dictionary"], first, last):
            start, end = word.get("start"), word.get("end")
            if start is None or end is None or not (math.isfinite(start) and math.isfinite(end)):
                continue
            start, end = max(first, start), min(last, end)
            if word["word"].strip() and start < end:
                words.append({"text": word["word"], "start_sec": start, "end_sec": end})
    words.sort(key=lambda word: word["start_sec"])
    return _attach_punctuation(words)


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
