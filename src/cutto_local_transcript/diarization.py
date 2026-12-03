from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, TypedDict, cast

import numpy as np

from cutto_local_transcript.const import LocalSpeech, LocalSpeechFiles, Nemotron
from cutto_local_transcript.onnx import load_session

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray
    from onnxruntime import InferenceSession

    from cutto_local_transcript.audio import AudioSource


@dataclass(frozen=True)
class SpeakerTurn:
    start: float
    end: float
    speaker: str


class _DiarizationMetadata(TypedDict):
    silence_embed: list[float]


class _SpeakerCache:
    def __init__(self, silence: NDArray[np.float32]) -> None:
        self.__silence = silence
        self.__embeddings = np.zeros((0, Nemotron.HIDDEN), np.float32)
        self.__probabilities = np.zeros((0, Nemotron.SPEAKERS), np.float32)
        self.__fifo = np.zeros((0, Nemotron.HIDDEN), np.float32)
        self.__compressed = False

    @property
    def embeddings(self) -> NDArray[np.float32]:
        return np.concatenate([self.__embeddings, self.__fifo], axis=0)

    def update(self, embeddings: NDArray[np.float32], probabilities: NDArray[np.float32]) -> None:
        count = len(self.__embeddings)
        fifo = np.concatenate([self.__fifo, embeddings], axis=0)
        popped = (
            0
            if len(fifo) <= Nemotron.FIFO
            else min(max(Nemotron.UPDATE_PERIOD, len(fifo) - Nemotron.FIFO), len(fifo))
        )
        if popped:
            stored = self.__probabilities[:count] if self.__compressed else probabilities[:count]
            combined = np.concatenate([self.__embeddings, fifo[:popped]], axis=0)
            scores = np.concatenate([stored, probabilities[count : count + popped]], axis=0)
            fifo = fifo[popped:]
            if len(combined) > Nemotron.CACHE:
                combined, scores = self.__compress(combined, scores)
                self.__compressed = True
            self.__embeddings, self.__probabilities = combined, scores.astype(np.float32)
        self.__fifo = fifo

    def __compress(
        self, embeddings: NDArray[np.float32], probabilities: NDArray[np.float32]
    ) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        settings = Nemotron()
        budget = settings.CACHE // settings.SPEAKERS - settings.SILENCE_FRAMES
        positive = np.log(np.maximum(probabilities, settings.SCORE_THRESHOLD))
        negative = np.log(np.maximum(1.0 - probabilities, settings.SCORE_THRESHOLD))
        scores = positive - negative + negative.sum(-1, keepdims=True) - math.log(0.5)
        speech = probabilities > settings.ACTIVITY_THRESHOLD
        scores = np.where(speech, scores, -np.inf)
        positive_scores = scores > 0
        enough = positive_scores.sum(axis=0, keepdims=True) >= math.floor(
            budget * settings.MIN_POSITIVE_RATE
        )
        scores = np.where(~positive_scores & speech & enough, -np.inf, scores).astype(np.float32)
        scores[settings.CACHE :] += settings.LATEST_BOOST
        scores = _boost(scores, math.floor(budget * settings.STRONG_RATE), -2.0 * math.log(0.5))
        scores = _boost(scores, math.floor(budget * settings.WEAK_RATE), -math.log(0.5))
        count, speakers = len(probabilities), Nemotron.SPEAKERS
        scores = np.concatenate(
            [scores, np.full((settings.SILENCE_FRAMES, speakers), np.inf, np.float32)], axis=0
        )
        embeddings = np.concatenate([embeddings, self.__silence[None]], axis=0)
        probabilities = np.concatenate(
            [probabilities, np.zeros((1, speakers), probabilities.dtype)], axis=0
        )
        scored_count = count + settings.SILENCE_FRAMES
        sentinel = scored_count * speakers
        flat = scores.T.reshape(-1)
        top = np.argsort(-flat, kind="stable")[: settings.CACHE]
        top = np.where(np.equal(flat.take(top), -np.inf), sentinel, top)
        top = np.sort(top)
        frames = np.where(np.equal(top, sentinel), count, np.minimum(top % scored_count, count))
        return np.take(embeddings, frames, axis=0), np.take(probabilities, frames, axis=0)


def _boost(scores: NDArray[np.float32], count: int, boost: float) -> NDArray[np.float32]:
    result = scores.copy()
    for speaker in range(Nemotron.SPEAKERS):
        column = result[:, speaker]
        indices = np.argsort(-column, kind="stable")[:count]
        column[indices] += boost
    return result


def _features(
    audio: AudioSource, frontend: InferenceSession, first: int, last: int
) -> NDArray[np.float32]:
    settings = Nemotron()
    valid = audio.samples // settings.HOP
    real_last = min(last, valid)
    if first >= real_last:
        return np.zeros((last - first, settings.MELS), np.float32)
    start = first * settings.HOP - settings.FFT // 2
    end = (real_last - 1) * settings.HOP + settings.FFT // 2
    read_start = max(0, start)
    read_end = min(audio.samples, end)
    original = audio.read(max(0, read_start - 1), read_end)
    preemphasis = np.float32(settings.PREEMPHASIS)
    if read_start:
        emphasized = original[1:] - preemphasis * original[:-1]
    else:
        emphasized = original.copy()
        emphasized[1:] -= preemphasis * original[:-1]
    padded = np.pad(emphasized, (read_start - start, end - read_end)).astype(np.float32, copy=False)
    (features,) = cast("list[NDArray[np.float32]]", frontend.run(None, {"audio": padded[None]}))
    output = cast("NDArray[np.float32]", features[0])
    return np.concatenate(
        [output[: real_last - first], np.zeros((last - real_last, settings.MELS), np.float32)]
    )


def diarize(audio: AudioSource, directory: Path, threads: int) -> tuple[SpeakerTurn, ...]:
    settings = Nemotron()
    frontend = load_session(directory / LocalSpeechFiles.DIARIZATION_FRONTEND, threads=1)
    step = load_session(directory / LocalSpeechFiles.DIARIZATION_STEP, threads=threads)
    metadata = cast(
        "_DiarizationMetadata",
        json.loads((directory / LocalSpeechFiles.DIARIZATION_CONFIG).read_bytes()),
    )
    cache = _SpeakerCache(np.asarray(metadata["silence_embed"], np.float32))
    valid = audio.samples // settings.HOP
    frames = valid + 1
    encoder_frames = -(-frames // settings.SUBSAMPLING)
    active: dict[int, int] = {}
    turns: list[SpeakerTurn] = []
    for first in range(0, encoder_frames, settings.CHUNK):
        last = min(first + settings.CHUNK, encoder_frames)
        context_last = min(last + settings.RIGHT_CONTEXT, encoder_frames)
        features = _features(
            audio,
            frontend,
            first * settings.SUBSAMPLING,
            min(frames, context_last * settings.SUBSAMPLING),
        )
        padding = -len(features) % settings.SUBSAMPLING
        features = np.pad(features, ((0, padding), (0, 0)))
        cached = cache.embeddings
        embeddings, probabilities, pooled = cast(
            "list[NDArray[np.float32]]",
            step.run(None, {"features": features[None], "cache_embeds": cached[None]}),
        )
        cache.update(
            embeddings[0, : last - first],
            cast("NDArray[np.float32]", pooled[0]),
        )
        output = cast("NDArray[np.float32]", probabilities[0])[
            len(cached) * settings.SUBSAMPLING : (len(cached) + last - first) * settings.SUBSAMPLING
        ]
        for index in range(len(output)):
            frame = first * settings.SUBSAMPLING + index
            if frame >= valid:
                break
            for speaker in range(settings.SPEAKERS):
                probability = output.item(index, speaker)
                if probability > settings.ACTIVITY_THRESHOLD:
                    _ = active.setdefault(speaker, frame)
                elif speaker in active:
                    turns.append(_turn(active.pop(speaker), frame, speaker))
    turns.extend(_turn(first, valid, speaker) for speaker, first in active.items())
    return tuple(sorted(turns, key=lambda turn: (turn.start, turn.end, turn.speaker)))


def _turn(first: int, last: int, speaker: int) -> SpeakerTurn:
    seconds = Nemotron.HOP / LocalSpeech.SAMPLE_RATE
    return SpeakerTurn(
        round(first * seconds, 2), round(last * seconds, 2), f"SPEAKER_{speaker:02d}"
    )
