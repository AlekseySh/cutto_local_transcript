from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING, TypedDict, cast

import numpy as np

from cutto_local_transcript.const import (
    WHISPER_LANGUAGE_CODE,
    LocalSpeech,
    LocalSpeechFiles,
    Whisper,
)
from cutto_local_transcript.onnx import load_session
from cutto_local_transcript.whisper import WhisperFeatures, WhisperTokenizer

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence
    from pathlib import Path

    from numpy.typing import NDArray
    from onnxruntime import InferenceSession

    from cutto_local_transcript.audio import AudioChunk, AudioSource
    from cutto_local_transcript.transcript import TranscriptionIssue, TranscriptionIssueType

_MIN_LOOP_COPIES = 10


class _Suppression(TypedDict):
    suppress_tokens: list[int]
    suppress_blank: list[int]


@dataclass(frozen=True)
class Segment:
    chunk: AudioChunk
    text: str


def recognize(  # noqa: PLR0913 - recognition inputs and progress callback
    audio: AudioSource,
    chunks: tuple[AudioChunk, ...],
    directory: Path,
    threads: int,
    *,
    report_position: Callable[[int], None],
    supported_languages: Sequence[str],
    forced_language: str | None = None,
) -> tuple[tuple[Segment, ...], str, list[TranscriptionIssue]]:
    zero = {chunk for chunk in chunks if not np.any(audio.read(chunk.start, chunk.end))}
    if len(zero) == len(chunks):
        report_position(0)
        report_position(audio.samples)
        return (), "und", []

    tokenizer = WhisperTokenizer(directory / LocalSpeechFiles.TOKENIZER)
    extractor = WhisperFeatures()
    model = load_session(directory / LocalSpeechFiles.MODEL, threads=threads)
    suppression = cast(
        "_Suppression", json.loads((directory / LocalSpeechFiles.SUPPRESSION).read_bytes())
    )
    vocabulary = tokenizer.vocabulary
    sampled: dict[AudioChunk, NDArray[np.float32]] = {}

    def features_for(chunk: AudioChunk) -> NDArray[np.float32]:
        return extractor.extract(audio.read(chunk.start, chunk.end))

    def detect(chunk: AudioChunk) -> str:
        features = features_for(chunk)
        sampled[chunk] = features
        return _detect_language(model, vocabulary, features)

    language = forced_language
    if language is None:
        samples = _language_samples(tuple(chunk for chunk in chunks if chunk not in zero))
        language = _select_language((detect(chunk) for chunk in samples), supported_languages)
    prompt = [
        vocabulary[token]
        for token in (
            "<|startoftranscript|>",
            f"<|{language}|>",
            "<|transcribe|>",
            "<|notimestamps|>",
        )
    ]
    end_token = vocabulary[Whisper.END_OF_TEXT]
    vocabulary_mask = np.ones(len(vocabulary), dtype=np.int32)
    vocabulary_mask[suppression["suppress_tokens"]] = 0
    prefix_mask = np.ones((1, len(vocabulary)), dtype=np.int32)
    prefix_mask[:, suppression["suppress_blank"]] = 0
    segments: list[Segment] = []
    issues: list[TranscriptionIssue] = []
    report_position(0)
    for chunk in chunks:
        if chunk in zero:
            report_position(chunk.end)
            continue
        features = sampled.pop(chunk, None)
        if features is None:
            features = features_for(chunk)
        sequence = _generate(
            model,
            features,
            prompt,
            vocabulary_mask,
            prefix_mask,
            length=LocalSpeech.MAX_TOKENS,
            beams=LocalSpeech.BEAMS,
        )
        text, issue = _decode(tokenizer, sequence, len(prompt), end_token, chunk)
        if text:
            segments.append(Segment(chunk, text))
        if issue is not None:
            issues.append(issue)
        report_position(chunk.end)
    return tuple(segments), language, issues


def _decode(
    tokenizer: WhisperTokenizer,
    sequence: list[int],
    prompt_size: int,
    end_token: int,
    chunk: AudioChunk,
) -> tuple[str, TranscriptionIssue | None]:
    generated = sequence[prompt_size:]
    completed = end_token in generated
    if not completed and len(sequence) >= LocalSpeech.MAX_TOKENS:
        return "", _issue(
            chunk, "decoder_limit", "Whisper reached its token limit without an end token."
        )

    stop = generated.index(end_token) if completed else len(generated)
    text = " ".join(tokenizer.decode(generated[:stop]).split())
    copies = _repeat_count(text) if completed else 0
    if copies >= _MIN_LOOP_COPIES:
        return text, _issue(
            chunk, "suspected_loop", f"Whisper repeated a word or phrase {copies} times in a row."
        )
    return text, None


def _repeat_count(text: str) -> int:
    normalized = unicodedata.normalize("NFC", text)
    words = [
        match[0].casefold().replace("\u0451", "\u0435")
        for match in re.finditer(r"[^\W_]+", normalized)
    ]
    best = 0
    for width in range(1, len(words) // _MIN_LOOP_COPIES + 1):
        consecutive = longest = 0
        # Matching words one phrase apart establish one period across the run.
        for left, right in zip(words, words[width:], strict=False):
            consecutive = consecutive + 1 if left == right else 0
            longest = max(longest, consecutive)
        best = max(best, 1 + longest // width)
    return best


def _issue(chunk: AudioChunk, kind: TranscriptionIssueType, description: str) -> TranscriptionIssue:
    return {
        "start_sec": chunk.start / LocalSpeech.SAMPLE_RATE,
        "end_sec": chunk.end / LocalSpeech.SAMPLE_RATE,
        "type": kind,
        "description": description,
    }


def _generate(  # noqa: PLR0913 - Whisper beam-search inputs
    model: InferenceSession,
    features: NDArray[np.float32],
    prompt: list[int],
    vocabulary_mask: NDArray[np.int32],
    prefix_mask: NDArray[np.int32],
    *,
    length: int,
    beams: int,
) -> list[int]:
    feeds = {
        "input_features": features,
        "max_length": np.array([length], np.int32),
        "min_length": np.array([0], np.int32),
        "num_beams": np.array([beams], np.int32),
        "num_return_sequences": np.array([1], np.int32),
        "length_penalty": np.array([1], np.float32),
        "repetition_penalty": np.array([1], np.float32),
        "vocab_mask": vocabulary_mask,
        "prefix_vocab_mask": prefix_mask,
        "decoder_input_ids": np.array([prompt], np.int32),
    }
    output = cast("list[NDArray[np.int32]]", model.run(["sequences"], feeds))[0]
    return [int(token) for token in output.reshape(-1)]


def _language_samples(candidates: tuple[AudioChunk, ...]) -> tuple[AudioChunk, ...]:
    if len(candidates) >= LocalSpeech.LANGUAGE_SAMPLE_LIMIT:
        return candidates[len(candidates) // 2], candidates[-1], candidates[0]
    return candidates


def _select_language(detections: Iterable[str], supported_languages: Sequence[str]) -> str:
    votes: Counter[str] = Counter()
    for detection in detections:
        votes[detection] += 1
        if votes[detection] > LocalSpeech.LANGUAGE_SAMPLE_LIMIT // 2:
            break
    match votes.most_common(1):
        case [(language, count)] if count * 2 > votes.total():
            if language in supported_languages:
                return language
            message = f"Local transcription detected unsupported language {language!r}."
        case _:
            message = (
                "Local transcription could not determine a dominant language. "
                "Use audio with one primary language."
            )
    message = f"{message} Supported languages: {', '.join(supported_languages)}."
    raise ValueError(message)


def _detect_language(
    model: InferenceSession, vocabulary: Mapping[str, int], features: NDArray[np.float32]
) -> str:
    languages = {
        token: spelling[2:-2]
        for spelling, token in vocabulary.items()
        if spelling.startswith("<|")
        and spelling.endswith("|>")
        and WHISPER_LANGUAGE_CODE.fullmatch(spelling[2:-2])
    }
    prefix_mask = np.zeros((1, len(vocabulary)), np.int32)
    prefix_mask[:, list(languages)] = 1
    sequence = _generate(
        model,
        features,
        [vocabulary["<|startoftranscript|>"]],
        np.ones(len(vocabulary), np.int32),
        prefix_mask,
        length=LocalSpeech.LANGUAGE_TOKENS,
        beams=1,
    )
    return languages[sequence[1]]
