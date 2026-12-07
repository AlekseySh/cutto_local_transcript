from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING, TypedDict, cast

import numpy as np
from tokenizers import Tokenizer
from transformers import WhisperFeatureExtractor

from cutto_local_transcript.const import WHISPER_LANGUAGE_CODE, LocalSpeech, LocalSpeechFiles
from cutto_local_transcript.onnx import load_session

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence
    from pathlib import Path

    from numpy.typing import NDArray
    from onnxruntime import InferenceSession

    from cutto_local_transcript.audio import AudioChunk, AudioSource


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
) -> tuple[tuple[Segment, ...], str]:
    zero = {chunk for chunk in chunks if not np.any(audio.read(chunk.start, chunk.end))}
    if len(zero) == len(chunks):
        report_position(0)
        report_position(audio.samples)
        return (), "und"

    tokenizer = Tokenizer.from_file(str(directory / LocalSpeechFiles.TOKENIZER))
    extractor = WhisperFeatureExtractor.from_pretrained(str(directory), local_files_only=True)
    model = load_session(directory / LocalSpeechFiles.MODEL, threads=threads)
    suppression = cast(
        "_Suppression", json.loads((directory / LocalSpeechFiles.SUPPRESSION).read_bytes())
    )
    vocabulary = tokenizer.get_vocab()
    sampled: dict[AudioChunk, NDArray[np.float32]] = {}

    def features_for(chunk: AudioChunk) -> NDArray[np.float32]:
        return extractor(
            audio.read(chunk.start, chunk.end),
            sampling_rate=LocalSpeech.SAMPLE_RATE,
            return_tensors="np",
        ).input_features

    def detect(chunk: AudioChunk) -> str:
        features = features_for(chunk)
        sampled[chunk] = features
        return _detect_language(model, tokenizer, features)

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
    end_token = vocabulary["<|endoftext|>"]
    vocabulary_mask = np.ones(tokenizer.get_vocab_size(), dtype=np.int32)
    vocabulary_mask[suppression["suppress_tokens"]] = 0
    prefix_mask = np.ones((1, tokenizer.get_vocab_size()), dtype=np.int32)
    prefix_mask[:, suppression["suppress_blank"]] = 0
    segments: list[Segment] = []
    report_position(0)
    for chunk in chunks:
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
        text = "" if chunk in zero else _decode(tokenizer, sequence, len(prompt), end_token, chunk)
        segments.append(Segment(chunk, " ".join(text.split())))
        report_position(chunk.end)
    return tuple(segments), language


def _decode(
    tokenizer: Tokenizer, sequence: list[int], prompt_size: int, end_token: int, chunk: AudioChunk
) -> str:
    generated = sequence[prompt_size:]
    match end_token in generated:
        case True:
            stop = generated.index(end_token)
        case False if len(sequence) >= LocalSpeech.MAX_TOKENS:
            first = chunk.start / LocalSpeech.SAMPLE_RATE
            last = chunk.end / LocalSpeech.SAMPLE_RATE
            message = (
                f"Local speech recognition reached the {LocalSpeech.MAX_TOKENS}-token limit "
                f"without an end token in the segment from {first:.2f} to {last:.2f} s."
            )
            raise ValueError(message)
        case False:
            stop = len(generated)
    return tokenizer.decode(
        [token for token in generated[:stop] if token < end_token], skip_special_tokens=True
    )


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
    model: InferenceSession, tokenizer: Tokenizer, features: NDArray[np.float32]
) -> str:
    vocabulary = tokenizer.get_vocab()
    languages = {
        token: spelling[2:-2]
        for spelling, token in vocabulary.items()
        if spelling.startswith("<|")
        and spelling.endswith("|>")
        and WHISPER_LANGUAGE_CODE.fullmatch(spelling[2:-2])
    }
    prefix_mask = np.zeros((1, tokenizer.get_vocab_size()), np.int32)
    prefix_mask[:, list(languages)] = 1
    sequence = _generate(
        model,
        features,
        [vocabulary["<|startoftranscript|>"]],
        np.ones(tokenizer.get_vocab_size(), np.int32),
        prefix_mask,
        length=LocalSpeech.LANGUAGE_TOKENS,
        beams=1,
    )
    return languages[sequence[1]]
