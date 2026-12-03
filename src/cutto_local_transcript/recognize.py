from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, TypedDict, cast

import numpy as np
from tokenizers import Tokenizer
from transformers import WhisperFeatureExtractor

from cutto_local_transcript.const import LocalSpeech, LocalSpeechFiles
from cutto_local_transcript.onnx import load_session

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray
    from onnxruntime import InferenceSession

    from cutto_local_transcript.audio import AudioSource


class _Suppression(TypedDict):
    suppress_tokens: list[int]
    suppress_blank: list[int]


@dataclass(frozen=True)
class Segment:
    start: int
    end: int
    text: str


def recognize(
    audio: AudioSource, chunks: tuple[tuple[int, int], ...], directory: Path, threads: int
) -> tuple[tuple[Segment, ...], str]:
    tokenizer = Tokenizer.from_file(str(directory / LocalSpeechFiles.TOKENIZER))
    extractor = WhisperFeatureExtractor.from_pretrained(str(directory), local_files_only=True)
    model = load_session(directory / LocalSpeechFiles.MODEL, threads=threads)
    suppression = cast(
        "_Suppression", json.loads((directory / LocalSpeechFiles.SUPPRESSION).read_bytes())
    )
    vocabulary = tokenizer.get_vocab()
    first, last = chunks[0]
    features = extractor(
        audio.read(first, last), sampling_rate=LocalSpeech.SAMPLE_RATE, return_tensors="np"
    ).input_features
    language = _detect_language(model, tokenizer, features)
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
    for index, (first, last) in enumerate(chunks):
        if index:
            features = extractor(
                audio.read(first, last), sampling_rate=LocalSpeech.SAMPLE_RATE, return_tensors="np"
            ).input_features
        sequence = _generate(
            model,
            features,
            prompt,
            vocabulary_mask,
            prefix_mask,
            length=LocalSpeech.MAX_TOKENS,
            beams=LocalSpeech.BEAMS,
        )
        generated = sequence[len(prompt) :]
        stop = generated.index(end_token) if end_token in generated else len(generated)
        text = tokenizer.decode(
            [token for token in generated[:stop] if token < end_token], skip_special_tokens=True
        )
        segments.append(Segment(first, last, " ".join(text.split())))
    return tuple(segments), language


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


def _detect_language(
    model: InferenceSession, tokenizer: Tokenizer, features: NDArray[np.float32]
) -> str:
    vocabulary = tokenizer.get_vocab()
    languages = {
        token: spelling[2:-2]
        for spelling, token in vocabulary.items()
        if re.fullmatch(r"<\|[a-z]{2,3}\|>", spelling)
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
    language = languages[sequence[1]]
    match language:
        case "en" | "ru":
            return language
        case _:
            message = f"Local transcription detected unsupported language {language!r}; only Russian and English are supported."
            raise ValueError(message)
