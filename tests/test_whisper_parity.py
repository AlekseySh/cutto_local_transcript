"""Check the production Whisper frontend against frozen and optional live references."""

from __future__ import annotations

import json
import os
from itertools import product
from typing import TYPE_CHECKING, Protocol, cast

import numpy as np
import pytest

from cutto_local_transcript.assets import MODELS_ENV, model_root
from cutto_local_transcript.const import LocalSpeech, LocalSpeechFiles, Whisper
from cutto_local_transcript.whisper import (
    WhisperFeatures,
    WhisperTokenizer,
    _mel_filters,  # pyright: ignore[reportPrivateUsage]
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from pathlib import Path
    from types import ModuleType

    from numpy.typing import NDArray

_RATE = LocalSpeech.SAMPLE_RATE


class _ReferenceExtractor(Protocol):
    mel_filters: NDArray[np.float64]

    def __call__(
        self, audio: NDArray[np.float32], /, **_kwargs: int | str
    ) -> Mapping[str, NDArray[np.float32]]: ...


class _ReferenceTokenizer(Protocol):
    def get_vocab(self) -> dict[str, int]: ...
    def get_vocab_size(self) -> int: ...
    def decode(self, ids: list[int], /, **_kwargs: bool) -> str: ...


class _ReferenceTokenizerFactory(Protocol):
    def from_file(self, path: str, /) -> _ReferenceTokenizer: ...


def test_whisper_features_preserve_reference_values() -> None:
    pcm = ((np.arange(4097) * 73 + 17) % 251 - 125).astype(np.float32) / np.float32(128)
    bins = [0, 1, 12, 43, 80, 109, 127, 1]
    frames = [0, 1, 3, 7, 13, 24, 26, 30]
    # Values from the Transformers 4.52.3 NumPy extractor on the same synthetic PCM.
    expected = [
        0.46426529,
        0.60445631,
        0.73636615,
        0.47291315,
        0.67721510,
        0.60297477,
        0.59574509,
        -0.64035118,
    ]
    features = WhisperFeatures().extract(pcm)
    assert features.shape == (1, 128, 3000)
    assert features.dtype == np.float32
    np.testing.assert_allclose(features[0, bins, frames], expected, rtol=0, atol=3e-7)
    silence = WhisperFeatures().extract(np.zeros(1, dtype=np.float32))
    np.testing.assert_array_equal(silence, np.full((1, 128, 3000), -1.5, dtype=np.float32))


@pytest.fixture(scope="module")
def whisper_extractor() -> _ReferenceExtractor:
    module: ModuleType = cast(
        "ModuleType", pytest.importorskip("transformers.models.whisper.feature_extraction_whisper")
    )
    factory = cast("Callable[..., _ReferenceExtractor]", vars(module)["WhisperFeatureExtractor"])
    return factory(
        feature_size=Whisper.MELS,
        sampling_rate=_RATE,
        hop_length=Whisper.HOP,
        chunk_length=Whisper.WINDOW_SECONDS,
        n_fft=Whisper.FFT,
    )


def test_whisper_mel_filters_match(whisper_extractor: _ReferenceExtractor) -> None:
    np.testing.assert_array_equal(
        _mel_filters().view(np.uint64), whisper_extractor.mel_filters.view(np.uint64)
    )


@pytest.mark.parametrize(
    "samples",
    [
        1,
        159,
        160,
        161,
        399,
        400,
        401,
        LocalSpeech.CHUNK_MIN_SECONDS * _RATE + 1,
        LocalSpeech.CHUNK_MAX_SECONDS * _RATE,
        Whisper.WINDOW_SECONDS * _RATE + 1,
    ],
)
def test_whisper_features_match_on_window_boundaries(
    whisper_extractor: _ReferenceExtractor, samples: int
) -> None:
    pcm = np.random.default_rng(128).uniform(-1, 1, samples).astype(np.float32)
    _assert_feature_parity(whisper_extractor, pcm)


@pytest.mark.parametrize("amplitude", [0.0, 1e-7, 1.0])
def test_whisper_features_match_on_silence_and_tones(
    whisper_extractor: _ReferenceExtractor, amplitude: float
) -> None:
    phase = 2 * np.pi * np.arange(_RATE) / _RATE
    pcm = (amplitude * (np.cos(440 * phase) + np.cos(7999 * phase)) / 2).astype(np.float32)
    _assert_feature_parity(whisper_extractor, pcm)


def test_whisper_features_match_on_impulses(whisper_extractor: _ReferenceExtractor) -> None:
    pcm = np.zeros(_RATE, dtype=np.float32)
    pcm[[0, Whisper.HOP, _RATE - 1]] = 1.0
    _assert_feature_parity(whisper_extractor, pcm)


def _assert_feature_parity(extractor: _ReferenceExtractor, pcm: NDArray[np.float32]) -> None:
    # Select the reference NumPy backend even when PyTorch is installed.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            "transformers.models.whisper.feature_extraction_whisper.is_torch_available",
            lambda: False,
        )
        expected = extractor(pcm, sampling_rate=_RATE, return_tensors="np")["input_features"]
    actual = WhisperFeatures().extract(pcm)
    assert expected.shape == actual.shape == (1, 128, 3000)
    assert expected.dtype == actual.dtype == np.float32
    np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))


@pytest.fixture
def tokenizer_path(tmp_path: Path) -> Path:
    alphabet = [
        chr(code) for code in range(33, 324) if code not in range(127, 161) and chr(code) != "\xad"
    ]
    text_tokens = [*alphabet, "hello", "Ð\u013e", "ð\u0141"]
    vocabulary = {token: index for index, token in enumerate(text_tokens)}
    merges: list[list[str]] = []
    data = {
        "model": {"type": "BPE", "vocab": vocabulary, "merges": merges},
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": True,
            "trim_offsets": True,
            "use_regex": True,
        },
        "added_tokens": [
            {
                "id": len(vocabulary) + index,
                "content": content,
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            }
            for index, content in enumerate((Whisper.END_OF_TEXT, "<|en|>"))
        ],
    }
    path = tmp_path / LocalSpeechFiles.TOKENIZER
    _ = path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _single_byte_ids(vocabulary: Mapping[str, int]) -> dict[int, int]:
    # ByteLevel assigns U+0100 onward to ASCII controls, space, DEL, C1 controls and soft hyphen.
    escaped = {
        value: chr(256 + offset) for offset, value in enumerate((*range(33), *range(127, 161), 173))
    }
    return {byte: vocabulary[escaped.get(byte, chr(byte))] for byte in range(256)}


def test_whisper_decodes_utf8_across_token_boundaries(tokenizer_path: Path) -> None:
    tokenizer = WhisperTokenizer(tokenizer_path)
    vocabulary = tokenizer.vocabulary
    single_byte = _single_byte_ids(vocabulary)
    for text in ("", "\x00", " Привет!", "你好", "cafe\u0301", "🦜"):
        assert tokenizer.decode([single_byte[byte] for byte in text.encode()]) == text

    assert (
        tokenizer.decode(
            [
                vocabulary["hello"],
                vocabulary["<|en|>"],
                vocabulary["ð\u0141"],
                single_byte[0xA6],
                single_byte[0x9C],
                vocabulary[Whisper.END_OF_TEXT],
            ]
        )
        == "hello🦜"
    )
    for raw, expected in (
        (b"\xed\xa0\x80", "���"),
        (b"\xe0\x80\x80", "���"),
        (b"\xf4\x90\x80\x80", "����"),
        (b"\xf0\x9f\xa6", "�"),
        (b"\xf0\x9f\x80!", "�!"),
    ):
        assert tokenizer.decode([single_byte[byte] for byte in raw]) == expected


def _reference_tokenizer(path: Path) -> _ReferenceTokenizer:
    module: ModuleType = cast("ModuleType", pytest.importorskip("tokenizers"))
    factory = cast("_ReferenceTokenizerFactory", vars(module)["Tokenizer"])
    return factory.from_file(str(path))


def _assert_decoding_parity(
    reference: _ReferenceTokenizer, tokenizer: WhisperTokenizer, ids: list[int]
) -> None:
    assert tokenizer.decode(ids) == reference.decode(ids, skip_special_tokens=True), ids


def test_whisper_byte_decoding_matches_with_synthetic_vocabulary(tokenizer_path: Path) -> None:
    tokenizer = WhisperTokenizer(tokenizer_path)
    reference = _reference_tokenizer(tokenizer_path)
    _compare_token_decoding(reference, tokenizer)
    vocabulary = tokenizer.vocabulary
    single_byte = _single_byte_ids(vocabulary)
    partial = vocabulary["ð\u0141"]
    for tail in (b"\xa6\x9c", b"\x80!", b""):
        _assert_decoding_parity(
            reference, tokenizer, [partial, *(single_byte[byte] for byte in tail)]
        )


@pytest.mark.skipif(
    not os.environ.get(MODELS_ENV),
    reason=f"Set {MODELS_ENV} to an installed Whisper model bundle.",
)
def test_whisper_byte_decoding_matches_with_installed_vocabulary() -> None:
    path = model_root() / LocalSpeechFiles.WHISPER_DIRECTORY / LocalSpeechFiles.TOKENIZER
    reference = _reference_tokenizer(path)
    tokenizer = WhisperTokenizer(path)
    _compare_token_decoding(reference, tokenizer)
    vocabulary = tokenizer.vocabulary
    end_token = vocabulary[Whisper.END_OF_TEXT]
    tokens = np.array([token for token in vocabulary.values() if token < end_token], dtype=np.int64)
    rng = np.random.default_rng(128)
    for length in (3, 10, 32, LocalSpeech.MAX_TOKENS):
        rows = rng.choice(tokens, size=(100, length))
        for ids in cast("list[list[int]]", rows.tolist()):
            _assert_decoding_parity(reference, tokenizer, ids)

    single_byte = _single_byte_ids(vocabulary)
    for codepoints in (range(0xD800), range(0xE000, 0x110000)):
        for codepoint in codepoints:
            ids = [single_byte[value] for value in chr(codepoint).encode()]
            _assert_decoding_parity(reference, tokenizer, ids)


def _compare_token_decoding(reference: _ReferenceTokenizer, tokenizer: WhisperTokenizer) -> None:
    vocabulary = tokenizer.vocabulary
    assert reference.get_vocab() == vocabulary
    assert reference.get_vocab_size() == len(vocabulary)

    _assert_decoding_parity(reference, tokenizer, [])
    end_token = vocabulary[Whisper.END_OF_TEXT]
    for token in vocabulary.values():
        if token < end_token:
            _assert_decoding_parity(reference, tokenizer, [token])
    single_byte = _single_byte_ids(vocabulary)
    for first, second in product(single_byte.values(), repeat=2):
        _assert_decoding_parity(reference, tokenizer, [first, second])
