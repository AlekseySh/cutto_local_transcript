from __future__ import annotations

import json
from typing import TYPE_CHECKING, TypedDict, cast

import numpy as np

from cutto_local_transcript.const import LocalSpeech, Whisper

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

    from numpy.typing import NDArray


class _AddedToken(TypedDict):
    content: str
    id: int
    special: bool


class _BpeModel(TypedDict):
    vocab: dict[str, int]


class _TokenizerFile(TypedDict):
    model: _BpeModel
    added_tokens: list[_AddedToken]


def _mel_filters() -> NDArray[np.float64]:
    # Slaney mel bands, normalized by each band's width in Hz.
    transition_mel = 15
    log_range = cast("np.float64", np.log(6.4))
    max_mel = transition_mel + cast("np.float64", np.log(8.0)) * (27 / log_range)
    mel = np.linspace(0, max_mel, Whisper.MELS + 2, dtype=np.float64)
    hz = 200 * mel / 3
    high_bands = mel >= transition_mel
    hz[high_bands] = 1000 * np.exp((log_range / 27) * (mel[high_bands] - transition_mel))
    bins = np.arange(Whisper.FFT // 2 + 1)[:, None] * (LocalSpeech.SAMPLE_RATE / Whisper.FFT)
    widths = np.diff(hz)
    slopes = hz - bins
    rise = -slopes[:, :-2] / widths[:-1]
    fall = slopes[:, 2:] / widths[1:]
    return np.maximum(np.zeros(1), np.minimum(rise, fall)) * (2 / (hz[2:] - hz[:-2]))


class WhisperFeatures:
    def __init__(self) -> None:
        self.__filters = _mel_filters()
        self.__window = np.hanning(Whisper.FFT + 1)[:-1]

    def extract(self, pcm: NDArray[np.float32]) -> NDArray[np.float32]:
        samples = Whisper.WINDOW_SECONDS * LocalSpeech.SAMPLE_RATE
        pcm = pcm[:samples]
        padded = np.pad(pcm, (0, samples - pcm.size))
        centered = np.pad(padded, Whisper.FFT // 2, mode="reflect")
        frames = np.lib.stride_tricks.sliding_window_view(centered, Whisper.FFT)[:: Whisper.HOP]
        spectrum = np.fft.rfft(frames * self.__window).astype(np.complex64)
        power = np.abs(spectrum, dtype=np.float64) ** 2
        log_mel = np.log10(np.maximum(1e-10, self.__filters.T @ power.T)).astype(np.float32)
        log_mel = log_mel[:, :-1]
        clipped = np.maximum(log_mel, log_mel.max() - np.float32(8.0))
        return ((clipped + np.float32(4.0)) / np.float32(4.0))[None]


class WhisperTokenizer:
    def __init__(self, path: Path) -> None:
        data = cast("_TokenizerFile", json.loads(path.read_bytes()))
        added = data["added_tokens"]
        self.__vocabulary = data["model"]["vocab"] | {item["content"]: item["id"] for item in added}
        special = {item["id"] for item in added if item["special"]}
        # ByteLevel keeps printable Latin-1 and maps the other bytes above U+00FF.
        direct = (*range(33, 127), *range(161, 173), *range(174, 256))
        escaped = sorted(set(range(256)).difference(direct))
        byte_for_char = {chr(value): value for value in direct}
        byte_for_char.update({chr(256 + index): value for index, value in enumerate(escaped)})
        end_token = self.__vocabulary[Whisper.END_OF_TEXT]
        self.__text = {
            token: bytes(byte_for_char[char] for char in spelling)
            for spelling, token in self.__vocabulary.items()
            if token < end_token and token not in special
        }

    @property
    def vocabulary(self) -> Mapping[str, int]:
        return self.__vocabulary

    def decode(self, ids: Sequence[int]) -> str:
        return b"".join(self.__text[token] for token in ids if token in self.__text).decode(
            "utf-8", errors="replace"
        )


__all__ = ("WhisperFeatures", "WhisperTokenizer")
