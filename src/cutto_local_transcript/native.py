from __future__ import annotations

import importlib.machinery
import importlib.util
import math
import platform
import sys
from dataclasses import dataclass
from itertools import groupby
from typing import TYPE_CHECKING, NotRequired, Protocol, TypedDict, cast

import numpy as np

from cutto_local_transcript.assets import NATIVE_DATA, native_manifest, verify_sha256
from cutto_local_transcript.const import LocalSpeech

if TYPE_CHECKING:
    from numpy.typing import NDArray

ALIGN_INTERPOLATION = "nearest"
EXTENSION_NAME = "whisperx_core"


class AlignedWord(TypedDict):
    word: str
    start: NotRequired[float]
    end: NotRequired[float]
    score: NotRequired[float]
    end_doubtful: NotRequired[bool]


class AlignedCharacter(TypedDict):
    char: str
    start: NotRequired[float]
    end: NotRequired[float]


class _AlignedSegment(TypedDict):
    words: list[AlignedWord]
    chars: NotRequired[list[AlignedCharacter]]


class _AlignmentResult(TypedDict):
    ok: bool
    subsegments: list[_AlignedSegment]


class _AlignmentExtension(Protocol):
    def clean_segment(
        self, text: str, language: str, dictionary: dict[str, int], /
    ) -> tuple[str, list[int]]: ...

    def align_emission_post(
        self, raw: NDArray[np.float32], blank: int, text: str, dictionary: dict[str, int], /
    ) -> tuple[NDArray[np.float32], list[int]]: ...

    def align_assemble(  # noqa: PLR0913, PLR0917 - upstream positional ABI
        self,
        emission: NDArray[np.float32],
        tokens: list[int],
        blank: int,
        cleaned: str,
        text: str,
        indices: list[int],
        start: float,
        end: float,
        language: str,
        _interpolation: str,
        _return_char_alignments: bool,  # noqa: FBT001 - upstream positional ABI
        _progress: None,
        /,
    ) -> _AlignmentResult: ...


@dataclass(frozen=True)
class NativeAlignment:
    _extension: _AlignmentExtension

    def align(  # noqa: PLR0913, PLR0917 - keep the alignment call signature
        self,
        text: str,
        raw: NDArray[np.float32],
        language: str,
        dictionary: dict[str, int],
        start: float,
        end: float,
    ) -> tuple[AlignedWord, ...] | None:
        if not _has_informative_frames(raw, dictionary, (start, end)):
            return None
        if len(raw) < len(text):
            cleaned, _ = self._extension.clean_segment(text, language, dictionary)
            if len(raw) < len(cleaned):
                return None
        result = self.__assemble(text, raw, start, end, language=language, dictionary=dictionary)
        match result["ok"]:
            case False:
                message = f"Local word alignment failed for the {start:.2f} to {end:.2f} s segment."
                raise ValueError(message)
            case True:
                words = tuple(
                    word for segment in result["subsegments"] for word in segment["words"]
                )
        lexical = [word for word in words if any(char.isalnum() for char in word["word"])]
        for word in lexical:
            _validate_word(word, start, end)
        if (
            len(lexical) == 1
            and sum(any(char.isalnum() for char in item) for item in text.split()) == 1
            and _unsupported_single_word(lexical[0], raw, dictionary, start, end)
        ):
            return None
        return None if lexical and all(word.get("score") == 0 for word in lexical) else words

    def align_lexical_word(  # noqa: PLR0913 - keep the alignment call signature
        self,
        text: str,
        raw: NDArray[np.float32],
        start: float,
        end: float,
        *,
        language: str,
        dictionary: dict[str, int],
    ) -> tuple[AlignedCharacter, ...]:
        result = self.__assemble(
            text, raw, start, end, language=language, dictionary=dictionary, characters=True
        )
        match result["ok"]:
            case False:
                return ()
            case True:
                return tuple(
                    character
                    for segment in result["subsegments"]
                    for character in segment.get("chars", [])
                )

    def __assemble(  # noqa: PLR0913 - adapt the parameters of the upstream ABI
        self,
        text: str,
        raw: NDArray[np.float32],
        start: float,
        end: float,
        *,
        language: str,
        dictionary: dict[str, int],
        characters: bool = False,
    ) -> _AlignmentResult:
        blank = _blank_label(dictionary)
        cleaned, indices = self._extension.clean_segment(text, language, dictionary)
        emission, tokens = self._extension.align_emission_post(raw, blank, cleaned, dictionary)
        return self._extension.align_assemble(
            emission,
            tokens,
            blank,
            cleaned,
            text,
            indices,
            start,
            end,
            language,
            ALIGN_INTERPOLATION,
            characters,
            None,
        )

    def smoke_test(self) -> None:
        match self._extension.clean_segment("a", "en", {"a": 1}):
            case ("a", [0]):
                return
            case _:
                message = "The native alignment helper returned unexpected smoke test data."
                raise RuntimeError(message)


def _has_informative_frames(
    raw: NDArray[np.float32], dictionary: dict[str, int], bounds: tuple[float, float]
) -> bool:
    match raw.shape:
        case (int(frames), int(width)) if (
            frames
            and width
            and dictionary
            and len(set(dictionary.values())) == len(dictionary)
            and min(dictionary.values()) >= 0
            and max(dictionary.values()) < width
            and np.isfinite(raw).all()
        ):
            relative_logits = np.subtract(raw, np.max(raw, axis=1, keepdims=True))
        case _:
            message = "Local word alignment returned invalid acoustic logits."
            raise ValueError(message)
    if frames == 1:
        start, end = bounds
        samples = round((end - start) * LocalSpeech.SAMPLE_RATE)
        match samples < LocalSpeech.ALIGN_MIN_SAMPLES + LocalSpeech.ALIGN_FRAME_STEP_SAMPLES:
            case True:
                return False
            case False:
                message = f"Local word alignment returned a single acoustic frame for the {start:.2f} to {end:.2f} s segment."
                raise ValueError(message)
    match bool(np.all(np.equal(relative_logits, relative_logits[:1]))), int(np.argmax(raw[:1])):
        case (False, _):
            return True
        case (True, winner) if (
            winner == _blank_label(dictionary)
            and np.count_nonzero(np.equal(relative_logits[:1], 0)) == 1
        ):
            return False
        case _:
            start, end = bounds
            message = f"Local word alignment returned constant nonblank logits for the {start:.2f} to {end:.2f} s segment."
            raise ValueError(message)


def _blank_label(dictionary: dict[str, int]) -> int:
    return next(
        (code for character, code in dictionary.items() if character in ("[pad]", "<pad>")), 0
    )


def _validate_word(word: AlignedWord, first: float, last: float) -> None:
    match word.get("score"):
        case None:
            pass
        case float(score) if 0 <= score <= 1:
            pass
        case _:
            message = "Local word alignment returned an invalid acoustic score."
            raise ValueError(message)
    match word.get("start"), word.get("end"):
        case float(start), float(end) if (
            math.isfinite(start) and math.isfinite(end) and max(first, start) < min(last, end)
        ):
            return
        case _:
            message = f"Local word alignment returned an invalid interval in the segment from {first:.2f} to {last:.2f} s."
            raise ValueError(message)


def has_lexical_frames(
    raw: NDArray[np.float32],
    dictionary: dict[str, int],
    bounds: tuple[float, float],
    *,
    text: str | None = None,
) -> bool:
    if not _has_informative_frames(raw, dictionary, bounds):
        return False
    letters = {symbol for symbol in dictionary if symbol.isalnum()}
    if text is not None:
        letters = letters.intersection(text.casefold()) or letters
    return _has_supported_labels(raw, dictionary, letters)


def _has_supported_labels(
    raw: NDArray[np.float32], dictionary: dict[str, int], letters: set[str]
) -> bool:
    winners = _supported_frame_labels(raw, dictionary)
    return bool(np.isin(winners, [dictionary[letter] for letter in letters]).any())


def _supported_frame_labels(
    raw: NDArray[np.float32], dictionary: dict[str, int]
) -> NDArray[np.intp]:
    adjusted = raw.copy()
    adjusted[:, _blank_label(dictionary)] += np.float32(math.log(LocalSpeech.ALIGN_BLANK_TIE_RATIO))
    return np.argmax(adjusted, axis=1)


def has_matching_ctc_word(text: str, raw: NDArray[np.float32], dictionary: dict[str, int]) -> bool:
    expected = _representable_forms(text, dictionary)
    if not expected:
        return True
    symbols = {
        label: " " if symbol == "|" else symbol
        for symbol, label in dictionary.items()
        if len(symbol) == 1
    }
    winners = _supported_frame_labels(raw, dictionary)
    labels = cast("list[int]", winners.tolist())
    decoded = "".join(symbols.get(label, "") for label, _ in groupby(labels))
    observed = _lexical_forms(decoded)
    return bool(set(expected).intersection(observed)) or "".join(expected) == "".join(observed)


def _representable_forms(text: str, dictionary: dict[str, int]) -> tuple[str, ...]:
    return tuple(form for form in _lexical_forms(text) if set(form) <= dictionary.keys())


def _lexical_forms(text: str) -> tuple[str, ...]:
    forms = ("".join(char for char in word.casefold() if char.isalnum()) for word in text.split())
    return tuple(filter(None, forms))


def _unsupported_single_word(
    word: AlignedWord,
    raw: NDArray[np.float32],
    dictionary: dict[str, int],
    start: float,
    end: float,
) -> bool:
    text = word["word"].lower()
    letters = {letter for letter in text if letter.isalnum()}
    if not letters or not letters <= dictionary.keys():
        return False
    match word.get("start"), word.get("end"), word.get("score"):
        case (float(first), float(last), float()):
            frame_rate = len(raw) / (end - start)
            lower = round((max(start, first) - start) * frame_rate)
            upper = round((min(end, last) - start) * frame_rate)
            if 0 < upper - lower <= len(text) + LocalSpeech.ALIGN_MINIMAL_EXTRA_FRAMES:
                # Native scores include blank stays. Check the lexical labels in the aligned frames.
                return not _has_supported_labels(raw[lower:upper], dictionary, letters)
        case _:
            return False
    return False


def _platform_target() -> str:
    match (sys.implementation.name, sys.version_info[:2], sys.platform, platform.machine().lower()):
        case ("cpython", (3, 13), "darwin", "arm64"):
            return "darwin-arm64"
        case ("cpython", (3, 13), "win32", "amd64"):
            return "win32-amd64"
        case _:
            message = "Local word alignment requires CPython 3.13 on macOS ARM64 or Windows x64."
            raise RuntimeError(message)


def load_native_alignment() -> NativeAlignment:
    target = native_manifest()["targets"][_platform_target()]
    path = NATIVE_DATA / target["path"]
    verify_sha256(path, target["sha256"])
    loader = importlib.machinery.ExtensionFileLoader(EXTENSION_NAME, str(path))
    spec = importlib.machinery.ModuleSpec(EXTENSION_NAME, loader, origin=str(path))
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return NativeAlignment(cast("_AlignmentExtension", cast("object", module)))
