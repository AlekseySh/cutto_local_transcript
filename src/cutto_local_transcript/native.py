from __future__ import annotations

import importlib.machinery
import importlib.util
import platform
import sys
from dataclasses import dataclass
from typing import TYPE_CHECKING, NotRequired, Protocol, TypedDict, cast

import numpy as np

from cutto_local_transcript.assets import NATIVE_DATA, native_manifest, verify_sha256

if TYPE_CHECKING:
    from numpy.typing import NDArray

ALIGN_INTERPOLATION = "nearest"
EXTENSION_NAME = "whisperx_core"


class AlignedWord(TypedDict):
    word: str
    start: NotRequired[float]
    end: NotRequired[float]
    score: NotRequired[float]


class _AlignedSegment(TypedDict):
    words: list[AlignedWord]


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
    ) -> tuple[AlignedWord, ...]:
        blank = next(
            (code for character, code in dictionary.items() if character in ("[pad]", "<pad>")), 0
        )
        cleaned, indices = self._extension.clean_segment(text, language, dictionary)
        emission, tokens = self._extension.align_emission_post(raw, blank, cleaned, dictionary)
        result = self._extension.align_assemble(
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
            False,  # noqa: FBT003 - upstream positional ABI
            None,
        )
        match result["ok"]:
            case False:
                message = f"Local word alignment failed for the {start:.2f} to {end:.2f} s segment."
                raise ValueError(message)
            case True:
                words = tuple(
                    word for segment in result["subsegments"] for word in segment["words"]
                )
        lexical_scores = [
            word.get("score") for word in words if any(char.isalnum() for char in word["word"])
        ]
        all_lexical_scores_zero = bool(lexical_scores) and all(
            score == 0 for score in lexical_scores
        )
        relative_logits = np.subtract(raw, np.max(raw, axis=1, keepdims=True))
        constant_frames = bool(np.all(np.equal(relative_logits, relative_logits[:1])))
        match constant_frames or all_lexical_scores_zero:
            case True:
                message = (
                    f"Local word alignment found no acoustic evidence "
                    f"for the {start:.2f} to {end:.2f} s segment."
                )
                raise ValueError(message)
            case False:
                return words

    def smoke_test(self) -> None:
        match self._extension.clean_segment("a", "en", {"a": 1}):
            case ("a", [0]):
                return
            case _:
                message = "The native alignment helper returned unexpected smoke test data."
                raise RuntimeError(message)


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
