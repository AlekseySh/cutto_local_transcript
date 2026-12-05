from collections.abc import Callable
from math import ceil, floor
from typing import TYPE_CHECKING

import numpy as np

from cutto_local_transcript.const import LocalSpeech

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from cutto_local_transcript.native import AlignedCharacter, AlignedWord

BOUNDARY_SEARCH_SECONDS = 1.0
BOUNDARY_CONTEXT_SECONDS = 0.1
NATIVE_ROUNDING_TOLERANCE_SECONDS = 0.0005


def repair_stretched_word_timings(
    words: tuple["AlignedWord", ...],
    raw: "NDArray[np.float32]",
    *,
    segment_bounds: tuple[float, float],
    dictionary: dict[str, int],
    align_word: Callable[
        [str, "NDArray[np.float32]", float, float], tuple["AlignedCharacter", ...]
    ],
) -> tuple["AlignedWord", ...]:
    first, last = segment_bounds
    step = (last - first) / len(raw)
    repaired: list[AlignedWord] = []
    for index, word in enumerate(words):
        start, end = word.get("start"), word.get("end")
        if start is None or end is None or end - start <= LocalSpeech.ALIGN_MAX_NORMAL_WORD_SECONDS:
            repaired.append(word)
            continue
        text = "".join(character for character in word["word"].casefold() if character.isalnum())
        lower = words[index - 1].get("end", first) if index else first
        upper = words[index + 1].get("start", last) if index + 1 < len(words) else last
        matches: list[tuple[float, float]] = []
        if text and all(character in dictionary for character in text):
            labels = [dictionary[character] for character in text]
            for left, right in (
                (start - BOUNDARY_CONTEXT_SECONDS, start + BOUNDARY_SEARCH_SECONDS),
                (end - BOUNDARY_SEARCH_SECONDS, end + BOUNDARY_CONTEXT_SECONDS),
            ):
                start_frame = ceil((max(left, lower, first) - first) / step)
                stop_frame = floor((min(right, upper, last) - first) / step)
                if stop_frame - start_frame < len(text):
                    continue
                match = _locate_word(
                    text,
                    raw[start_frame:stop_frame],
                    bounds=(first + start_frame * step, first + stop_frame * step),
                    labels=labels,
                    align_word=align_word,
                )
                if match is not None:
                    matches.append(match)
        match matches:
            case [(matched_start, matched_end)]:
                repaired.append({**word, "start": matched_start, "end": matched_end})
            case _:
                repaired.append({**word, "end_doubtful": True})
    return tuple(repaired)


def _locate_word(
    text: str,
    raw: "NDArray[np.float32]",
    *,
    bounds: tuple[float, float],
    labels: list[int],
    align_word: Callable[
        [str, "NDArray[np.float32]", float, float], tuple["AlignedCharacter", ...]
    ],
) -> tuple[float, float] | None:
    origin, end = bounds
    step = (end - origin) / len(raw)
    characters = align_word(text, raw, origin, end)
    if "".join(character["char"] for character in characters) != text:
        return None
    matched_start, matched_end = characters[0].get("start"), characters[-1].get("end")
    if (
        matched_start is None
        or matched_end is None
        or not (
            origin - NATIVE_ROUNDING_TOLERANCE_SECONDS
            <= matched_start
            < matched_end
            <= end + NATIVE_ROUNDING_TOLERANCE_SECONDS
        )
    ):
        return None
    frames: list[int] = []
    for character in characters:
        start = character.get("start")
        if start is None:
            return None
        frame = round((start - origin) / step)
        if not 0 <= frame < len(raw) or (frames and frame <= frames[-1]):
            return None
        frames.append(frame)

    logits = raw[frames]
    weights = np.exp(logits - logits.max(axis=1, keepdims=True))
    lexical_weights = weights[np.arange(len(labels)), labels]
    label_count = raw.size // len(raw)
    # Each lexical transition must beat a uniform label distribution.
    # Native mean scores also count the intervening blank frames.
    if (lexical_weights * label_count <= weights.sum(axis=1)).any():
        return None
    start, stop = max(origin, matched_start), min(end, matched_end)
    return (start, stop) if start < stop else None


__all__ = ("repair_stretched_word_timings",)
