"""Score CUTTO v1 transcripts against timed reference words."""

import argparse
import json
import math
import re
import sys
import unicodedata
from collections import defaultdict
from itertools import pairwise, permutations
from pathlib import Path
from statistics import mean, median
from typing import Final, NotRequired, TypedDict, cast

EDGES: Final = ("start", "end")
P90: Final = 0.9
DIAGONAL: Final = 0
DELETION: Final = 1
INSERTION: Final = 2


class Word(TypedDict):
    start: float | None
    end: float | None
    text: str
    speaker: str | None


class Turn(TypedDict):
    start: float
    end: float
    speaker: str


class Reference(TypedDict):
    duration: float
    words: list[Word]


class TranscriptWord(TypedDict):
    start_sec: float
    end_sec: float
    text: str
    speaker_id: NotRequired[str]


class Transcript(TypedDict):
    words: list[TranscriptWord]


def _tokens(words: list[Word]) -> list[Word]:
    result: list[Word] = []
    for word in words:
        text = unicodedata.normalize("NFC", word["text"])
        text = text.casefold().replace("\u0451", "\u0435").replace("\u2019", "'")
        tokens = [match[0] for match in re.finditer(r"[^\W_]+(?:'[^\W_]+)*", text)]
        result.extend(
            Word(
                start=word["start"] if index == 0 else None,
                end=word["end"] if index == len(tokens) - 1 else None,
                text=token,
                speaker=word["speaker"],
            )
            for index, token in enumerate(tokens)
        )
    return result


def _diagonal(cost: tuple[int, int], *, exact: bool) -> tuple[int, int]:
    edits, negative_matches = cost
    return edits + (not exact), negative_matches - exact


def _add_edit(cost: tuple[int, int]) -> tuple[int, int]:
    edits, negative_matches = cost
    return edits + 1, negative_matches


def _alignment(reference: list[Word], hypothesis: list[Word]) -> list[tuple[int, int]]:
    columns = len(hypothesis) + 1
    directions = bytearray((len(reference) + 1) * columns)
    directions[1:columns] = bytes([INSERTION]) * len(hypothesis)
    previous = [(index, 0) for index in range(columns)]
    for ref_index, ref_word in enumerate(reference, 1):
        offset = ref_index * columns
        directions[offset] = DELETION
        row = [(ref_index, 0)]
        ref_text = ref_word["text"]
        for hyp_index, hyp_word in enumerate(hypothesis, 1):
            best = _diagonal(previous[hyp_index - 1], exact=ref_text == hyp_word["text"])
            direction = DIAGONAL
            deletion = _add_edit(previous[hyp_index])
            if deletion < best:
                best, direction = deletion, DELETION
            insertion = _add_edit(row[-1])
            if insertion < best:
                best, direction = insertion, INSERTION
            row.append(best)
            directions[offset + hyp_index] = direction
        previous = row

    ref_index, hyp_index = len(reference), len(hypothesis)
    pairs: list[tuple[int, int]] = []
    while ref_index or hyp_index:
        direction = directions[ref_index * columns + hyp_index]
        if direction == DIAGONAL:
            pairs.append((ref_index - 1, hyp_index - 1))
            ref_index -= 1
            hyp_index -= 1
        elif direction == DELETION:
            pairs.append((ref_index - 1, -1))
            ref_index -= 1
        else:
            pairs.append((-1, hyp_index - 1))
            hyp_index -= 1
    return list(reversed(pairs))


def _speaker_mapping(overlap: dict[tuple[str, str], float]) -> dict[str, str]:
    references = sorted({ref for ref, _ in overlap})
    hypotheses: list[str | None] = []
    hypotheses.extend(sorted({hyp for _, hyp in overlap}))
    hypotheses.extend([None] * max(0, len(references) - len(hypotheses)))
    assignment = max(
        permutations(hypotheses, len(references)),
        key=lambda speakers: sum(
            overlap.get((ref, hyp), 0.0)
            for ref, hyp in zip(references, speakers, strict=True)
            if hyp is not None
        ),
    )
    return {
        hyp: ref
        for ref, hyp in zip(references, assignment, strict=True)
        if hyp is not None and (ref, hyp) in overlap
    }


def _word_speakers(exact: list[tuple[Word, Word]]) -> dict[str, object]:
    overlap: defaultdict[tuple[str, str], float] = defaultdict(float)
    reference_labeled = 0
    for ref, hyp in exact:
        ref_speaker, hyp_speaker = ref["speaker"], hyp["speaker"]
        if ref_speaker is not None:
            reference_labeled += 1
            if hyp_speaker is not None:
                overlap[ref_speaker, hyp_speaker] += 1
    mapped = _speaker_mapping(overlap)
    correct = sum(
        ref["speaker"] is not None
        and hyp["speaker"] is not None
        and mapped.get(hyp["speaker"]) == ref["speaker"]
        for ref, hyp in exact
    )
    return {
        "reference_labeled_exact_words": reference_labeled,
        "both_labeled_exact_words": int(sum(overlap.values())),
        "accuracy": correct / reference_labeled if reference_labeled else None,
        "speaker_mapping": mapped,
    }


def _word_timing(reference: list[Word], exact: list[tuple[Word, Word]]) -> dict[str, object]:
    errors: list[float] = []
    for ref, hyp in exact:
        for edge in EDGES:
            ref_time, hyp_time = ref[edge], hyp[edge]
            if ref_time is not None and hyp_time is not None:
                errors.append(abs(ref_time - hyp_time))
    errors.sort()
    reference_boundaries = sum(word[edge] is not None for word in reference for edge in EDGES)
    matched_boundaries = sum(ref[edge] is not None for ref, _ in exact for edge in EDGES)
    return {
        "reference_boundaries": reference_boundaries,
        "exact_match_reference_boundaries": matched_boundaries,
        "scored_boundaries": len(errors),
        "coverage": len(errors) / reference_boundaries if reference_boundaries else None,
        "missing_hypothesis_boundaries": matched_boundaries - len(errors),
        "mae_seconds": mean(errors) if errors else None,
        "median_seconds": median(errors) if errors else None,
        "p90_seconds": errors[math.ceil(len(errors) * P90) - 1] if errors else None,
    }


def score_words(reference: list[Word], hypothesis: list[TranscriptWord]) -> dict[str, object]:
    ref_words = _tokens(reference)
    hyp_words = _tokens(
        [
            Word(
                start=word["start_sec"],
                end=word["end_sec"],
                text=word["text"],
                speaker=word.get("speaker_id"),
            )
            for word in hypothesis
        ]
    )
    pairs = _alignment(ref_words, hyp_words)
    insertions = sum(ref_index == -1 for ref_index, _ in pairs)
    deletions = sum(hyp_index == -1 for _, hyp_index in pairs)
    paired_words = [
        (ref_words[ref_index], hyp_words[hyp_index])
        for ref_index, hyp_index in pairs
        if ref_index != -1 and hyp_index != -1
    ]
    exact = [(ref, hyp) for ref, hyp in paired_words if ref["text"] == hyp["text"]]
    substitutions = len(paired_words) - len(exact)
    return {
        "reference_words": len(ref_words),
        "hypothesis_words": len(hyp_words),
        "wer": (insertions + deletions + substitutions) / len(ref_words) if ref_words else None,
        "insertions": insertions,
        "deletions": deletions,
        "substitutions": substitutions,
        "exact_words": len(exact),
        "word_timing": _word_timing(ref_words, exact),
        "word_speakers": _word_speakers(exact),
    }


def _merge(turns: list[Turn], duration: float) -> list[Turn]:
    result: list[Turn] = []
    for turn in sorted(turns, key=lambda item: (item["speaker"], item["start"])):
        speaker = turn["speaker"]
        start, end = max(0.0, turn["start"]), min(duration, turn["end"])
        if end <= start:
            continue
        if result and result[-1]["speaker"] == speaker and start <= result[-1]["end"]:
            result[-1]["end"] = max(result[-1]["end"], end)
        else:
            result.append(Turn(start=start, end=end, speaker=speaker))
    return result


def _regions(
    reference: list[Turn], hypothesis: list[Turn], duration: float, collar: float
) -> list[tuple[float, set[str], set[str]]]:
    collars = [
        (max(0.0, turn[edge] - collar / 2), min(duration, turn[edge] + collar / 2))
        for turn in reference
        for edge in EDGES
    ]
    boundaries = sorted(
        {0.0, duration}
        | {turn[edge] for turn in reference + hypothesis for edge in EDGES}
        | {boundary for interval in collars for boundary in interval}
    )
    result: list[tuple[float, set[str], set[str]]] = []
    for start, end in pairwise(boundaries):
        center = (start + end) / 2
        if any(left <= center < right for left, right in collars):
            continue
        active_reference = {
            turn["speaker"] for turn in reference if turn["start"] <= center < turn["end"]
        }
        active_hypothesis = {
            turn["speaker"] for turn in hypothesis if turn["start"] <= center < turn["end"]
        }
        result.append((end - start, active_reference, active_hypothesis))
    return result


def score_turns(
    reference: list[Turn], hypothesis: list[Turn], duration: float, collar: float
) -> dict[str, object]:
    regions = _regions(_merge(reference, duration), _merge(hypothesis, duration), duration, collar)
    overlap: defaultdict[tuple[str, str], float] = defaultdict(float)
    for length, ref_active, hyp_active in regions:
        for ref_speaker in ref_active:
            for hyp_speaker in hyp_active:
                overlap[ref_speaker, hyp_speaker] += length
    mapping = _speaker_mapping(overlap)
    missed = false_alarm = confusion = total = overlap_seconds = scored_seconds = 0.0
    for length, ref_active, hyp_active in regions:
        correct = sum(mapping.get(speaker) in ref_active for speaker in hyp_active)
        missed += length * max(0, len(ref_active) - len(hyp_active))
        false_alarm += length * max(0, len(hyp_active) - len(ref_active))
        confusion += length * (min(len(ref_active), len(hyp_active)) - correct)
        total += length * len(ref_active)
        overlap_seconds += length * (len(ref_active) > 1)
        scored_seconds += length
    return {
        "der": (missed + false_alarm + confusion) / total if total else None,
        "missed_seconds": missed,
        "false_alarm_seconds": false_alarm,
        "confusion_seconds": confusion,
        "reference_speaker_seconds": total,
        "reference_overlap_seconds": overlap_seconds,
        "scored_seconds": scored_seconds,
        "collar_seconds": collar,
        "speaker_mapping": mapping,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    _ = parser.add_argument("--reference", required=True, type=Path, help="timed reference JSON")
    _ = parser.add_argument("--prediction", required=True, type=Path, help="CLI v1 transcript JSON")
    _ = parser.add_argument(
        "--reference-turns", type=Path, help="reference speaker turn array JSON"
    )
    _ = parser.add_argument(
        "--prediction-turns", type=Path, help="predicted speaker turn array JSON"
    )
    _ = parser.add_argument("--collar", type=float, default=0.0, help="full DER collar in seconds")
    arguments = vars(parser.parse_args())
    reference_path = cast("Path", arguments["reference"])
    prediction_path = cast("Path", arguments["prediction"])
    reference_turns = cast("Path | None", arguments["reference_turns"])
    prediction_turns = cast("Path | None", arguments["prediction_turns"])
    collar = cast("float", arguments["collar"])
    if (reference_turns is None) != (prediction_turns is None):
        parser.error("--reference-turns and --prediction-turns must be supplied together")
    if not math.isfinite(collar) or collar < 0:
        parser.error("--collar must be finite and nonnegative")

    reference = cast("Reference", json.loads(reference_path.read_text(encoding="utf-8")))
    prediction = cast("Transcript", json.loads(prediction_path.read_text(encoding="utf-8")))
    result = score_words(reference["words"], prediction["words"])
    if reference_turns is not None and prediction_turns is not None:
        duration = reference["duration"]
        if not math.isfinite(duration) or duration <= 0:
            parser.error("reference duration must be finite and positive for turn scoring")
        result["diarization"] = score_turns(
            cast("list[Turn]", json.loads(reference_turns.read_text(encoding="utf-8"))),
            cast("list[Turn]", json.loads(prediction_turns.read_text(encoding="utf-8"))),
            duration,
            collar,
        )
    _ = sys.stdout.write(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
