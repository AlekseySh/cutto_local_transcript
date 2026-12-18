from __future__ import annotations

import json
import re
import subprocess
import sys
import unicodedata
from difflib import SequenceMatcher
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, cast

from cutto_local_transcript.const import LocalSpeech
from cutto_local_transcript.runtime import configure_compute

if TYPE_CHECKING:
    from cutto_local_transcript.identity import ProviderInfo
    from cutto_local_transcript.transcript import Transcript

_MIN_TEXT_SIMILARITY = 0.65
_FIXTURE_LANGUAGES = ("en", "ru")


def _tokens(text: str) -> list[str]:
    normalized = unicodedata.normalize("NFC", text).casefold().replace("\u0451", "\u0435")
    return re.findall(r"[^\W_]+", normalized)


def fixture_failures(
    transcript: Transcript, *, language: str, reference: str, duration: float
) -> list[str]:
    failures: list[str] = []
    if transcript["transcription_issues"]:
        failures.append("transcript contains transcription issues")
    if transcript["language"] != language:
        failures.append(f"expected language {language}, got {transcript['language']}")
    words = transcript["words"]
    expected = _tokens(reference)
    actual = _tokens(" ".join(word["text"] for word in words))
    similarity = SequenceMatcher(None, expected, actual, autojunk=False).ratio()
    if not expected or not actual or similarity < _MIN_TEXT_SIMILARITY:
        failures.append(f"reference text similarity {similarity:.0%} is too low")
    if any(not 0 <= word["start_sec"] < word["end_sec"] <= duration for word in words) or any(
        left["start_sec"] > right["start_sec"] for left, right in pairwise(words)
    ):
        failures.append(f"word timestamps are out of order or outside the {duration:g} s clip")
    if not any(word.get("speaker_id", "").strip() for word in words):
        failures.append("transcript contains no speaker labels")
    return failures


def fixture_duration(source: Path) -> float:
    from cutto_local_transcript.audio import decoded_audio  # noqa: PLC0415 - keep info cheap

    with decoded_audio(source) as audio:
        return audio.samples / LocalSpeech.SAMPLE_RATE


def _check_fixture(
    entrypoint: Path, fixtures: Path, language: str, provider: ProviderInfo
) -> list[str]:
    source = (fixtures / f"{language}.flac").resolve(strict=True)
    reference = (fixtures / f"{language}.txt").read_text(encoding="utf-8")
    duration = fixture_duration(source)
    with TemporaryDirectory() as directory:
        output = Path(directory) / "transcript.json"
        _ = subprocess.run(  # noqa: S603 - installed CLI and local fixture paths
            (
                entrypoint,
                "transcribe",
                "--input",
                source,
                "--output",
                output,
                "--language",
                language,
            ),
            check=True,
        )
        transcript = cast("Transcript", json.loads(output.read_bytes()))
    failures = fixture_failures(
        transcript, language=language, reference=reference, duration=duration
    )
    if transcript["provider"] != provider:
        failures.append("transcript provider differs from info")
    return failures


def run_self_test(fixtures: Path) -> int:
    entrypoint = Path(sys.argv[0]).absolute()
    if sys.platform == "win32":
        entrypoint = entrypoint.with_suffix(".exe")
    try:
        fixtures = fixtures.resolve(strict=True)
        _ = subprocess.run((entrypoint, "doctor"), check=True)  # noqa: S603 - installed CLI
        info = subprocess.run(  # noqa: S603 - installed CLI
            (entrypoint, "info"), stdout=subprocess.PIPE, check=True
        )
        provider = cast("ProviderInfo", json.loads(info.stdout))
        _ = configure_compute()
        for language in _FIXTURE_LANGUAGES:
            _ = sys.stderr.write(f"cutto-transcribe self-test: checking {language}\n")
            failures = _check_fixture(entrypoint, fixtures, language, provider)
            if failures:
                _ = sys.stderr.write(f"cutto-transcribe self-test: {', '.join(failures)}\n")
                return 1
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        _ = sys.stderr.write(f"cutto-transcribe self-test: {error}\n")
        return 1
    _ = sys.stderr.write("cutto-transcribe self-test: both fixtures passed\n")
    return 0


__all__ = ("fixture_duration", "fixture_failures", "run_self_test")
