from __future__ import annotations

import json
import subprocess
from contextlib import contextmanager
from dataclasses import dataclass
from os import SEEK_END
from pathlib import Path
from tempfile import TemporaryFile
from typing import TYPE_CHECKING, TypedDict, cast

import numpy as np

from cutto_local_transcript.const import LocalSpeech, LocalSpeechFiles
from cutto_local_transcript.runtime import resolve_ffmpeg, resolve_ffprobe

if TYPE_CHECKING:
    from collections.abc import Callable, Generator
    from typing import IO

    from numpy.typing import NDArray


class _AudioStream(TypedDict):
    codec_name: str
    sample_rate: str
    channels: int


class _AudioProbe(TypedDict):
    streams: list[_AudioStream]


@dataclass(frozen=True)
class SpeechChunk:
    regions: tuple[tuple[int, int], ...]

    @property
    def start(self) -> int:
        return self.regions[0][0]

    @property
    def end(self) -> int:
        return self.regions[-1][1]

    @property
    def speech_samples(self) -> int:
        return sum(end - start for start, end in self.regions)


class AudioSource:
    def __init__(self, stream: IO[bytes]) -> None:
        self.__stream = stream
        self.__samples = stream.seek(0, SEEK_END) // LocalSpeech.PCM_BYTES

    @property
    def samples(self) -> int:
        return self.__samples

    def read(self, start: int, end: int) -> NDArray[np.float32]:
        _ = self.__stream.seek(start * LocalSpeech.PCM_BYTES)
        return np.frombuffer(self.__stream.read((end - start) * LocalSpeech.PCM_BYTES), dtype="<f4")

    def _speech_regions(
        self, vad: Callable[[NDArray[np.float32]], np.float32]
    ) -> list[tuple[int, int]]:
        settings = LocalSpeech()
        regions: list[tuple[int, int]] = []
        _ = self.__stream.seek(0)
        for start in range(0, self.samples, settings.VAD_BLOCK):
            block = np.frombuffer(
                self.__stream.read(settings.VAD_BLOCK * settings.PCM_BYTES), dtype="<f4"
            )
            padded = np.pad(block, (0, settings.VAD_BLOCK - len(block)))
            if float(vad(padded)) < settings.VAD_THRESHOLD:
                continue
            first = max(0, start - settings.VAD_PADDING)
            last = min(self.samples, start + settings.VAD_BLOCK + settings.VAD_PADDING)
            if regions and first <= regions[-1][1] + settings.VAD_MERGE:
                regions[-1] = (regions[-1][0], last)
            else:
                regions.append((first, last))
        return regions

    def speech_chunks(
        self, vad: Callable[[NDArray[np.float32]], np.float32]
    ) -> tuple[SpeechChunk, ...]:
        settings = LocalSpeech()
        chunks: list[SpeechChunk] = []
        for region_start, last in self._speech_regions(vad):
            first = region_start
            while last - first > settings.CHUNK_MAX_SECONDS * settings.SAMPLE_RATE:
                low = first + settings.CHUNK_MIN_SECONDS * settings.SAMPLE_RATE
                high = min(
                    first + settings.CHUNK_MAX_SECONDS * settings.SAMPLE_RATE,
                    last - settings.CHUNK_MIN_TAIL_SECONDS * settings.SAMPLE_RATE,
                )
                audio = self.read(low, high)
                energies = [
                    np.mean(audio[index : index + settings.ENERGY_SAMPLES] ** 2)
                    for index in range(
                        0, len(audio) - settings.ENERGY_SAMPLES + 1, settings.ENERGY_SAMPLES
                    )
                ]
                cut = (
                    low
                    + int(np.argmin(energies)) * settings.ENERGY_SAMPLES
                    + settings.ENERGY_SAMPLES // 2
                )
                chunks.append(SpeechChunk(((first, cut),)))
                first = cut
            if (
                chunks
                and last - chunks[-1].start <= settings.CHUNK_MAX_SECONDS * settings.SAMPLE_RATE
            ):
                chunks[-1] = SpeechChunk((*chunks[-1].regions, (first, last)))
            else:
                chunks.append(SpeechChunk(((first, last),)))
        return tuple(chunks)


def _run(command: tuple[str, ...], *, stdout: int | IO[bytes] = subprocess.PIPE) -> str:
    result = subprocess.run(  # noqa: S603 - local tools with fixed options and separate paths
        command,
        stdout=stdout,
        stderr=subprocess.PIPE,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    match result.returncode:
        case 0:
            return result.stdout or ""
        case _:
            message = f"{Path(command[0]).name} failed: {result.stderr.strip()}"
            raise OSError(message)


def _check_input(path: Path) -> None:
    report = cast(
        "_AudioProbe",
        json.loads(
            _run(
                (
                    resolve_ffprobe(),
                    "-v",
                    "error",
                    "-protocol_whitelist",
                    "file",
                    "-threads",
                    "1",
                    "-select_streams",
                    "a:0",
                    "-show_entries",
                    "stream=codec_name,sample_rate,channels",
                    "-of",
                    "json",
                    str(path),
                )
            )
        ),
    )
    match report["streams"]:
        case [{"codec_name": "flac", "channels": 1, "sample_rate": rate}] if (
            int(rate) == LocalSpeech.SAMPLE_RATE
        ):
            return
        case _:
            message = "Transcription requires a mono 16 kHz FLAC input."
            raise ValueError(message)


@contextmanager
def decoded_audio(path: Path) -> Generator[AudioSource]:
    _check_input(path)
    # The OS reclaims the PCM when the last handle closes, even after a forced stop.
    with TemporaryFile(prefix=LocalSpeechFiles.PCM_TEMP_PREFIX) as decoded:
        _ = _run(
            (
                resolve_ffmpeg(),
                "-nostdin",
                "-v",
                "error",
                "-threads",
                "1",
                "-filter_threads",
                "1",
                "-protocol_whitelist",
                "file",
                "-i",
                str(path),
                "-map",
                "0:a:0",
                "-vn",
                "-threads",
                "1",
                "-f",
                LocalSpeech.PCM_FORMAT,
                "-c:a",
                LocalSpeech.PCM_CODEC,
                "pipe:1",
            ),
            stdout=decoded,
        )
        yield AudioSource(decoded)
