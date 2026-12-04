from io import BytesIO
from itertools import pairwise

import numpy as np
import pytest

from cutto_local_transcript.audio import AudioChunk, AudioSource
from cutto_local_transcript.const import LocalSpeech


@pytest.mark.parametrize("samples", [0, 1, 28 * 16000, 28 * 16000 + 1, 132 * 16000 + 7])
def test_windows_cover_every_sample_exactly_once(samples: int) -> None:
    rate = LocalSpeech.SAMPLE_RATE
    pcm = np.zeros(samples, dtype="<f4")
    pcm[::rate] = 1e-8
    audio = AudioSource(BytesIO(pcm.tobytes()))
    chunks = audio.chunks()
    if not samples:
        assert chunks == ()
        return
    assert chunks[0].start == 0
    assert chunks[-1].end == samples
    assert all(left.end == right.start for left, right in pairwise(chunks))
    assert all(0 < chunk.end - chunk.start <= 28 * rate for chunk in chunks)
    if len(chunks) > 1:
        assert chunks[-1].end - chunks[-1].start >= LocalSpeech.CHUNK_MIN_TAIL_SECONDS * rate
    assert np.array_equal(np.concatenate([audio.read(c.start, c.end) for c in chunks]), pcm)


def test_long_audio_splits_at_quiet_window_without_losing_samples() -> None:
    rate = LocalSpeech.SAMPLE_RATE
    window = LocalSpeech.ENERGY_SAMPLES
    quiet_start = 25 * rate
    pcm = np.ones(35 * rate, dtype="<f4")
    pcm[quiet_start : quiet_start + window] = 0
    audio = AudioSource(BytesIO(pcm.tobytes()))

    cut = quiet_start + window // 2
    assert audio.chunks() == (AudioChunk(0, cut), AudioChunk(cut, pcm.size))
