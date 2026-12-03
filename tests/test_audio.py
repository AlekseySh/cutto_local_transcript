from pathlib import Path
from typing import cast

import numpy as np
from numpy.typing import NDArray

from cutto_local_transcript.audio import AudioSource
from cutto_local_transcript.const import LocalSpeech


def test_vad_padding_stays_inside_partial_last_pcm_block(tmp_path: Path) -> None:
    block_size = LocalSpeech.VAD_BLOCK
    speech_start = 11 * block_size
    tail = 100
    pcm = np.zeros(speech_start + tail, dtype="<f4")
    pcm[speech_start:] = 1
    path = tmp_path / "synthetic.f32"
    _ = path.write_bytes(pcm.tobytes())

    def vad(block: NDArray[np.float32]) -> np.float32:
        assert block.size == block_size
        return cast("np.float32", block[0])

    assert AudioSource(path).speech_chunks(vad) == (
        (speech_start - LocalSpeech.VAD_PADDING, pcm.size),
    )


def test_long_speech_splits_at_quiet_window_without_losing_samples(tmp_path: Path) -> None:
    rate = LocalSpeech.SAMPLE_RATE
    window = LocalSpeech.ENERGY_SAMPLES
    quiet_start = 25 * rate
    pcm = np.ones(35 * rate, dtype="<f4")
    pcm[quiet_start : quiet_start + window] = 0
    path = tmp_path / "synthetic.f32"
    _ = path.write_bytes(pcm.tobytes())

    cut = quiet_start + window // 2
    assert AudioSource(path).speech_chunks(lambda _: np.float32(1)) == (
        (0, cut),
        (cut, pcm.size),
    )
