from io import BytesIO
from typing import cast

import numpy as np
from numpy.typing import NDArray

from cutto_local_transcript.audio import AudioSource, SpeechChunk
from cutto_local_transcript.const import LocalSpeech


def test_vad_padding_stays_inside_partial_last_pcm_block() -> None:
    block_size = LocalSpeech.VAD_BLOCK
    speech_start = 11 * block_size
    tail = 100
    pcm = np.zeros(speech_start + tail, dtype="<f4")
    pcm[speech_start:] = 1
    audio = AudioSource(BytesIO(pcm.tobytes()))

    def vad(block: NDArray[np.float32]) -> np.float32:
        assert block.size == block_size
        return cast("np.float32", block[0])

    assert np.array_equal(audio.read(speech_start - 1, speech_start + 1), [0, 1])
    assert audio.speech_chunks(vad) == (
        SpeechChunk(((speech_start - LocalSpeech.VAD_PADDING, pcm.size),)),
    )


def test_long_speech_splits_at_quiet_window_without_losing_samples() -> None:
    rate = LocalSpeech.SAMPLE_RATE
    window = LocalSpeech.ENERGY_SAMPLES
    quiet_start = 25 * rate
    pcm = np.ones(35 * rate, dtype="<f4")
    pcm[quiet_start : quiet_start + window] = 0
    audio = AudioSource(BytesIO(pcm.tobytes()))

    cut = quiet_start + window // 2
    assert audio.speech_chunks(lambda _: np.float32(1)) == (
        SpeechChunk(((0, cut),)),
        SpeechChunk(((cut, pcm.size),)),
    )


def test_whisper_context_retains_padded_speech_regions_separated_by_silence() -> None:
    block = LocalSpeech.VAD_BLOCK
    padding = LocalSpeech.VAD_PADDING
    pcm = np.zeros(120 * block, dtype="<f4")
    pcm[20 * block : 40 * block] = 1
    pcm[80 * block : 100 * block] = 1
    audio = AudioSource(BytesIO(pcm.tobytes()))

    assert audio.speech_chunks(lambda samples: cast("np.float32", samples[0])) == (
        SpeechChunk(
            (
                (20 * block - padding, 40 * block + padding),
                (80 * block - padding, 100 * block + padding),
            )
        ),
    )
