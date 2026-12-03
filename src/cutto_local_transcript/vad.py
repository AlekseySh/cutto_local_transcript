from __future__ import annotations

from typing import TYPE_CHECKING, cast

import numpy as np

from cutto_local_transcript.assets import silero_path
from cutto_local_transcript.const import LocalSpeech
from cutto_local_transcript.onnx import load_session

if TYPE_CHECKING:
    from numpy.typing import NDArray

_CONTEXT_SAMPLES = 64
_STATE_SHAPE = (2, 1, 128)


class SileroVAD:
    def __init__(self) -> None:
        self.__session = load_session(silero_path(), threads=1)
        self.__state = np.zeros(_STATE_SHAPE, dtype=np.float32)
        self.__context = np.zeros((1, _CONTEXT_SAMPLES), dtype=np.float32)

    def __call__(self, audio: NDArray[np.float32]) -> np.float32:
        samples = np.concatenate((self.__context, audio.reshape(1, -1)), axis=1)
        probability, self.__state = cast(
            "list[NDArray[np.float32]]",
            self.__session.run(
                None,
                {
                    "input": samples,
                    "state": self.__state,
                    "sr": np.array(LocalSpeech.SAMPLE_RATE, dtype=np.int64),
                },
            ),
        )
        self.__context = samples[:, -_CONTEXT_SAMPLES:]
        return np.float32(probability.item())
