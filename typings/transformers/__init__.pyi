import numpy as np
from numpy.typing import NDArray

class _WhisperFeatures:
    input_features: NDArray[np.float32]

class WhisperFeatureExtractor:
    @classmethod
    def from_pretrained(
        cls, path: str, /, *, local_files_only: bool
    ) -> WhisperFeatureExtractor: ...
    def __call__(
        self, audio: NDArray[np.float32], /, *, sampling_rate: int, return_tensors: str
    ) -> _WhisperFeatures: ...
