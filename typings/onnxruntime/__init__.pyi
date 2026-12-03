from collections.abc import Mapping

import numpy as np
from numpy.typing import NDArray

class SessionOptions:
    inter_op_num_threads: int
    intra_op_num_threads: int
    def add_session_config_entry(self, key: str, value: str, /) -> None: ...

class InferenceSession:
    def __init__(
        self, path_or_bytes: str, *, sess_options: SessionOptions, providers: list[str]
    ) -> None: ...
    def run(
        self, output_names: list[str] | None, input_feed: Mapping[str, NDArray[np.generic]]
    ) -> list[object]: ...
