from __future__ import annotations

import importlib
import importlib.metadata
import subprocess
import sys
from typing import TYPE_CHECKING, Protocol, cast

from cutto_local_transcript.assets import (
    alignment_languages,
    model_manifest,
    model_root,
    verify_model_bundle,
)
from cutto_local_transcript.const import LocalSpeechFiles
from cutto_local_transcript.runtime import configure_compute, resolve_ffmpeg, resolve_ffprobe

if TYPE_CHECKING:
    from collections.abc import Callable

_TOOL_CHECK_TIMEOUT = 5
_CPU_PROVIDER = "CPUExecutionProvider"


class _OnnxRuntime(Protocol):
    def get_available_providers(self) -> list[str]: ...


def _check_python_runtime() -> None:
    module = importlib.import_module("onnxruntime")
    onnxruntime = cast("_OnnxRuntime", cast("object", module))

    for module in ("numpy", "tokenizers"):
        _ = importlib.import_module(module)
    # Transformers reports missing training backends from its top-level import.
    _ = importlib.metadata.version("transformers")
    match _CPU_PROVIDER in onnxruntime.get_available_providers():
        case True:
            return
        case False:
            message = "ONNX Runtime has no CPU execution provider."
            raise RuntimeError(message)


def _check_tool(executable: str) -> None:
    _ = subprocess.run(  # noqa: S603 - selected FFmpeg executable with a fixed diagnostic flag
        (executable, "-version"), check=True, capture_output=True, timeout=_TOOL_CHECK_TIMEOUT
    )


def _check_ffmpeg() -> None:
    _check_tool(resolve_ffmpeg())


def _check_ffprobe() -> None:
    _check_tool(resolve_ffprobe())


def _check_native() -> None:
    from cutto_local_transcript.native import load_native_alignment  # noqa: PLC0415 - configure first

    load_native_alignment().smoke_test()


def _check_model_bundle() -> None:
    from tokenizers import Tokenizer  # noqa: PLC0415 - configure first

    root = model_root()
    verify_model_bundle(root)
    tokenizer = Tokenizer.from_file(
        str(root / LocalSpeechFiles.WHISPER_DIRECTORY / LocalSpeechFiles.TOKENIZER)
    )
    vocabulary = tokenizer.get_vocab()
    missing = [
        language
        for language in alignment_languages(model_manifest())
        if f"<|{language}|>" not in vocabulary
    ]
    match missing:
        case []:
            return
        case _:
            message = f"Whisper tokenizer has no language token for: {', '.join(missing)}."
            raise ValueError(message)


def run_doctor() -> int:
    _ = configure_compute()
    checks: tuple[tuple[str, Callable[[], None]], ...] = (
        ("Python runtime", _check_python_runtime),
        ("ffmpeg", _check_ffmpeg),
        ("ffprobe", _check_ffprobe),
        ("native word alignment", _check_native),
        ("model bundle", _check_model_bundle),
    )
    failures = 0
    for name, check in checks:
        try:
            check()
        except (
            ImportError,
            OSError,
            RuntimeError,
            ValueError,
            subprocess.SubprocessError,
        ) as error:
            _ = sys.stderr.write(f"cutto-transcribe doctor: {name}: {error}\n")
            failures += 1
    if failures:
        return 1
    _ = sys.stderr.write("cutto-transcribe doctor: all checks passed\n")
    return 0
