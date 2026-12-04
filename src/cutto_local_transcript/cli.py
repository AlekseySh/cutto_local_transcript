from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING, cast

from cutto_local_transcript.doctor import run_doctor
from cutto_local_transcript.identity import provider_info
from cutto_local_transcript.runtime import configure_compute

if TYPE_CHECKING:
    from cutto_local_transcript.transcriber import Progress, ProgressEvent


def _emit_progress(event: ProgressEvent) -> None:
    _ = sys.stderr.buffer.write(f"{json.dumps(event)}\n".encode())
    _ = sys.stderr.buffer.flush()


def _transcribe_file(input_path: Path, output_path: Path, progress: Progress | None) -> None:
    source = input_path.resolve(strict=True)
    output = output_path.absolute()
    match source == output.resolve():
        case True:
            message = "The transcript output path must differ from the audio input."
            raise ValueError(message)
        case False:
            pass

    threads = configure_compute()
    from cutto_local_transcript.transcriber import transcribe  # noqa: PLC0415 - keep info cheap

    temporary = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", dir=output.parent, delete=False
        ) as stream:
            temporary = Path(stream.name)
            transcript = transcribe(source, threads=threads, progress=progress)
            json.dump(transcript, stream, ensure_ascii=False, allow_nan=False)
            _ = stream.write("\n")
        _ = temporary.replace(output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _run_transcribe(input_path: Path, output_path: Path) -> int:
    progress = _emit_progress if os.environ.get("CUTTO_TRANSCRIPTION_PROGRESS") == "1" else None
    try:
        if progress is not None:
            progress({"phase": "preparing"})
        _transcribe_file(input_path, output_path, progress)
    except Exception as error:  # noqa: BLE001 - CLI boundary for native and external tool failures
        _ = sys.stderr.write(f"cutto-transcribe transcribe: {error}\n")
        return 1
    return 0


def _cutto_config() -> dict[str, str | int]:
    executable = Path(sys.argv[0]).absolute()
    if sys.platform == "win32":
        executable = executable.with_suffix(".exe")
    info = provider_info()
    return {
        "provider": "external",
        "executable": str(executable),
        "protocol_version": info["protocol_version"],
        "module_id": info["module_id"],
        "model_id": info["model_id"],
        "cache_identity": info["cache_identity"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(prog="cutto-transcribe")
    commands = parser.add_subparsers(dest="command", required=True)
    _ = commands.add_parser("info", help="print the provider identity as JSON")
    _ = commands.add_parser("cutto-config", help="print CUTTO provider configuration as JSON")
    _ = commands.add_parser("doctor", help="check the offline runtime and model bundle")
    transcribe = commands.add_parser("transcribe", help="transcribe local audio offline")
    _ = transcribe.add_argument("--input", type=Path, required=True, help="mono 16 kHz FLAC file")
    _ = transcribe.add_argument("--output", type=Path, required=True, help="transcript JSON file")
    args = parser.parse_args()
    match cast("str", args.command):
        case "info":
            _ = sys.stdout.write(f"{json.dumps(provider_info())}\n")
            return 0
        case "cutto-config":
            _ = sys.stdout.write(f"{json.dumps(_cutto_config(), indent=2)}\n")
            return 0
        case "transcribe":
            return _run_transcribe(cast("Path", args.input), cast("Path", args.output))
        case _:
            return run_doctor()
