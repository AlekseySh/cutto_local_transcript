import os
import shutil
import sys
from pathlib import Path


def _search_path() -> str:
    locations = os.get_exec_path()
    match sys.platform:
        case "darwin":
            locations.extend(("/opt/homebrew/bin", "/usr/local/bin", "/opt/local/bin"))
        case "win32":
            local_app_data = Path(
                os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local"))
            )
            locations.append(str(local_app_data / "Microsoft" / "WinGet" / "Links"))
        case _:
            pass
    return os.pathsep.join(locations)


def _resolve(name: str) -> str:
    match shutil.which(name, path=_search_path()):
        case str(executable):
            return str(Path(executable).absolute())
        case None:
            message = f"{name} was not found. Install FFmpeg and add its bin directory to PATH."
            raise FileNotFoundError(message)


def resolve_ffmpeg() -> str:
    return _resolve("ffmpeg")


def resolve_ffprobe() -> str:
    return _resolve("ffprobe")


def configure_compute() -> int:
    # Configure the offline runtime before importing native libraries or Transformers.
    os.environ.update(
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
        TOKENIZERS_PARALLELISM="false",
        ORT_DISABLE_TELEMETRY="1",
        HF_HUB_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        TRANSFORMERS_VERBOSITY="error",
    )
    return max(1, 4 * (os.process_cpu_count() or 1) // 5)
