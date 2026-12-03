import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tarfile
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import cast


class NativeAlignmentTarget(StrEnum):
    MAC_ARM64 = "darwin-arm64"
    WINDOWS_X64 = "win32-amd64"


ASSETS = Path("src/cutto_local_transcript/data/native_alignment")
BUILD_WORKERS = "4"


def _verify(path: Path, expected: str) -> None:
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    match digest == expected:
        case False:
            message = f"Native alignment source SHA256 mismatch: {path} ({digest})"
            raise ValueError(message)
        case True:
            pass


@dataclass(frozen=True)
class BuildOptions:
    archives: Path
    build_directory: Path
    cmake: Path
    pybind11_directory: Path
    output_directory: Path
    target: NativeAlignmentTarget
    cmake_arguments: list[str]


def rebuild(options: BuildOptions) -> None:
    assets = ASSETS.resolve()
    manifest = cast(
        "dict[str, object]", json.loads((assets / "manifest.json").read_text(encoding="utf-8"))
    )
    source_archive = assets / "source.tar.gz"
    _verify(source_archive, cast("str", manifest["source_archive_sha256"]))
    source = options.build_directory.resolve() / "source"
    with tarfile.open(source_archive) as archive:
        archive.extractall(source, filter="data")
    dependencies = cast("dict[str, dict[str, str]]", manifest["dependencies"])
    arguments: list[str] = []
    for name, dependency in dependencies.items():
        path = options.archives / f"{name}.tar.gz"
        _verify(path, dependency["sha256"])
        destination = options.build_directory.resolve() / "dependencies" / name
        with tarfile.open(path) as archive:
            root = Path(archive.getmembers()[0].name).parts[0]
            archive.extractall(destination, filter="data")
        arguments.append(f"-DFETCHCONTENT_SOURCE_DIR_{name.upper()}={destination / root}")
    build = options.build_directory.resolve() / "build"
    command = (
        str(options.cmake),
        "-S",
        str(source),
        "-B",
        str(build),
        "-DCMAKE_BUILD_TYPE=Release",
        "-DWHISPERX_CORE_AUDIO=OFF",
        "-DWHISPERX_BUILD_SERVER=OFF",
        "-DWHISPERX_CORE_TESTS=OFF",
        "-DWHISPERX_CORE_SANITIZE=OFF",
        "-DPYBIND11_FINDPYTHON=ON",
        f"-DPython_EXECUTABLE={sys.executable}",
        f"-Dpybind11_DIR={options.pybind11_directory}",
        *arguments,
        *options.cmake_arguments,
    )
    _ = subprocess.run(command, check=True)  # noqa: S603 - explicit developer build inputs.
    _ = subprocess.run(  # noqa: S603 - fixed target in the verified source tree.
        (
            str(options.cmake),
            "--build",
            str(build),
            "--target",
            "whisperx_core",
            "-j",
            BUILD_WORKERS,
        ),
        check=True,
    )
    suffix = {NativeAlignmentTarget.MAC_ARM64: "so", NativeAlignmentTarget.WINDOWS_X64: "pyd"}[
        options.target
    ]
    binary = next(build.glob(f"**/whisperx_core*.{suffix}"))
    output = options.output_directory / options.target / f"whisperx_core.{suffix}"
    output.parent.mkdir(parents=True, exist_ok=True)
    _ = shutil.copyfile(binary, output)
    with output.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    _ = sys.stdout.write(f"{output}\nSHA-256 {digest}\n")


def _parse_args() -> BuildOptions:
    parser = argparse.ArgumentParser(description="Rebuild the pinned CPython 3.13 alignment helper")
    _ = parser.add_argument("--archives", type=Path, required=True)
    _ = parser.add_argument("--build-directory", type=Path, required=True)
    _ = parser.add_argument("--output-directory", type=Path, required=True)
    _ = parser.add_argument("--cmake", type=Path, required=True)
    _ = parser.add_argument("--pybind11-directory", type=Path, required=True)
    _ = parser.add_argument(
        "--target", type=NativeAlignmentTarget, choices=tuple(NativeAlignmentTarget), required=True
    )
    _ = parser.add_argument("--cmake-argument", action="append", default=[])
    arguments = parser.parse_args()
    return BuildOptions(
        cast("Path", arguments.archives),
        cast("Path", arguments.build_directory),
        cast("Path", arguments.cmake),
        cast("Path", arguments.pybind11_directory),
        cast("Path", arguments.output_directory),
        cast("NativeAlignmentTarget", arguments.target),
        cast("list[str]", arguments.cmake_argument),
    )


if __name__ == "__main__":
    rebuild(_parse_args())
