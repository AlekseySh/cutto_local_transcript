import hashlib
import json
import os
from pathlib import Path
from typing import TypedDict, cast

DATA = Path(__file__).with_name("data")
NATIVE_DATA = DATA / "native_alignment"
MODELS_ENV = "CUTTO_LOCAL_MODELS"


class ModelFile(TypedDict):
    path: str
    sha256: str
    size_bytes: int
    url: str


class ModelManifest(TypedDict):
    bundle_id: str
    revision: str
    files: list[ModelFile]


class _NativeTarget(TypedDict):
    path: str
    sha256: str


class NativeManifest(TypedDict):
    source_archive_sha256: str
    targets: dict[str, _NativeTarget]


def model_manifest() -> ModelManifest:
    return cast(
        "ModelManifest",
        json.loads((DATA / "local-speech-manifest.json").read_text(encoding="utf-8")),
    )


def native_manifest() -> NativeManifest:
    return cast(
        "NativeManifest", json.loads((NATIVE_DATA / "manifest.json").read_text(encoding="utf-8"))
    )


def model_root() -> Path:
    match os.environ.get(MODELS_ENV):
        case str(configured) if configured:
            return Path(configured).expanduser()
        case _:
            return (
                Path.home()
                / ".local/share/cutto-local-transcript/models"
                / model_manifest()["bundle_id"]
            )


def verify_sha256(path: Path, expected: str) -> None:
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    match actual == expected:
        case True:
            return
        case False:
            message = f"SHA-256 mismatch for {path} (expected {expected}, found {actual})"
            raise ValueError(message)


def verify_model_file(path: Path, item: ModelFile) -> None:
    size = path.stat().st_size
    match size == item["size_bytes"]:
        case True:
            verify_sha256(path, item["sha256"])
        case False:
            message = (
                f"Incorrect file size for {path} (expected {item['size_bytes']}, found {size})"
            )
            raise ValueError(message)


def verify_model_bundle(root: Path | None = None) -> None:
    root = model_root() if root is None else root
    for item in model_manifest()["files"]:
        verify_model_file(root / item["path"], item)
