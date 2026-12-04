from __future__ import annotations

import sys
from http.client import HTTPException
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, cast
from urllib.request import urlopen

from cutto_local_transcript.assets import model_manifest, model_root, verify_model_file

if TYPE_CHECKING:
    from typing import IO

    from cutto_local_transcript.assets import ModelFile

_DOWNLOAD_TIMEOUT_SECONDS = 60


def _install_model_file(path: Path, item: ModelFile) -> None:
    try:
        verify_model_file(path, item)
    except (FileNotFoundError, ValueError):
        pass
    else:
        return

    _ = sys.stderr.write(f"Downloading {item['path']}\n")
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as directory:
        temporary = Path(directory) / path.name
        with (
            cast(
                "IO[bytes]",
                urlopen(  # noqa: S310 - pinned URL, verified before installation
                    item["url"], timeout=_DOWNLOAD_TIMEOUT_SECONDS
                ),
            ) as response,
            temporary.open("wb") as stream,
        ):
            copyfileobj(response, stream)
        verify_model_file(temporary, item)
        _ = temporary.replace(path)


def download_models() -> int:
    root = model_root()
    for item in model_manifest()["files"]:
        try:
            _install_model_file(root / item["path"], item)
        except (OSError, ValueError, HTTPException) as error:
            _ = sys.stderr.write(f"cutto-transcribe download-models: {item['path']}: {error}\n")
            return 1
    _ = sys.stderr.write(f"cutto-transcribe download-models: verified bundle at {root}\n")
    return 0
