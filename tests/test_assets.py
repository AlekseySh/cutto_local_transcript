import hashlib
import platform
import sys
import tarfile
from pathlib import Path

import pytest

from cutto_local_transcript import assets
from cutto_local_transcript.native import load_native_alignment


def test_pinned_bundle_detects_missing_and_corrupted_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = b"test model"
    manifest: assets.ModelManifest = {
        "bundle_id": "test-bundle",
        "revision": "test-revision",
        "files": [
            {
                "path": "model.onnx",
                "size_bytes": len(model),
                "sha256": hashlib.sha256(model).hexdigest(),
            }
        ],
    }
    monkeypatch.setattr(assets, "model_manifest", lambda: manifest)
    monkeypatch.setenv(assets.MODELS_ENV, str(tmp_path))
    path = tmp_path / "model.onnx"
    with pytest.raises(FileNotFoundError, match=r"model\.onnx"):
        assets.verify_model_bundle()
    _ = path.write_bytes(b"wrong size for model")
    with pytest.raises(ValueError, match="Incorrect file size"):
        assets.verify_model_bundle()
    _ = path.write_bytes(b"x" * len(model))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        assets.verify_model_bundle()
    _ = path.write_bytes(model)
    assets.verify_model_bundle()


def test_shipped_assets_match_pinned_hashes_and_include_notices() -> None:
    native = assets.native_manifest()
    assert set(native["targets"]) == {"darwin-arm64", "win32-amd64"}
    for entry in native["targets"].values():
        assets.verify_sha256(assets.NATIVE_DATA / entry["path"], entry["sha256"])
    source = assets.NATIVE_DATA / "source.tar.gz"
    assets.verify_sha256(source, native["source_archive_sha256"])
    with tarfile.open(source) as archive:
        assert {
            "adapters/py/whisperx_core.cpp",
            "core/text/data/nonbreaking_prefixes/nonbreaking_prefix.en",
            "core/text/data/nonbreaking_prefixes/nonbreaking_prefix.ru",
            "LICENSE",
        } <= set(archive.getnames())
    assert (assets.NATIVE_DATA / "notices" / "LGPL-2.1.txt").is_file()
    assets.verify_silero()
    assert assets.silero_path().with_name("LICENSE").is_file()


@pytest.mark.skipif(
    (sys.platform, platform.machine().lower()) not in {("darwin", "arm64"), ("win32", "amd64")},
    reason="native alignment ships for macOS ARM64 and Windows x64",
)
def test_native_loader_runs_the_packaged_helper() -> None:
    load_native_alignment().smoke_test()
