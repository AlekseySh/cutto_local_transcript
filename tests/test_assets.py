import hashlib
import platform
import sys
import tarfile
from pathlib import Path

import numpy as np
import pytest

from cutto_local_transcript import assets, download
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
                "url": "https://example.com/model.onnx",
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


@pytest.mark.parametrize("bad_download", [b"short", b"wrong data"])
def test_download_installs_only_verified_files(
    bad_download: bytes, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = b"model data"
    root = tmp_path / "models"
    source = tmp_path / "download.onnx"
    installed = root / "nested" / "model.onnx"
    installed.parent.mkdir(parents=True)
    _ = installed.write_bytes(b"original")
    manifest: assets.ModelManifest = {
        "bundle_id": "test-bundle",
        "revision": "test-revision",
        "files": [
            {
                "path": "nested/model.onnx",
                "size_bytes": len(model),
                "sha256": hashlib.sha256(model).hexdigest(),
                "url": source.as_uri(),
            }
        ],
    }
    monkeypatch.setattr(download, "model_manifest", lambda: manifest)
    monkeypatch.setenv(assets.MODELS_ENV, str(root))
    _ = source.write_bytes(bad_download)

    assert download.download_models() == 1
    assert installed.read_bytes() == b"original"
    assert set(installed.parent.iterdir()) == {installed}

    _ = source.write_bytes(model)
    assert download.download_models() == 0
    assert installed.read_bytes() == model

    source.unlink()
    assert download.download_models() == 0
    assert installed.read_bytes() == model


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


@pytest.mark.skipif(
    (sys.platform, platform.machine().lower()) not in {("darwin", "arm64"), ("win32", "amd64")},
    reason="native alignment ships for macOS ARM64 and Windows x64",
)
def test_native_loader_runs_the_packaged_helper() -> None:
    load_native_alignment().smoke_test()


@pytest.mark.skipif(
    (sys.platform, platform.machine().lower()) not in {("darwin", "arm64"), ("win32", "amd64")},
    reason="native alignment ships for macOS ARM64 and Windows x64",
)
@pytest.mark.parametrize(
    "frame_shift",
    [0, 1, None],
    ids=["constant-frames", "shifted-constant-frames", "unrelated-frame"],
)
def test_native_alignment_rejects_segments_without_lexical_evidence(
    frame_shift: int | None,
) -> None:
    native = load_native_alignment()
    dictionary = {"[pad]": 0, "|": 1, "a": 2, "b": 3, "c": 4}
    if frame_shift is not None:
        base = np.array([1, 0, 0, 0, 0], dtype=np.float32)
        shifts = np.arange(100, dtype=np.float32).reshape(-1, 1) * frame_shift
        logits = np.add(base, shifts)
    else:
        logits = np.full((20, 5), -100, dtype=np.float32)
        logits[:, 0] = 50
        logits[4, 4] = 60

    with pytest.raises(ValueError, match="found no acoustic evidence"):
        _ = native.align("a b", logits, "en", dictionary, 0.0, 1.0)


@pytest.mark.skipif(
    (sys.platform, platform.machine().lower()) not in {("darwin", "arm64"), ("win32", "amd64")},
    reason="native alignment ships for macOS ARM64 and Windows x64",
)
def test_native_alignment_keeps_individual_weak_words() -> None:
    native = load_native_alignment()
    dictionary = {"[pad]": 0, "|": 1, "a": 2, "b": 3}
    logits = np.full((20, 4), -100, dtype=np.float32)
    logits[:, 0] = 50
    logits[4, 2] = 49
    first, second = native.align("a b", logits, "en", dictionary, 0.0, 1.0)
    assert first["word"] == "a"
    assert first.get("score", 0) > 0
    assert second["word"] == "b"
    assert second.get("score") == 0
