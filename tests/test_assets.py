import hashlib
import json
import platform
import sys
import tarfile
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from cutto_local_transcript import assets, doctor, download
from cutto_local_transcript.const import Whisper
from cutto_local_transcript.doctor import _check_model_bundle  # pyright: ignore[reportPrivateUsage]
from cutto_local_transcript.native import (
    has_lexical_frames,
    has_matching_ctc_word,
    load_native_alignment,
)


def test_alignment_languages_come_from_complete_valid_manifest_pairs() -> None:
    paths = (
        "alignment/fr/model.onnx",
        "alignment/fr/metadata.json",
        "alignment/pt-BR/model.onnx",
        "alignment/pt-BR/metadata.json",
        "alignment/en/model.onnx",
        "alignment/en/model.onnx",
        "alignment/en/metadata.json",
        "alignment/ru/model.onnx",
        "alignment/de/metadata.json",
        "alignment/zh_Hant/model.onnx",
        "alignment/zh_Hant/metadata.json",
        "alignment/ca/extra/model.onnx",
        "alignment/ca/extra/metadata.json",
    )
    manifest: assets.ModelManifest = {
        "bundle_id": "test-bundle",
        "revision": "test-revision",
        "files": [{"path": path, "size_bytes": 0, "sha256": "", "url": ""} for path in paths],
    }

    assert assets.alignment_languages(manifest) == ["en", "fr"]

    manifest["files"].clear()
    with pytest.raises(ValueError, match="no complete alignment models"):
        _ = assets.alignment_languages(manifest)


def test_doctor_requires_a_whisper_token_for_each_alignment_language(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tokenizer = tmp_path / "whisper" / "tokenizer.json"
    tokenizer.parent.mkdir()
    monkeypatch.setenv(assets.MODELS_ENV, str(tmp_path))
    monkeypatch.setattr(doctor, "verify_model_bundle", Mock(return_value=None))
    monkeypatch.setattr(doctor, "alignment_languages", Mock(return_value=["en", "fr"]))
    added = [
        {"id": 0, "content": Whisper.END_OF_TEXT, "special": True},
        {"id": 1, "content": "<|en|>", "special": True},
        {"id": 2, "content": "<|fr|>", "special": True},
    ]
    vocabulary: dict[str, int] = {}
    data = {"model": {"vocab": vocabulary}, "added_tokens": added}
    _ = tokenizer.write_text(json.dumps(data), encoding="utf-8")

    _check_model_bundle()

    _ = added.pop()
    _ = tokenizer.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="Whisper tokenizer has no language token for: fr"):
        _check_model_bundle()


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
def test_native_alignment_reports_segments_without_lexical_evidence(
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

    assert native.align("a b", logits, "en", dictionary, 0.0, 1.0) is None


@pytest.mark.skipif(
    (sys.platform, platform.machine().lower()) not in {("darwin", "arm64"), ("win32", "amd64")},
    reason="native alignment ships for macOS ARM64 and Windows x64",
)
def test_native_alignment_rejects_constant_nonblank_logits() -> None:
    native = load_native_alignment()
    logits = np.tile(np.array([0, 1], dtype=np.float32), (20, 1))
    with pytest.raises(ValueError, match="constant nonblank logits"):
        _ = native.align("a", logits, "en", {"[pad]": 0, "a": 1}, 0.0, 1.0)


@pytest.mark.skipif(
    (sys.platform, platform.machine().lower()) not in {("darwin", "arm64"), ("win32", "amd64")},
    reason="native alignment ships for macOS ARM64 and Windows x64",
)
def test_native_alignment_rejects_a_single_frame_for_a_long_recording() -> None:
    native = load_native_alignment()
    logits = np.array([[1, 0]], dtype=np.float32)
    with pytest.raises(ValueError, match="single acoustic frame"):
        _ = native.align("a", logits, "en", {"[pad]": 0, "a": 1}, 0.0, 10.0)


@pytest.mark.skipif(
    (sys.platform, platform.machine().lower()) not in {("darwin", "arm64"), ("win32", "amd64")},
    reason="native alignment ships for macOS ARM64 and Windows x64",
)
def test_native_alignment_retries_text_longer_than_supported_frames() -> None:
    native = load_native_alignment()
    dictionary = {"[pad]": 0, "h": 1, "e": 2, "l": 3, "o": 4}
    logits = np.array([[0, 10, 0, 0, 0], [10, 0, 0, 0, 0]], dtype=np.float32)
    bounds = (0.0, 0.05)
    assert has_lexical_frames(logits, dictionary, bounds, text="hello")
    assert native.align("hello", logits, "en", dictionary, *bounds) is None


def test_letter_support_does_not_require_a_fully_representable_word() -> None:
    dictionary = {"[pad]": 0, "a": 1, "c": 2, "o": 3, "v": 4, "i": 5, "d": 6}
    logits = np.full((5, len(dictionary)), -10, dtype=np.float32)
    logits[np.arange(len(logits)), [2, 3, 4, 5, 6]] = 10
    assert has_lexical_frames(logits, dictionary, (0.0, 0.12), text="a COVID19")
    assert not has_matching_ctc_word("a COVID19", logits, dictionary)


@pytest.mark.parametrize(
    ("phrase", "labels", "matched"),
    [
        pytest.param("a b", [2, 3], True, id="glued-words"),
        pytest.param("a b 42", [4, 0], False, id="unrelated-with-unrepresentable-word"),
        pytest.param("a b 42", [2, 1, 4], True, id="one-representable-word-matches"),
        pytest.param("42", [4, 0], True, id="no-representable-words"),
    ],
)
def test_lexical_corroboration_checks_representable_words(
    phrase: str, labels: list[int], *, matched: bool
) -> None:
    dictionary = {"[pad]": 0, "|": 1, "a": 2, "b": 3, "c": 4}
    logits = np.full((len(labels), len(dictionary)), -10, dtype=np.float32)
    logits[np.arange(len(labels)), labels] = 10
    assert has_matching_ctc_word(phrase, logits, dictionary) is matched


@pytest.mark.skipif(
    (sys.platform, platform.machine().lower()) not in {("darwin", "arm64"), ("win32", "amd64")},
    reason="native alignment ships for macOS ARM64 and Windows x64",
)
@pytest.mark.parametrize("bad_logit", [np.nan, np.inf])
def test_native_alignment_rejects_invalid_logits_for_a_single_word(bad_logit: float) -> None:
    native = load_native_alignment()
    logits = np.zeros((20, 2), dtype=np.float32)
    logits[6, 1] = bad_logit
    with pytest.raises(ValueError, match="invalid acoustic logits"):
        _ = native.align("a", logits, "en", {"[pad]": 0, "a": 1}, 0.0, 1.0)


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
    words = native.align("a b", logits, "en", dictionary, 0.0, 1.0)
    assert words is not None
    first, second = words
    assert first["word"] == "a"
    assert first.get("score", 0) > 0
    assert second["word"] == "b"
    assert second.get("score") == 0
