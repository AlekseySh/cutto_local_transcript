import json
import os
import subprocess
import sys
import sysconfig
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NotRequired, TypedDict, cast

import pytest
from jsonschema import validate
from referencing.jsonschema import DRAFT202012, EMPTY_REGISTRY

from cutto_local_transcript.audio import decoded_audio
from cutto_local_transcript.const import LocalSpeech
from cutto_local_transcript.identity import DISTRIBUTION, ProviderInfo

PROTOCOL = Path(__file__).resolve().parents[1] / "docs" / "transcription"
SMOKE_AUDIO = os.environ.get("CUTTO_SMOKE_AUDIO")


class _Interval(TypedDict):
    start_sec: float
    end_sec: float


class _SmokeTranscript(TypedDict):
    provider: ProviderInfo
    language: str
    words: list[_Interval]
    sound_events: NotRequired[list[_Interval]]


def _entrypoint() -> Path:
    name = "cutto-transcribe.exe" if sys.platform == "win32" else "cutto-transcribe"
    return Path(sysconfig.get_path("scripts")) / name


def _schema(filename: str) -> dict[str, object]:
    return cast("dict[str, object]", json.loads((PROTOCOL / filename).read_bytes()))


def _run_cli(
    command: str, *arguments: str | Path, model_root: Path | None = None, timeout: int = 10
) -> subprocess.CompletedProcess[str]:
    environment = os.environ.copy()
    if model_root is not None:
        environment["CUTTO_LOCAL_MODELS"] = str(model_root)
    return subprocess.run(  # noqa: S603 - installed CLI with a fixed command
        (_entrypoint(), command, *arguments),
        env=environment,
        capture_output=True,
        encoding="utf-8",
        timeout=timeout,
        check=False,
    )


def test_installed_info_matches_v1_and_is_independent_of_model_location(tmp_path: Path) -> None:
    first = _run_cli("info", model_root=tmp_path / "missing models")
    second = _run_cli("info", model_root=tmp_path / "другая папка")
    assert first.returncode == second.returncode == 0
    assert first.stderr == second.stderr == ""
    info = cast("ProviderInfo", json.loads(first.stdout))
    validate(info, _schema("info.schema.json"))
    assert info["module_version"] == version(DISTRIBUTION)
    assert info == json.loads(second.stdout)


@pytest.mark.parametrize("command", ["info", "cutto-config"])
def test_identity_commands_do_not_import_compute_runtime(
    command: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for module in ("numpy", "onnxruntime", "tokenizers", "transformers"):
        _ = (tmp_path / f"{module}.py").write_text(
            f"raise AssertionError('identity command imported {module}')\n", encoding="utf-8"
        )
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))

    result = _run_cli(command)

    assert result.returncode == 0, result.stderr


def test_installed_doctor_uses_stderr_and_fails_for_missing_models(tmp_path: Path) -> None:
    root = tmp_path / "missing models"
    result = _run_cli("doctor", model_root=root)
    assert result.returncode == 1
    assert result.stdout == ""
    assert "model bundle" in result.stderr
    assert str(root) in result.stderr


@pytest.mark.parametrize("command", ["doctor", "transcribe"])
def test_cli_configures_offline_runtime_before_onnx_import(
    command: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ = (tmp_path / "onnxruntime.py").write_text(
        """import os

assert os.environ["ORT_DISABLE_TELEMETRY"] == "1"
assert os.environ["HF_HUB_OFFLINE"] == "1"
assert os.environ["HF_HUB_DISABLE_TELEMETRY"] == "1"
raise ImportError("offline settings were applied before ONNX Runtime import")
""",
        encoding="utf-8",
    )
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    for name in ("ORT_DISABLE_TELEMETRY", "HF_HUB_OFFLINE", "HF_HUB_DISABLE_TELEMETRY"):
        monkeypatch.setenv(name, "0")

    arguments: tuple[str | Path, ...] = ()
    if command == "transcribe":
        source = tmp_path / "input.flac"
        source.touch()
        arguments = ("--input", source, "--output", tmp_path / "output.json")

    result = _run_cli(command, *arguments, model_root=tmp_path / "missing models")

    assert result.returncode == 1
    assert "offline settings were applied before ONNX Runtime import" in result.stderr


@pytest.mark.parametrize("setting", [None, "0", "1"])
def test_progress_is_opt_in_and_precedes_compute_imports(
    setting: str | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("CUTTO_TRANSCRIPTION_PROGRESS", raising=False)
    if setting is not None:
        monkeypatch.setenv("CUTTO_TRANSCRIPTION_PROGRESS", setting)
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    _ = (tmp_path / "numpy.py").write_text(
        'raise ImportError("transcription imported NumPy")\n', encoding="utf-8"
    )
    source = tmp_path / "input.flac"
    source.touch()

    result = _run_cli("transcribe", "--input", source, "--output", tmp_path / "output.json")

    assert result.returncode == 1
    assert not result.stdout
    *events, diagnostic = result.stderr.splitlines()
    expected = [{"phase": "preparing"}] if setting == "1" else []
    assert [json.loads(event) for event in events] == expected
    assert diagnostic == "cutto-transcribe transcribe: transcription imported NumPy"


def test_progress_uses_utf8_even_with_a_different_stderr_encoding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PYTHONIOENCODING", "utf-16le")
    monkeypatch.setenv("CUTTO_TRANSCRIPTION_PROGRESS", "1")

    result = subprocess.run(  # noqa: S603 - installed CLI with a fixed command
        (
            _entrypoint(),
            "transcribe",
            "--input",
            tmp_path / "missing.flac",
            "--output",
            tmp_path / "output.json",
        ),
        capture_output=True,
        timeout=10,
        check=False,
    )

    assert result.returncode == 1
    assert not result.stdout
    first_line, newline, _ = result.stderr.partition(b"\n")
    assert newline == b"\n"
    assert json.loads(first_line.decode("utf-8")) == {"phase": "preparing"}


def test_failed_transcription_preserves_existing_output(tmp_path: Path) -> None:
    source = tmp_path / "запись пробел.flac"
    output = tmp_path / "расшифровка.json"
    _ = source.touch()
    _ = output.write_text("previous output", encoding="utf-8")
    root = tmp_path / "missing models"

    result = _run_cli("transcribe", "--input", source, "--output", output, model_root=root)

    assert result.returncode == 1
    assert result.stdout == ""
    assert "cutto-transcribe transcribe:" in result.stderr
    assert root.name in result.stderr
    assert output.read_text(encoding="utf-8") == "previous output"
    assert set(tmp_path.iterdir()) == {source, output}


def test_installed_cutto_config_prints_selection_without_models_or_writes(tmp_path: Path) -> None:
    model_root = tmp_path / "missing models"
    info = _run_cli("info", model_root=model_root)
    result = _run_cli("cutto-config", model_root=model_root)
    assert info.returncode == result.returncode == 0
    assert result.stderr == ""
    expected = cast("dict[str, object]", json.loads(info.stdout))
    del expected["module_version"]
    assert json.loads(result.stdout) == {
        **expected,
        "provider": "external",
        "executable": str(_entrypoint()),
    }
    assert not list(tmp_path.iterdir())


@pytest.mark.skipif(SMOKE_AUDIO is None, reason="run make smoke with a speech FLAC")
def test_installed_transcription_smoke() -> None:
    assert SMOKE_AUDIO, "Set AUDIO to a mono 16 kHz FLAC with speech"
    source = Path(SMOKE_AUDIO).resolve(strict=True)
    language = os.environ["CUTTO_SMOKE_LANGUAGE"]
    assert language in {"ru", "en"}, "Set LANGUAGE=ru or LANGUAGE=en"
    with decoded_audio(source) as audio:
        duration = audio.samples / LocalSpeech.SAMPLE_RATE

    doctor = _run_cli("doctor", timeout=120)
    assert doctor.returncode == 0, doctor.stderr
    assert not doctor.stdout
    info = _run_cli("info")
    assert info.returncode == 0, info.stderr
    provider = cast("ProviderInfo", json.loads(info.stdout))
    info_schema = _schema("info.schema.json")
    validate(provider, info_schema)

    with TemporaryDirectory(prefix="cutto-smoke-") as directory:
        output = Path(directory) / "результат smoke.json"
        result = _run_cli("transcribe", "--input", source, "--output", output, timeout=3600)
        assert result.returncode == 0, result.stderr
        assert not result.stdout
        transcript = cast("_SmokeTranscript", json.loads(output.read_bytes()))
    registry = EMPTY_REGISTRY.with_resource(
        "info.schema.json", DRAFT202012.create_resource(info_schema)
    )
    validate(transcript, _schema("transcript.schema.json"), registry=registry)
    assert transcript["provider"] == provider
    assert transcript["language"] == language
    assert transcript["words"], "The speech fixture yielded an empty transcript"
    for intervals in (transcript["words"], transcript.get("sound_events", [])):
        previous_start = 0.0
        for interval in intervals:
            start, end = interval["start_sec"], interval["end_sec"]
            assert previous_start <= start < end <= duration
            previous_start = start
