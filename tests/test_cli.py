import json
import os
import subprocess
import sys
import sysconfig
from importlib.metadata import version
from pathlib import Path
from typing import cast

from jsonschema import validate

from cutto_local_transcript.identity import DISTRIBUTION, ProviderInfo

PROTOCOL = Path(__file__).resolve().parents[1] / "docs" / "transcription"


def _run_cli(
    command: str, model_root: Path, *arguments: str | Path
) -> subprocess.CompletedProcess[str]:
    name = "cutto-transcribe.exe" if sys.platform == "win32" else "cutto-transcribe"
    entrypoint = Path(sysconfig.get_path("scripts")) / name
    return subprocess.run(  # noqa: S603 - installed CLI with a fixed command
        (entrypoint, command, *arguments),
        env={**os.environ, "CUTTO_LOCAL_MODELS": str(model_root)},
        capture_output=True,
        encoding="utf-8",
        timeout=10,
        check=False,
    )


def test_installed_info_matches_v1_and_is_independent_of_model_location(tmp_path: Path) -> None:
    first = _run_cli("info", tmp_path / "missing models")
    second = _run_cli("info", tmp_path / "другая папка")
    assert first.returncode == second.returncode == 0
    assert first.stderr == second.stderr == ""
    schema = cast("dict[str, object]", json.loads((PROTOCOL / "info.schema.json").read_bytes()))
    info = cast("ProviderInfo", json.loads(first.stdout))
    validate(info, schema)
    assert info["module_version"] == version(DISTRIBUTION)
    assert info == json.loads(second.stdout)


def test_installed_doctor_uses_stderr_and_fails_for_missing_models(tmp_path: Path) -> None:
    root = tmp_path / "missing models"
    result = _run_cli("doctor", root)
    assert result.returncode == 1
    assert result.stdout == ""
    assert "model bundle" in result.stderr
    assert str(root) in result.stderr


def test_failed_transcription_preserves_existing_output(tmp_path: Path) -> None:
    source = tmp_path / "запись пробел.flac"
    output = tmp_path / "расшифровка.json"
    _ = source.touch()
    _ = output.write_text("previous output", encoding="utf-8")
    root = tmp_path / "missing models"

    result = _run_cli("transcribe", root, "--input", source, "--output", output)

    assert result.returncode == 1
    assert result.stdout == ""
    assert "cutto-transcribe transcribe:" in result.stderr
    assert root.name in result.stderr
    assert output.read_text(encoding="utf-8") == "previous output"
    assert set(tmp_path.iterdir()) == {source, output}
