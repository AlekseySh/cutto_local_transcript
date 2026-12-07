import ast
import re
import sys
import tomllib
from pathlib import Path
from typing import cast

from packaging.requirements import Requirement

_ROOT = Path(__file__).resolve().parents[1]
_PACKAGE = "cutto_local_transcript"
_PUBLIC_RUNTIME = frozenset({"numpy", "onnxruntime"})
_CUTTO_CONFIG_PARTS = frozenset({".cutto", "transcription-provider.json"})


def test_package_declares_only_public_runtime_dependencies() -> None:
    config = cast(
        "dict[str, dict[str, object]]",
        tomllib.loads((_ROOT / "pyproject.toml").read_text(encoding="utf-8")),
    )
    requirements = [
        Requirement(value) for value in cast("list[str]", config["project"]["dependencies"])
    ]
    assert {requirement.name for requirement in requirements} == _PUBLIC_RUNTIME
    assert all(requirement.url is None and not requirement.extras for requirement in requirements)
    assert not config["project"].get("optional-dependencies")

    lock = tomllib.loads((_ROOT / "uv.lock").read_text(encoding="utf-8"))
    locked_packages = cast("list[dict[str, object]]", lock["package"])
    assert {"tokenizers", "transformers"}.isdisjoint(package["name"] for package in locked_packages)
    for package in locked_packages:
        expected_source = (
            {"editable": "."}
            if package["name"] == "cutto-local-transcript"
            else {"registry": "https://pypi.org/simple"}
        )
        assert package["source"] == expected_source


def test_package_imports_only_the_standalone_runtime_and_uses_no_cutto_config() -> None:
    permitted = sys.stdlib_module_names | _PUBLIC_RUNTIME | {_PACKAGE}
    for path in (_ROOT / "src" / _PACKAGE).rglob("*.py"):
        imports: set[str] = set()
        for node in ast.walk(ast.parse(path.read_bytes())):
            match node:
                case ast.Import(names=names):
                    imports.update(name.name.partition(".")[0] for name in names)
                case ast.ImportFrom(module=str(module), level=0):
                    imports.add(module.partition(".")[0])
                case ast.Constant(value=str(value)):
                    assert _CUTTO_CONFIG_PARTS.isdisjoint(re.split(r"[/\\]", value)), path
                case _:
                    pass
        assert imports <= permitted, (path, imports - permitted)
