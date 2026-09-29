"""Layering: core never imports sports (CLAUDE.md), and every module imports cleanly."""

import ast
import importlib
import pkgutil
from collections.abc import Iterator

import pytest

from core.config import PROJECT_ROOT

# Each layer may import only from itself and the layers before it.
LAYERS = ("core", "sports", "pipelines")


def imported_modules(source: str) -> Iterator[str]:
    """Absolute module names imported by `source`, including importlib.import_module("...")."""
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            yield node.module
        elif isinstance(node, ast.Call) and _is_dynamic_import(node.func) and node.args:
            first = node.args[0]
            if isinstance(first, ast.Constant) and isinstance(first.value, str):
                yield first.value


def _is_dynamic_import(func: ast.expr) -> bool:
    name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
    return name in {"import_module", "__import__"}


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("import sports.nhl", ["sports.nhl"]),
        ("from sports.base import SportAdapter", ["sports.base"]),
        ("import importlib\nimportlib.import_module('sports.nhl')", ["importlib", "sports.nhl"]),
        ("from . import db", []),
    ],
)
def test_import_scanner(source: str, expected: list[str]) -> None:
    assert list(imported_modules(source)) == expected


def test_layers_only_import_downward() -> None:
    violations = []
    for rank, layer in enumerate(LAYERS):
        higher = set(LAYERS[rank + 1 :])
        for path in sorted((PROJECT_ROOT / layer).rglob("*.py")):
            for module in imported_modules(path.read_text(encoding="utf-8")):
                if module.split(".")[0] in higher:
                    violations.append(f"{path.relative_to(PROJECT_ROOT)} imports {module}")
    assert violations == []


def all_modules() -> list[str]:
    names = []
    for package_name in LAYERS:
        package = importlib.import_module(package_name)
        names.append(package_name)
        names += [info.name for info in pkgutil.walk_packages(package.__path__, f"{package_name}.")]
    return names


@pytest.mark.parametrize("module", all_modules())
def test_module_imports(module: str) -> None:
    importlib.import_module(module)
