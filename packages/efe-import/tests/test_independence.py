"""The import project must remain independent of the consumer runtime."""

from __future__ import annotations

import ast
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1]
FORBIDDEN = ("cloud_robotics_sim", "genesis", "genesis_world")


def _imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module.split(".")[0])
    return found


def test_no_consumer_runtime_imports_in_importer() -> None:
    offenders: list[str] = []
    for root in (PACKAGE / "src", PACKAGE / "tests"):
        for path in root.rglob("*.py"):
            for name in _imports(path) & set(FORBIDDEN):
                offenders.append(f"{path.relative_to(PACKAGE)}: {name}")
    assert offenders == []
