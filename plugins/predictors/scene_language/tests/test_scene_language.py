"""Offline tests for the Scene Language upstream script port."""

from __future__ import annotations

import importlib.util
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest


def test_metadata_exports() -> None:
    """Plugin metadata remains importable without renderer dependencies."""
    from plugins.predictors.scene_language import __paper__, __source__, __version__

    assert __version__ == "0.1.0"
    assert __source__ == "genesis-scene-language"
    assert __paper__ == "CVPR 2025"


def test_root_all_contains_no_unintegrated_symbols() -> None:
    """Root package does not advertise unavailable classes."""
    from plugins.predictors import scene_language

    assert scene_language.__all__ == []


@pytest.mark.parametrize(
    "symbol",
    [
        "SceneGenerator",
        "ProgramExecutor",
        "MitsubaRenderer",
        "MinecraftRenderer",
        "LanguageModelClient",
    ],
)
def test_unintegrated_exports_fail_explicitly(symbol: str) -> None:
    """Unintegrated root exports raise clear errors rather than fake success."""
    from plugins.predictors import scene_language

    with pytest.raises(NotImplementedError, match="not integrated"):
        getattr(scene_language, symbol)


def test_from_import_unintegrated_symbol_fails_explicitly() -> None:
    """``from package import SceneGenerator`` fails with an explanatory error."""
    with pytest.raises(NotImplementedError, match="not integrated"):
        from plugins.predictors.scene_language import SceneGenerator  # noqa: F401


def test_unknown_attribute_raises_attribute_error() -> None:
    """Ordinary unknown attributes still follow Python's AttributeError contract."""
    from plugins.predictors import scene_language

    with pytest.raises(AttributeError, match="has no attribute"):
        _ = scene_language.not_a_real_symbol


def test_pure_type_utils_box() -> None:
    """The standalone type utility module works without Mitsuba or transforms3d."""
    plugin_root = Path(__file__).resolve().parents[1]
    module_path = plugin_root / "core/scripts/prompts/type_utils.py"
    spec = importlib.util.spec_from_file_location(
        "_scene_language_test_type_utils", module_path
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    box = module.Box(center=(1.0, 2.0, 3.0), size=(0.5, 1.0, 1.5))
    assert box.center == (1.0, 2.0, 3.0)
    assert box.size == (0.5, 1.0, 1.5)


def test_readme_python_examples_execute_from_repo_root() -> None:
    """The two documented Python snippets work without optional renderer packages."""
    plugin_root = Path(__file__).resolve().parents[1]
    repo_root = Path(__file__).resolve().parents[4]
    readme = (plugin_root / "README.md").read_text(encoding="utf-8")
    blocks = re.findall(r"```python\n(.*?)```", readme, re.S)
    assert len(blocks) == 2
    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root)
    for index, code in enumerate(blocks):
        completed = subprocess.run(
            [sys.executable, "-c", code],
            cwd=repo_root,
            env=env,
            text=True,
            encoding="utf-8",
            errors="replace",
            capture_output=True,
            timeout=30,
        )
        assert completed.returncode == 0, f"block {index}: {completed.stderr}"
