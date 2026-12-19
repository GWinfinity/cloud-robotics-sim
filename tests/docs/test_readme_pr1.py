"""Executable guards for README and plugin documentation fixes."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def _child_env() -> dict[str, str]:
    env = os.environ.copy()
    src = str(REPO_ROOT / "src")
    env["PYTHONPATH"] = src + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    env["CRS_ROBOT_DESC_AUTO_DOWNLOAD"] = "0"
    env["CRS_ROBOTWIN_AUTO_DOWNLOAD"] = "0"
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def test_readme_quickstart_executes_verbatim_in_subprocess(tmp_path: Path) -> None:
    """The README code block itself runs headlessly on CPU without network."""
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    match = re.search(r"### 基本用法\s+```python\n(.*?)```", readme, re.S)
    assert match is not None
    code = match.group(1)
    assert "env = composer.compose(" in code
    assert "action_space.sample()" not in code

    # Copy only src/ to emulate a wheel/source install without repo assets_genesis.
    package_src = tmp_path / "pkg_src" / "src"
    shutil.copytree(
        REPO_ROOT / "src",
        package_src,
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    runner = f"import sys\nsys.path.insert(0, {str(package_src)!r})\n" + code
    env = _child_env()
    env["PYTHONPATH"] = str(package_src)
    completed = subprocess.run(
        [sys.executable, "-c", runner],
        cwd=tmp_path,
        env=env,
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=True,
        timeout=180,
    )
    assert completed.returncode == 0, (
        completed.stdout[-2000:] + completed.stderr[-4000:]
    )
    assert "step: 10" in completed.stdout
    assert "joint_position_dim: 7" in completed.stdout
    assert "procedural-box" not in completed.stderr


def test_runtime_architecture_python_blocks_execute() -> None:
    """Every Python block in the rewritten runtime architecture page runs."""
    readme = (REPO_ROOT / "docs/architecture/runtime.md").read_text(encoding="utf-8")
    blocks = re.findall(r"```python\n(.*?)```", readme, re.S)
    assert len(blocks) == 3
    for index, code in enumerate(blocks):
        completed = subprocess.run(
            [sys.executable, "-c", code],
            cwd=REPO_ROOT,
            env=_child_env(),
            text=True,
            encoding="utf-8",
            errors="replace",
            capture_output=True,
            timeout=60,
        )
        assert completed.returncode == 0, f"block {index}: {completed.stderr}"


def test_readme_versions_and_solver_count_match_repository() -> None:
    """README claims match pyproject Genesis pin and the four-row solver table."""
    root = REPO_ROOT
    pyproject = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    dependencies = pyproject["project"]["dependencies"]
    pins = [dep for dep in dependencies if dep.startswith("genesis-world==")]
    assert pins == ["genesis-world==1.6.0"]

    readme = (root / "README.md").read_text(encoding="utf-8")
    assert "Genesis World 1.4.7" not in readme
    assert "Genesis World 1.6.0" in readme
    assert "提供三个结构一致的网格场求解器插件" not in readme
    assert "提供四个结构一致的网格场求解器插件" in readme


def test_top_level_core_exports_fail_loudly_and_are_complete() -> None:
    """Core symbols are exported and an injected internal ImportError is not swallowed."""
    import cloud_robotics_sim as package

    assert package._CORE_AVAILABLE is True
    for name in package.__all__:
        assert hasattr(package, name), name

    probe = """
import builtins
real_import = builtins.__import__
def guarded_import(name, *args, **kwargs):
    if name == "cloud_robotics_sim.core.composer":
        raise ModuleNotFoundError("injected internal core ImportError")
    return real_import(name, *args, **kwargs)
builtins.__import__ = guarded_import
try:
    import cloud_robotics_sim
except ModuleNotFoundError as exc:
    assert "injected internal core ImportError" in str(exc)
else:
    raise AssertionError("internal core ImportError was swallowed")
"""
    completed = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=REPO_ROOT,
        env=_child_env(),
        text=True,
        encoding="utf-8",
        capture_output=True,
        timeout=60,
    )
    assert completed.returncode == 0, completed.stderr


def test_art_scenes_readme_imports_work_from_repo_root() -> None:
    """All top-level imports used by the corrected art_scenes README resolve."""
    from plugins.scenes.art_scenes import (
        LightingConfig,
        RoomConfig,
        SceneBuilder,
        SpringFestivalScene,
    )
    from plugins.scenes.art_scenes.assets.furniture import (
        Carpet,
        CoffeeTable,
        Sofa,
        TVSet,
    )
    from plugins.scenes.art_scenes.spring_festival import (
        ChineseKnot,
        FuCharacter,
        Lantern,
    )

    symbols = (
        SpringFestivalScene,
        RoomConfig,
        LightingConfig,
        SceneBuilder,
        Sofa,
        CoffeeTable,
        TVSet,
        Carpet,
        Lantern,
        FuCharacter,
        ChineseKnot,
    )
    assert all(isinstance(symbol, type) for symbol in symbols)
    readme = (REPO_ROOT / "plugins/scenes/art_scenes/README.md").read_text(
        encoding="utf-8"
    )
    assert "genesis_cloud_sim.plugins" not in readme
