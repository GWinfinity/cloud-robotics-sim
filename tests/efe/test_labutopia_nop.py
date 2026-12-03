"""Offline nop gate for the compiled LabUtopia EFE suite.

World-pack consistency (meta, judge object paths, robot URDF) is checked per
compiled config and the ``labutopia_verdict`` success must read False under
the nop policy, with no engine work.

Skipped when the compiled configs or the LabUtopia asset mirror are absent.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

REPO_ROOT = Path(__file__).resolve().parents[2]
MIRROR = REPO_ROOT / "assets" / "labutopia"
SUITE_YAML = REPO_ROOT / "data" / "suites" / "efe_labutopia.yaml"

pytestmark = [
    pytest.mark.skipif(not MIRROR.is_dir(), reason="asset mirror not present"),
    pytest.mark.skipif(not SUITE_YAML.is_file(), reason="compiled configs not present"),
]
SUITE = "labutopia"


def _suite_configs() -> list[Path]:
    suite_yaml = REPO_ROOT / "data" / "suites" / f"efe_{SUITE}.yaml"
    if not suite_yaml.is_file():
        return []
    import yaml

    data = yaml.safe_load(suite_yaml.read_text(encoding="utf-8"))
    return [(suite_yaml.parent / rel).resolve() for rel in data["tasks"]]


def _load(config_path: Path):
    import yaml

    data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    task_cfg = data.get("task") or {}
    success = data.get("success")
    assert isinstance(success, dict), f"{config_path.name}: missing success block"
    assert success.get("type") == "labutopia_verdict", (
        f"{config_path.name}: success type must be labutopia_verdict, "
        f"got {success.get('type')!r}"
    )
    world_cfg = task_cfg.get("world") or {}
    meta_rel = world_cfg.get("meta_path")
    assert meta_rel, f"{config_path.name}: missing world.meta_path"
    meta = json.loads((REPO_ROOT / meta_rel).read_text(encoding="utf-8"))
    labutopia = task_cfg.get("labutopia") or {}
    assert labutopia.get("family"), f"{config_path.name}: labutopia.family missing"
    assert labutopia.get("rule"), f"{config_path.name}: labutopia.rule missing"
    objects = labutopia.get("objects") or {}
    assert objects, f"{config_path.name}: labutopia.objects missing"
    judge_bboxes = meta.get("judge_bboxes") or {}
    bodies = meta.get("bodies") or {}

    def _resolves(path: str) -> bool:
        if (
            path in bodies
            or path in judge_bboxes
            or path in (meta.get("static_bboxes") or {})
        ):
            return True
        prefix = path.rstrip("/") + "/"
        pool = list(bodies) + list(judge_bboxes) + list(meta.get("static_bboxes") or {})
        hits = [p for p in pool if p.startswith(prefix)]
        return len(hits) >= 1 or (path + "/mesh") in bodies

    for role, path in objects.items():
        assert _resolves(
            path
        ), f"{config_path.name}: objects.{role} {path!r} not a world body"
    robot_cfg = data.get("robot") or {}
    assert robot_cfg.get("urdf_path"), f"{config_path.name}: missing robot urdf_path"
    assert (
        REPO_ROOT / robot_cfg["urdf_path"]
    ).is_file(), f"{config_path.name}: robot URDF missing"
    return success


def test_compiled_labutopia_nop_fails() -> None:
    """Every compiled LabUtopia task: verdict absent at the frozen start."""
    from cloud_robotics_sim.core.success import create_success_condition

    configs = _suite_configs()
    assert configs, f"{SUITE}: no compiled configs"
    failures = []
    for path in configs:
        success = _load(path)
        condition = create_success_condition(success)
        assert condition is not None, f"{path.name}: no success condition"
        if condition.evaluate(None, None, {}) is not False:
            failures.append(path.name)
    assert not failures, (
        f"{len(failures)} LabUtopia task(s) already satisfy the verdict at the "
        f"frozen start (nop would score): {failures}"
    )
