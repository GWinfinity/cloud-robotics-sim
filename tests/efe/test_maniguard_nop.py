"""Offline nop gate for the compiled ManiGuard EFE suite.

World-pack consistency (meta, judge role keys, robot MJCF) is checked per
compiled config and the ``maniguard_verdict`` success must read False under
the nop policy, with no engine work.

Skipped when the compiled configs or the ManiGuard asset mirror are absent.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

REPO_ROOT = Path(__file__).resolve().parents[2]
MIRROR = REPO_ROOT / "assets" / "maniguard"
SUITE_YAML = REPO_ROOT / "data" / "suites" / "efe_maniguard.yaml"

pytestmark = [
    pytest.mark.skipif(not MIRROR.is_dir(), reason="asset mirror not present"),
    pytest.mark.skipif(not SUITE_YAML.is_file(), reason="compiled configs not present"),
]
SUITE = "maniguard"

ROLE_KEYS = (
    "target_keys",
    "jar_keys",
    "lid_keys",
    "container_keys",
    "drawer_keys",
    "can_keys",
    "dust_keys",
    "food_keys",
)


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
    assert success.get("type") == "maniguard_verdict", (
        f"{config_path.name}: success type must be maniguard_verdict, "
        f"got {success.get('type')!r}"
    )
    world_cfg = task_cfg.get("world") or {}
    meta_rel = world_cfg.get("meta_path")
    assert meta_rel, f"{config_path.name}: missing world.meta_path"
    meta = json.loads((REPO_ROOT / meta_rel).read_text(encoding="utf-8"))
    maniguard = task_cfg.get("maniguard") or {}
    judge = maniguard.get("judge") or {}
    assert judge.get("family"), f"{config_path.name}: judge.family missing"
    assert judge.get("safety_ltl") is not None
    objects = meta.get("objects") or {}
    for role in ROLE_KEYS:
        for key in judge.get(role) or []:
            if role == "drawer_keys":
                assert key in (
                    meta.get("joints") or {}
                ), f"{config_path.name}: {role} entry {key!r} not a world joint"
            else:
                assert (
                    key in objects
                ), f"{config_path.name}: {role} entry {key!r} not a world object"
    robot_cfg = data.get("robot") or {}
    assert robot_cfg.get("mjcf_path"), f"{config_path.name}: missing robot mjcf_path"
    assert (
        REPO_ROOT / robot_cfg["mjcf_path"]
    ).is_file(), f"{config_path.name}: robot MJCF missing (tools/maniguard_robot.py)"
    return success


def test_compiled_maniguard_nop_fails() -> None:
    """Every compiled ManiGuard task: verdict absent at the frozen start."""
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
        f"{len(failures)} ManiGuard task(s) already satisfy the verdict at the "
        f"frozen start (nop would score): {failures}"
    )
