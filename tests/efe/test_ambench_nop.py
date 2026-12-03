"""Offline nop gate for the compiled AM-Bench EFE suite.

The frozen start state must NOT already satisfy the task: world-pack
consistency (meta, frozen qpos shape, judge spec) is checked per compiled
config and the ``ambench_verdict`` success must read False under the nop
policy (no verdict info), with no engine and no asset-heavy work.

Skipped when the compiled configs or the AM-Bench asset mirror are absent.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

REPO_ROOT = Path(__file__).resolve().parents[2]
MIRROR = REPO_ROOT / "assets" / "ambench"
SUITE_YAML = REPO_ROOT / "data" / "suites" / "efe_ambench.yaml"

pytestmark = [
    pytest.mark.skipif(not MIRROR.is_dir(), reason="asset mirror not present"),
    pytest.mark.skipif(not SUITE_YAML.is_file(), reason="compiled configs not present"),
]
SUITE = "ambench"

JUDGE_TYPES = {
    "joint_threshold",
    "joint_unwrapped",
    "and",
    "body_z_window",
    "body_speed_lt",
    "body_in_box",
    "gripper_width_gt",
    "peg_in_socket",
    "ee_hold_region",
}


def _suite_configs() -> list[Path]:
    suite_yaml = REPO_ROOT / "data" / "suites" / f"efe_{SUITE}.yaml"
    if not suite_yaml.is_file():
        return []
    import yaml

    data = yaml.safe_load(suite_yaml.read_text(encoding="utf-8"))
    return [(suite_yaml.parent / rel).resolve() for rel in data["tasks"]]


def _check_judge_spec(spec: dict, meta: dict, where: str) -> None:
    kind = spec.get("type")
    assert kind in JUDGE_TYPES, f"{where}: unknown judge type {kind!r}"
    if kind in ("joint_threshold", "joint_unwrapped"):
        assert spec.get("joint") in (
            meta.get("joints") or {}
        ), f"{where}: judge references unknown joint {spec.get('joint')!r}"
        assert "value" in spec and "op" in spec if kind == "joint_threshold" else True
    if kind == "and":
        for cond in spec.get("conditions") or []:
            _check_judge_spec(cond, meta, where)
    if kind in ("body_z_window", "body_speed_lt", "body_in_box"):
        assert spec.get("body") in (
            meta.get("objects") or {}
        ), f"{where}: judge references unknown body {spec.get('body')!r}"


def _load(config_path: Path):
    import yaml

    data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    task_cfg = data.get("task") or {}
    success = data.get("success")
    assert isinstance(success, dict), f"{config_path.name}: missing success block"
    assert success.get("type") == "ambench_verdict", (
        f"{config_path.name}: success type must be ambench_verdict, "
        f"got {success.get('type')!r}"
    )
    world_cfg = task_cfg.get("world") or {}
    meta_rel = world_cfg.get("meta_path")
    qpos_rel = world_cfg.get("qpos_path")
    assert meta_rel and qpos_rel, f"{config_path.name}: missing world block"
    meta = json.loads((REPO_ROOT / meta_rel).read_text(encoding="utf-8"))
    qpos = np.load(REPO_ROOT / qpos_rel)
    assert len(meta.get("qpos_names") or []) == int(qpos.shape[0]), (
        f"{config_path.name}: meta qpos_names={len(meta.get('qpos_names') or [])} "
        f"!= qpos {qpos.shape[0]}"
    )
    ambench = task_cfg.get("ambench") or {}
    judge = ambench.get("judge") or {}
    _check_judge_spec(judge, meta, config_path.name)
    # 机构初始位形必须落在判据的失败侧（滑块从 -0.5 起）
    joints = meta.get("joints") or {}
    for name, idx in joints.items():
        value = float(qpos[int(idx)])
        if name == "SliderJoint":
            assert (
                value <= -0.5 + 1e-9
            ), f"{config_path.name}: slider must start at -0.5"
        else:
            assert (
                abs(value) < 1e-9
            ), f"{config_path.name}: mechanism joint {name} must start at 0"
    robot_cfg = data.get("robot") or {}
    assert robot_cfg.get("urdf_path"), f"{config_path.name}: missing robot urdf_path"
    assert (
        REPO_ROOT / robot_cfg["urdf_path"]
    ).is_file(), f"{config_path.name}: robot URDF missing (tools/ambench_assets.py)"
    return success


def test_compiled_ambench_nop_fails() -> None:
    """Every compiled AM-Bench task: verdict absent at the frozen start."""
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
        f"{len(failures)} AM-Bench task(s) already satisfy the verdict at the "
        f"frozen start (nop would score): {failures}"
    )
