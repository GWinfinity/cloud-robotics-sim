"""Offline nop gate for the compiled RoboLab EFE suite.

The frozen start state must NOT already satisfy the task: every compiled
config's world package consistency (meta, frozen qpos/qvel shapes, DOF name
table, actuator table) is checked and the ``robolab_verdict`` success must
read False under the nop policy (no verdict info), with no engine and no
asset-heavy work.

Skipped when the compiled configs or the RoboLab asset mirror are absent.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

REPO_ROOT = Path(__file__).resolve().parents[2]
MIRROR = REPO_ROOT / "assets/robolab"
SUITE_YAML = REPO_ROOT / "data" / "suites" / "efe_robolab.yaml"

pytestmark = [
    pytest.mark.skipif(not MIRROR.is_dir(), reason="asset mirror not present"),
    pytest.mark.skipif(not SUITE_YAML.is_file(), reason="compiled configs not present"),
]
SUITE = "robolab"


def _suite_configs() -> list[Path]:
    suite_yaml = REPO_ROOT / "data" / "suites" / f"efe_{SUITE}.yaml"
    if not suite_yaml.is_file():
        return []
    import yaml

    data = yaml.safe_load(suite_yaml.read_text(encoding="utf-8"))
    return [(suite_yaml.parent / rel).resolve() for rel in data["tasks"]]


class _StubWorld:
    def __init__(self, qpos: np.ndarray) -> None:
        self._qpos = qpos

    def get_qpos(self) -> np.ndarray:
        return self._qpos


class _StubScene:
    def __init__(self, world: _StubWorld) -> None:
        self.entities = {"world": world}


def _load(config_path: Path):
    import yaml

    data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    task_cfg = data.get("task") or {}
    success = data.get("success")
    assert isinstance(success, dict), f"{config_path.name}: missing success block"
    assert success.get("type") == "robolab_verdict", (
        f"{config_path.name}: success type must be robolab_verdict, "
        f"got {success.get('type')!r}"
    )
    world_cfg = task_cfg.get("world") or {}
    meta_rel = world_cfg.get("meta_path")
    qpos_rel = world_cfg.get("qpos_path")
    qvel_rel = world_cfg.get("qvel_path")
    assert (
        meta_rel and qpos_rel and qvel_rel
    ), f"{config_path.name}: missing world block"
    meta = json.loads((REPO_ROOT / meta_rel).read_text(encoding="utf-8"))
    qpos = np.load(REPO_ROOT / qpos_rel)
    qvel = np.load(REPO_ROOT / qvel_rel)
    assert qvel.shape == qpos.shape
    assert int(meta["nq_world"]) == int(
        qpos.shape[0]
    ), f"{config_path.name}: meta nq_world={meta['nq_world']} != {qpos.shape[0]}"
    assert len(meta.get("qpos_names") or []) == int(qpos.shape[0])
    robolab = task_cfg.get("robolab") or {}
    # The 8 actuated joints' ctrl table must index inside the qpos vector.
    act_idx = robolab.get("actuator_dof_indices") or []
    act_ctrl = robolab.get("actuator_ctrl") or []
    assert (
        len(act_idx) == len(act_ctrl) == 9
    ), f"{config_path.name}: actuator table {len(act_idx)}/{len(act_ctrl)} != 9"
    assert max(act_idx) < qpos.shape[0]
    return success, _StubScene(_StubWorld(qpos)), {}


def test_compiled_robolab_nop_fails() -> None:
    """Every compiled RoboLab task: verdict absent at the frozen start."""
    from cloud_robotics_sim.core.success import create_success_condition

    configs = _suite_configs()
    assert configs, f"{SUITE}: no compiled configs"
    failures = []
    for path in configs:
        success, scene, info = _load(path)
        condition = create_success_condition(success)
        assert condition is not None, f"{path.name}: no success condition"
        if condition.evaluate(scene, None, info) is not False:
            failures.append(path.name)
    assert not failures, (
        f"{len(failures)} RoboLab task(s) already satisfy the verdict at the "
        f"frozen start (nop would score): {failures}"
    )
