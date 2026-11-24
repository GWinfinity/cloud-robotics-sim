"""Offline nop gate for the compiled PandaDyn EFE suite.

EFE's verifier invariant: the frozen start state must NOT already satisfy
the task.  The engine smoke (test_pandadyn_smoke.py) proves the same on
Genesis; this gate checks every compiled config's world package
consistency (meta, frozen qpos/qvel shapes, DOF name table) and that the
``pandadyn_verdict`` success reads False under the nop policy (no verdict
info — the episode has not been judged), so no engine and no asset-heavy
work runs in CI.

Skipped when the compiled configs or the PandaDyn asset mirror are absent.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

REPO_ROOT = Path(__file__).resolve().parents[2]
MIRROR = REPO_ROOT / "assets/pandadyn"

pytestmark = pytest.mark.skipif(not MIRROR.is_dir(), reason="asset mirror not present")
SUITE = "pandadyn"


def _suite_configs() -> list[Path]:
    suite_yaml = REPO_ROOT / "data" / "suites" / f"efe_{SUITE}.yaml"
    if not suite_yaml.is_file():
        return []
    import yaml

    data = yaml.safe_load(suite_yaml.read_text(encoding="utf-8"))
    return [(suite_yaml.parent / rel).resolve() for rel in data["tasks"]]


class _StubWorld:
    """Frozen qpos carrier; the verdict reads task info, not poses."""

    def __init__(self, qpos: np.ndarray) -> None:
        self._qpos = qpos

    def get_qpos(self) -> np.ndarray:
        return self._qpos


class _StubScene:
    def __init__(self, world: _StubWorld) -> None:
        self.entities = {"world": world}


def _load(config_path: Path) -> tuple[dict, _StubScene, dict]:
    """Load one compiled config; nop info is an empty episode info dict."""
    import yaml

    data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    task_cfg = data.get("task") or {}
    success = data.get("success")
    assert isinstance(success, dict), f"{config_path.name}: missing success block"
    assert success.get("type") == "pandadyn_verdict", (
        f"{config_path.name}: success type must be pandadyn_verdict, "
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
    assert (
        qvel.shape == qpos.shape
    ), f"{config_path.name}: qvel {qvel.shape} != qpos {qpos.shape}"
    assert int(meta["nq_world"]) == int(qpos.shape[0]), (
        f"{config_path.name}: meta nq_world={meta['nq_world']} "
        f"!= qpos {qpos.shape[0]}"
    )
    assert len(meta.get("qpos_names") or []) == int(
        qpos.shape[0]
    ), f"{config_path.name}: qpos_names length != nq_world"
    assert meta.get("task"), f"{config_path.name}: meta task missing"
    # Nop policy: the episode has produced no verdict info at all.
    info: dict = {}
    return success, _StubScene(_StubWorld(qpos)), info


def test_compiled_pandadyn_nop_fails() -> None:
    """Every compiled PandaDyn task: verdict absent at the frozen start."""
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
        f"{len(failures)} PandaDyn task(s) already satisfy the verdict at "
        f"the frozen start (nop would score): {failures}"
    )
