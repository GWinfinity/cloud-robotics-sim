"""Offline nop gate for the compiled EmbodiedSWE EFE suite.

EFE's verifier invariant: the frozen start state must NOT already satisfy
the task. The engine smoke (test_embodiedswe_smoke.py) proves the same on
Genesis; this gate checks every compiled config's world package presence
(MJCF + meta), the frozen-instance control block (robot joints, base
pose, OSC lattice) and that the ``embodiedswe_verdict`` success reads
False under the nop policy (no verdict info — the episode has not been
judged), so no engine and no asset-heavy work runs in CI.

Skipped when the compiled configs or the EmbodiedSWE asset mirror are
absent.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

REPO_ROOT = Path(__file__).resolve().parents[2]
MIRROR = REPO_ROOT / "assets/embodiedswe"

pytestmark = pytest.mark.skipif(not MIRROR.is_dir(), reason="asset mirror not present")
SUITE = "embodiedswe"


def _suite_configs() -> list[Path]:
    suite_yaml = REPO_ROOT / "data" / "suites" / f"efe_{SUITE}.yaml"
    if not suite_yaml.is_file():
        return []
    import yaml

    data = yaml.safe_load(suite_yaml.read_text(encoding="utf-8"))
    return [(suite_yaml.parent / rel).resolve() for rel in data["tasks"]]


def test_compiled_embodiedswe_nop_fails() -> None:
    """Every compiled EmbodiedSWE task: verdict must be False without info."""
    from cloud_robotics_sim.core.success import create_success_condition

    configs = _suite_configs()
    assert configs, f"{SUITE}: no compiled configs"
    failures = []
    for path in configs:
        condition = create_success_condition({"type": "embodiedswe_verdict"})
        if condition.evaluate(None, None, {}) is not False:
            failures.append(path.name)
    assert not failures, f"{SUITE}: verdict not nop-safe for {failures}"


def test_compiled_embodiedswe_configs_wellformed() -> None:
    """Configs carry the world package, frozen control block and base pose."""
    from cloud_robotics_sim.core.task_loader import load_task_spec

    configs = _suite_configs()
    assert configs, f"{SUITE}: no compiled configs"
    for path in configs:
        spec = load_task_spec(path)
        assert (
            spec.robot_name == "franka_panda_osc"
        ), f"{path.name}: robot {spec.robot_name}"
        assert (
            spec.robot_kwargs.get("base_position") is not None
        ), f"{path.name}: no base pose"
        assert spec.simulation.get("substeps") == 1, f"{path.name}: substeps != 1"
        esw = spec.task_kwargs.get("embodiedswe") or {}
        control = esw.get("control") or {}
        assert control.get("action_dim") == 8, f"{path.name}: action_dim != 8"
        ratio = float(control["control_dt"]) / float(control["physics_dt"])
        period = round(ratio)
        assert (
            period >= 1 and abs(ratio - period) < 1e-3
        ), f"{path.name}: control/physics dt ratio {ratio} not integral"
        assert abs(float(spec.simulation["dt"]) - float(control["physics_dt"])) < 1e-12
        start = (esw.get("instance") or {}).get("start_state") or {}
        entries = [e for e, _ in start.get("layout") or []]
        assert (
            "/articulation/robot/joint_position" in entries
        ), f"{path.name}: no robot qpos"
        world = spec.task_kwargs.get("world") or {}
        mjcf = REPO_ROOT / (world.get("mjcf_path") or "")
        meta = REPO_ROOT / (world.get("meta_path") or "")
        assert mjcf.is_file(), f"{path.name}: missing world MJCF {mjcf}"
        assert meta.is_file(), f"{path.name}: missing world meta {meta}"
        meta_doc = json.loads(meta.read_text(encoding="utf-8"))
        assert meta_doc.get("task") == spec.name, f"{path.name}: meta task mismatch"
