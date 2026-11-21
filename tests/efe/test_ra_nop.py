"""Offline nop gate for the compiled RoboARC EFE suite.

EFE's verifier invariant: the frozen start state must NOT already satisfy
the task. At the frozen birth state the target piece sits at its puzzle
position, never inside the goal region, so the placement predicate is False
and the task's own t=0 verdict (``info['ra'] = {"success": False, ...}``)
and a missing info must both read False. The engine smoke
(test_ra_smoke.py) proves the same on Genesis.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

REPO_ROOT = Path(__file__).resolve().parents[2]
SUITE = "roboarc"


def _suite_configs() -> list[Path]:
    suite_yaml = REPO_ROOT / "data" / "suites" / f"efe_{SUITE}.yaml"
    if not suite_yaml.is_file():
        return []
    import yaml

    data = yaml.safe_load(suite_yaml.read_text(encoding="utf-8"))
    return [(suite_yaml.parent / rel).resolve() for rel in data["tasks"]]


def test_compiled_ra_nop_fails() -> None:
    """Every compiled RoboARC task: verdict False before any step."""
    from cloud_robotics_sim.core.success import create_success_condition

    configs = _suite_configs()
    assert configs, f"{SUITE}: no compiled configs"
    failures = []
    for path in configs:
        import yaml

        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        success = data.get("success")
        assert isinstance(success, dict), f"{path.name}: missing success block"
        task = data.get("task") or {}
        ra = task.get("ra") or {}
        assert (
            ra.get("placement")
            or ra.get("coil")
            or ra.get("lock")
            or ra.get("buzz")
            or ra.get("fiber")
        ), f"{path.name}: no ra.placement / ra.coil / ra.lock / ra.buzz / ra.fiber"
        if ra.get("placement"):
            assert ra["placement"].get("goal_region"), f"{path.name}: no goal_region"
        elif ra.get("coil"):
            assert ra["coil"].get("local_vertices"), f"{path.name}: no coil vertices"
        elif ra.get("lock"):
            assert ra["lock"].get("geometry"), f"{path.name}: no lock geometry"
            assert ra["lock"].get("rotor_stops"), f"{path.name}: no rotor stops"
        elif ra.get("buzz"):
            assert ra["buzz"].get("rail"), f"{path.name}: no buzz rail"
            assert ra["buzz"].get("terminal"), f"{path.name}: no buzz terminal"
        else:
            assert ra["fiber"].get("ring_center_m"), f"{path.name}: no fiber ring"
            assert ra["fiber"].get("terminal"), f"{path.name}: no fiber terminal"
        condition = create_success_condition(success)
        if condition.evaluate(None, None, None) is not False:
            failures.append(f"{path.name}: no-info verdict not False")
        reset_info = {"ra": {"success": False, "predicate": False, "stable_steps": 0}}
        if condition.evaluate(None, None, reset_info) is not False:
            failures.append(f"{path.name}: reset verdict not False")
    assert not failures, f"{SUITE}: nop gate failures: {failures}"
