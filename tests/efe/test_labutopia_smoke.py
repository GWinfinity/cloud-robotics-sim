"""Engine-level smoke for the compiled LabUtopia EFE suite (slow).

Each task's world (the USD-exported lab stage MJCF + the library Franka
URDF) builds on Genesis, the frozen initial joint positions apply at reset,
and the compiled ``labutopia_verdict`` success condition stays False under
the nop policy (the PD holds the arm at its initial pose; nothing is
grasped/opened). The reference-solution gate is
``test_labutopia_oracle.py``.

One Genesis session per process (``gs.init`` constraint).

Skipped when the compiled configs or the LabUtopia asset mirror are absent.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

REPO_ROOT = Path(__file__).resolve().parents[2]
SUITE_YAML = REPO_ROOT / "data" / "suites" / "efe_labutopia.yaml"
MODEL_MIRROR = REPO_ROOT / "assets" / "labutopia"

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(
        not SUITE_YAML.is_file() or not MODEL_MIRROR.is_dir(),
        reason="compiled LabUtopia configs or asset mirror not present",
    ),
]


def _task_paths() -> list[Path]:
    import yaml

    data = yaml.safe_load(SUITE_YAML.read_text(encoding="utf-8"))
    return [(SUITE_YAML.parent / p).resolve() for p in data["tasks"]]


def test_compiled_tasks_compose_and_nop_fails() -> None:
    """Every compiled LabUtopia task: build on Genesis, reset, nop fails."""
    pytest.importorskip("genesis")
    import cloud_robotics_sim.runtime.main  # noqa: F401
    from cloud_robotics_sim.core.task_loader import load_task
    from cloud_robotics_sim.runtime.efe import EfeLabutopiaTask

    tasks = _task_paths()
    assert tasks, "suite lists no tasks"

    failures = []
    for path in tasks:
        print(f"[smoke] {path.name}", flush=True)
        lt = load_task(path)
        base = getattr(lt.env.task, "base_task", lt.env.task)
        assert isinstance(
            base, EfeLabutopiaTask
        ), f"{path}: expected EfeLabutopiaTask, got {type(base).__name__}"
        try:
            obs, info = lt.reset_episode(seed=0)
            assert obs is not None, f"{path}: reset returned no observation"
            condition = lt.success_condition
            assert condition is not None, f"{path}: no success condition"
            if condition.evaluate(lt.env.scene, lt.env.robot, info) is not False:
                failures.append(path.name)
            entities = getattr(lt.env.scene, "entities", {})
            assert "world" in entities, f"{path}: world entity missing"
            nop = np.zeros(18)
            for _ in range(3):
                _, _, _, _, info = lt.env.step(nop)
            if info["labutopia_verdict_pass"] is not False:
                failures.append(f"{path.name} (nop steps)")
        finally:
            destroy = getattr(lt.env.scene_backend, "destroy", None)
            if destroy is not None:
                destroy()
    assert not failures, (
        f"{len(failures)} task(s) score under the nop policy on the engine: "
        f"{failures}"
    )
