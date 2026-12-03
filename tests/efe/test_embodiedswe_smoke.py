"""Engine-level smoke for the compiled EmbodiedSWE EFE suite (slow).

Proves the restored worlds compose on Genesis: each task's world MJCF
builds next to the frozen-base Franka, reset pins the frozen robot joint
state, the OSC Jacobian calibrates against FK (the AM-Bench lesson), a
short zero-action hold keeps the EE within a millimetre-scale drift and
the compiled verdict stays False (the EFE nop-check at engine level).
One Genesis session per process (``gs.init`` constraint), mirroring
test_robocasa_smoke.py.

Skipped when the compiled configs or the EmbodiedSWE asset mirror are
absent.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

REPO_ROOT = Path(__file__).resolve().parents[2]
SUITE_YAML = REPO_ROOT / "data" / "suites" / "efe_embodiedswe.yaml"
MIRROR = REPO_ROOT / "assets" / "embodiedswe"

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(
        not SUITE_YAML.is_file() or not MIRROR.is_dir(),
        reason="compiled EmbodiedSWE configs or asset mirror not present",
    ),
]


def _task_paths() -> list[Path]:
    import yaml

    data = yaml.safe_load(SUITE_YAML.read_text(encoding="utf-8"))
    return [(SUITE_YAML.parent / p).resolve() for p in data["tasks"]]


def test_compiled_tasks_compose_and_nop_fails() -> None:
    """Every compiled EmbodiedSWE task: build, reset, OSC hold, nop fails."""
    pytest.importorskip("genesis")
    # Registers franka_panda_osc / efe_world / efe_embodiedswe.
    import cloud_robotics_sim.runtime.main  # noqa: F401
    from cloud_robotics_sim.core.task_loader import load_task
    from cloud_robotics_sim.runtime.efe import EfeEmbodiedsweTask

    tasks = _task_paths()
    assert tasks, "suite lists no tasks"

    failures = []
    for path in tasks:
        # Load one at a time: each compose builds a whole scene, and holding
        # several at once exhausts the engine's memory pool.
        lt = load_task(path)
        base = getattr(lt.env.task, "base_task", lt.env.task)
        assert isinstance(
            base, EfeEmbodiedsweTask
        ), f"{path}: expected EfeEmbodiedsweTask, got {type(base).__name__}"
        try:
            obs, info = lt.reset_episode(seed=0)
            assert obs is not None, f"{path}: reset returned no observation"
            assert base._osc is not None, f"{path}: OSC not bound at reset"
            condition = lt.success_condition
            assert condition is not None, f"{path}: no success condition"
            if condition.evaluate(lt.env.scene, lt.env.robot, info) is not False:
                failures.append(f"{path.name}: verdict already true at reset")
                continue
            ee0, _ = base._osc.ee_pose()
            for _ in range(32):  # two control periods of zero-action hold
                lt.env.step(np.zeros(8))
            ee1, _ = base._osc.ee_pose()
            drift = float(np.linalg.norm(ee1 - ee0))
            if not np.isfinite(drift) or drift > 5e-3:
                failures.append(f"{path.name}: EE drift {drift * 1000:.1f}mm on hold")
        except Exception as exc:  # noqa: BLE001 - report every task's failure
            failures.append(f"{path.name}: {type(exc).__name__}: {exc}")
    assert not failures, "EmbodiedSWE smoke failures:\n" + "\n".join(failures)
