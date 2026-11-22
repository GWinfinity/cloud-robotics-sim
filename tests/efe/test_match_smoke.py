"""Engine-level smoke for the compiled Embodied Olympics - Match EFE suite (slow).

Proves the whole-scene port composes on Genesis: each task's frozen
Match venue (sports ground + Unitree G1/H1-2 robot + real hands +
props, one MJCF entity) builds, the frozen qpos/qvel applies at reset,
and the compiled success condition is False at the start state (the EFE
nop-check at engine level). One Genesis session per process (``gs.init``
constraint), mirroring test_ese_smoke.py.

Skipped when the compiled configs or the Match asset mirror are absent.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

REPO_ROOT = Path(__file__).resolve().parents[2]
SUITE_YAML = REPO_ROOT / "data" / "suites" / "efe_embodied-olympics-match.yaml"
MODEL_MIRROR = REPO_ROOT / "assets" / "olympics-match"

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(
        not SUITE_YAML.is_file() or not MODEL_MIRROR.is_dir(),
        reason="compiled Match configs or asset mirror not present",
    ),
]


def _task_paths() -> list[Path]:
    import yaml

    data = yaml.safe_load(SUITE_YAML.read_text(encoding="utf-8"))
    return [(SUITE_YAML.parent / p).resolve() for p in data["tasks"]]


def test_compiled_match_tasks_compose_and_nop_fails() -> None:
    """Every compiled Match task: build on Genesis, reset, nop must fail."""
    pytest.importorskip("genesis")
    # Registers franka_panda / booster_t1 / ssl_robot / foosball_rods /
    # unitree_g1 / efe_world.
    import cloud_robotics_sim.runtime.main  # noqa: F401
    from cloud_robotics_sim.core.task_loader import load_task
    from cloud_robotics_sim.runtime.efe import EfeOlympicsMatchTask

    tasks = _task_paths()
    assert tasks, "suite lists no tasks"

    failures = []
    for path in tasks:
        # Load one at a time: each compose builds a whole scene, and holding
        # several at once exhausts the engine's memory pool.
        lt = load_task(path)
        base = getattr(lt.env.task, "base_task", lt.env.task)
        assert isinstance(
            base, EfeOlympicsMatchTask
        ), f"{path}: expected EfeOlympicsMatchTask, got {type(base).__name__}"
        try:
            obs, info = lt.reset_episode(seed=0)
            assert obs is not None, f"{path}: reset returned no observation"
            condition = lt.success_condition
            assert condition is not None, f"{path}: no success condition"
            if condition.evaluate(lt.env.scene, lt.env.robot, info) is not False:
                failures.append(path.name)
            entities = getattr(lt.env.scene, "entities", {})
            assert "world" in entities, f"{path}: world entity missing"
        finally:
            # Each whole-scene build pins a large solver + mesh memory pool;
            # without teardown the accumulation starves later builds
            # ("engine error: Could not allocate memory").
            destroy = getattr(lt.env.scene_backend, "destroy", None)
            if destroy is not None:
                destroy()
    assert not failures, (
        f"{len(failures)} task(s) score under the nop policy on the engine: "
        f"{failures}"
    )
