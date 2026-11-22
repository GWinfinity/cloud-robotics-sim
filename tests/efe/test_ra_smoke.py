"""Engine-level smoke for the compiled RoboARC EFE suite (slow).

Proves the whole-world port composes on Genesis: each task's frozen scene
(ALOHA / Panda-Robotiq arms + table + puzzle pieces, one MJCF entity per
world pack) builds, the frozen qpos/qvel applies at reset, ``EfeRaTask``
runs its placement-verdict ports, and the compiled success verdict is False
at the start state (the target piece never starts inside the goal region).
One Genesis session per process (``gs.init`` constraint), mirroring
test_pg_smoke.py.

Skipped when the compiled configs or the roboarc asset mirror are absent.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

REPO_ROOT = Path(__file__).resolve().parents[2]
SUITE_YAML = REPO_ROOT / "data" / "suites" / "efe_roboarc.yaml"
MODEL_MIRROR = REPO_ROOT / "assets" / "roboarc"

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(
        not SUITE_YAML.is_file() or not MODEL_MIRROR.is_dir(),
        reason="compiled RoboARC configs or mirror not present",
    ),
]


def _task_paths() -> list[Path]:
    import yaml

    data = yaml.safe_load(SUITE_YAML.read_text(encoding="utf-8"))
    return [(SUITE_YAML.parent / p).resolve() for p in data["tasks"]]


def test_compiled_tasks_compose_and_nop_fails() -> None:
    """Every compiled RoboARC task: build on Genesis, reset, nop must fail."""
    pytest.importorskip("genesis")
    # Registers aloha_embedded / panda_robotiq_embedded / efe_ra / ra_success.
    import cloud_robotics_sim.runtime.main  # noqa: F401
    from cloud_robotics_sim.core.task_loader import load_task
    from cloud_robotics_sim.runtime.efe import EfeRaTask

    tasks = _task_paths()
    assert tasks, "suite lists no tasks"

    nop_failures = []
    build_failures = []
    for path in tasks:
        # Collect every failure: one instance's build error (e.g. a frozen
        # birth contact the Genesis Newton solver rejects where MuJoCo's
        # solver converged) must not mask the remaining scenes.
        try:
            lt = load_task(path)
            base = getattr(lt.env.task, "base_task", lt.env.task)
            assert isinstance(
                base, EfeRaTask
            ), f"{path}: expected EfeRaTask, got {type(base).__name__}"
            try:
                obs, info = lt.reset_episode(seed=0)
                assert obs is not None, f"{path}: reset returned no observation"
                condition = lt.success_condition
                assert condition is not None, f"{path}: no success condition"
                if condition.evaluate(lt.env.scene, lt.env.robot, info) is not False:
                    nop_failures.append(path.name)
                entities = getattr(lt.env.scene, "entities", {})
                assert "world" in entities, f"{path}: world entity missing"
            finally:
                destroy = getattr(lt.env.scene_backend, "destroy", None)
                if destroy is not None:
                    destroy()
        except Exception as exc:  # noqa: BLE001 - enumerate every build failure
            build_failures.append(
                f"{path.name}: {type(exc).__name__}: {str(exc)[:120]}"
            )
    assert not build_failures, (
        f"{len(build_failures)} task(s) failed to build/reset on the engine: "
        + "; ".join(build_failures)
    )
    assert not nop_failures, (
        f"{len(nop_failures)} task(s) score under the nop policy on the engine: "
        f"{nop_failures}"
    )
