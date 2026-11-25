"""Engine-level smoke for the compiled RoboLab EFE suite (slow).

Each task's frozen scene (DROID Franka+Robotiq + table + task objects in one
whole-world MJCF) builds on Genesis, the frozen world DOF vector applies at
reset, and the compiled success condition is False at the start state.
One Genesis session per process (``gs.init`` constraint).

Skipped when the compiled configs or the RoboLab asset mirror are absent.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

REPO_ROOT = Path(__file__).resolve().parents[2]
SUITE_YAML = REPO_ROOT / "data" / "suites" / "efe_robolab.yaml"
MODEL_MIRROR = REPO_ROOT / "assets" / "robolab"

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(
        not SUITE_YAML.is_file() or not MODEL_MIRROR.is_dir(),
        reason="compiled RoboLab configs or asset mirror not present",
    ),
]


def _task_paths() -> list[Path]:
    import yaml

    data = yaml.safe_load(SUITE_YAML.read_text(encoding="utf-8"))
    return [(SUITE_YAML.parent / p).resolve() for p in data["tasks"]]


def test_compiled_tasks_compose_and_nop_fails() -> None:
    """Every compiled RoboLab task: build on Genesis, reset, nop fails."""
    pytest.importorskip("genesis")
    import cloud_robotics_sim.runtime.main  # noqa: F401
    from cloud_robotics_sim.core.task_loader import load_task
    from cloud_robotics_sim.runtime.efe import EfeRobolabTask

    tasks = _task_paths()
    assert tasks, "suite lists no tasks"

    failures = []
    for path in tasks:
        print(f"[smoke] {path.name}", flush=True)
        lt = load_task(path)
        base = getattr(lt.env.task, "base_task", lt.env.task)
        assert isinstance(
            base, EfeRobolabTask
        ), f"{path}: expected EfeRobolabTask, got {type(base).__name__}"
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
            destroy = getattr(lt.env.scene_backend, "destroy", None)
            if destroy is not None:
                destroy()
    assert not failures, (
        f"{len(failures)} task(s) score under the nop policy on the engine: "
        f"{failures}"
    )


def test_verdict_bridge_tracks_scene_state() -> None:
    """Phase 2 engine proof on banana-in-bowl: the judge follows qpos.

    Reset builds the judge over the live scene; a nop boundary keeps the
    verdict False; writing the banana into the bowl cavity (so it rests on
    the bowl — the spec requires banana-bowl contact) flips it True; moving
    it back out returns False (the container check is stateless).
    """
    pytest.importorskip("genesis")
    import json

    import numpy as np
    import yaml

    import cloud_robotics_sim.runtime.main  # noqa: F401
    from cloud_robotics_sim.core.task_loader import load_task
    from cloud_robotics_sim.runtime.efe import EfeRobolabTask

    path = REPO_ROOT / "configs/tasks/efe/robolab/robolab-banana-in-bowl-i00.yaml"
    if not path.is_file():
        pytest.skip("banana-in-bowl config not compiled")
    lt = load_task(path)
    base = getattr(lt.env.task, "base_task", lt.env.task)
    assert isinstance(base, EfeRobolabTask)
    try:
        _, info = lt.reset_episode(seed=0)
        assert info["robolab_verdict_pass"] is False
        assert base._judge is not None, "judge spec present but judge not built"

        world = lt.env.scene.entities["world"]
        nop = np.zeros(8)

        _, _, _, _, info = lt.env.step(nop)
        assert info["robolab_verdict_pass"] is False, "nop boundary scored"

        cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
        meta_rel = cfg["task"]["world"]["meta_path"]
        meta = json.loads((REPO_ROOT / meta_rel).read_text(encoding="utf-8"))
        names = meta["qpos_names"]
        qpos = np.asarray(world.get_qpos(), dtype=float).copy()

        def _aabb(label: str) -> tuple[np.ndarray, np.ndarray]:
            v = np.asarray(meta["objects"][label]["hull"]["vertices"], dtype=float)
            return v.min(axis=0), v.max(axis=0)

        bowl_pos = np.array([qpos[names.index(f"bowl.pos.{a}")] for a in "xyz"])
        bowl_lo, bowl_hi = _aabb("bowl")
        banana_lo, banana_hi = _aabb("banana")
        # Banana centroid resting on the bowl's inner bottom, centred in xy.
        target_local = np.array(
            [
                (bowl_lo[0] + bowl_hi[0]) / 2.0,
                (bowl_lo[1] + bowl_hi[1]) / 2.0,
                bowl_lo[2] + (banana_hi[2] - banana_lo[2]) / 2.0 + 0.002,
            ]
        )
        # Bowl quat at the frozen state is near-identity; compose properly
        # anyway so the test survives a rotated bowl.
        quat = np.array([qpos[names.index(f"bowl.quat.{a}")] for a in "wxyz"])
        w, x, y, z = quat
        rot = np.array(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
            ]
        )
        target_world = rot @ target_local + bowl_pos
        frozen_banana = np.array([qpos[names.index(f"banana.pos.{a}")] for a in "xyz"])

        for axis, value in zip("xyz", target_world):
            qpos[names.index(f"banana.pos.{axis}")] = value
        world.set_qpos(qpos)
        # Let the contact settle so the banana-bowl force registers (the env
        # step drives the physics; base.step alone never advances the scene).
        passed = False
        for _ in range(30):
            _, _, _, _, info = lt.env.step(nop)
            passed = passed or bool(info["robolab_verdict_pass"])
        assert passed, "banana resting in the bowl did not satisfy the judge"

        for axis, value in zip("xyz", frozen_banana):
            qpos[names.index(f"banana.pos.{axis}")] = value
        world.set_qpos(qpos)
        _, _, _, _, info = lt.env.step(nop)
        assert info["robolab_verdict_pass"] is False, "removed banana still scores"
    finally:
        destroy = getattr(lt.env.scene_backend, "destroy", None)
        if destroy is not None:
            destroy()
