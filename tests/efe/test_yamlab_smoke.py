"""Engine-level smoke for the compiled YAMLab EFE suite (slow).

Each task's composed scene (YAM dual arms + workstation + task objects in
one whole-world MJCF) builds on Genesis, the frozen world DOF vector applies
at reset, and the compiled success condition is False at the start state.
One Genesis session per process (``gs.init`` constraint).

Skipped when the compiled configs or the YAMLab asset mirror are absent.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

REPO_ROOT = Path(__file__).resolve().parents[2]
SUITE_YAML = REPO_ROOT / "data" / "suites" / "efe_yamlab.yaml"
MODEL_MIRROR = REPO_ROOT / "assets" / "yamlab"

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(
        not SUITE_YAML.is_file() or not MODEL_MIRROR.is_dir(),
        reason="compiled YAMLab configs or asset mirror not present",
    ),
]


def _task_paths() -> list[Path]:
    import yaml

    data = yaml.safe_load(SUITE_YAML.read_text(encoding="utf-8"))
    return [(SUITE_YAML.parent / p).resolve() for p in data["tasks"]]


def test_compiled_tasks_compose_and_nop_fails() -> None:
    """Every compiled YAMLab task: build on Genesis, reset, nop fails."""
    pytest.importorskip("genesis")
    import cloud_robotics_sim.runtime.main  # noqa: F401
    from cloud_robotics_sim.core.task_loader import load_task
    from cloud_robotics_sim.runtime.efe import EfeYamlabTask

    tasks = _task_paths()
    assert tasks, "suite lists no tasks"

    failures = []
    for path in tasks:
        lt = load_task(path)
        base = getattr(lt.env.task, "base_task", lt.env.task)
        assert isinstance(
            base, EfeYamlabTask
        ), f"{path}: expected EfeYamlabTask, got {type(base).__name__}"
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


def test_verdict_bridge_reads_live_grasp() -> None:
    """Phase 2 engine proof on hang-mug-on-tree: live grasp/pose reads.

    The judge's world state is exercised against real contact forces: the mug
    teleported between the left gripper's finger pads (pad keypoints from the
    yam robot config, transformed by the live link poses) registers as a left
    grasp; lifted clear it registers as released. The pick stage does NOT
    latch at pad height (the 5 cm lift leg of the AND fails), and the gated
    later stages never count — the full latch sequence is unit-tested offline.
    """
    pytest.importorskip("genesis")
    import json

    import numpy as np
    import yaml

    import cloud_robotics_sim.runtime.main  # noqa: F401
    from cloud_robotics_sim.core.task_loader import load_task
    from cloud_robotics_sim.runtime.efe import EfeYamlabTask

    path = REPO_ROOT / "configs/tasks/efe/yamlab/yamlab-hang-mug-on-tree-i10.yaml"
    if not path.is_file():
        pytest.skip("hang-mug-on-tree config not compiled")
    lt = load_task(path)
    base = getattr(lt.env.task, "base_task", lt.env.task)
    assert isinstance(base, EfeYamlabTask)
    try:
        _, info = lt.reset_episode(seed=0)
        assert info["yamlab_verdict_pass"] is False
        assert base._judge is not None, "judge spec present but judge not built"

        world = lt.env.scene.entities["world"]
        ws = base._judge._world
        nop = np.zeros(14)

        _, _, _, _, info = lt.env.step(nop)
        assert info["yamlab_verdict_pass"] is False, "nop boundary scored"
        assert base._judge.stages == {"pick": False, "handover": False, "hang": False}

        cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
        meta_rel = cfg["task"]["world"]["meta_path"]
        meta = json.loads((REPO_ROOT / meta_rel).read_text(encoding="utf-8"))
        names = meta["qpos_names"]
        qpos = np.asarray(world.get_qpos(), dtype=float).copy()

        # Finger pad centres in the finger-link frames (yam.yaml keypoints:
        # [tip, base1, base2] — the pad is their centroid).
        pads_local = {
            "left_left_finger": np.mean(
                [
                    [-0.088, 0.025, -0.045],
                    [-0.02, 0.058, -0.048],
                    [-0.02, -0.008, -0.048],
                ],
                axis=0,
            ),
            "left_right_finger": np.mean(
                [
                    [-0.025, -0.088, -0.045],
                    [-0.058, -0.02, -0.048],
                    [0.008, -0.02, -0.048],
                ],
                axis=0,
            ),
        }

        def pad_world(link_name: str) -> np.ndarray:
            pos = np.asarray(world.get_link_pos(link_name), dtype=float).reshape(3)
            quat = np.asarray(world.get_link_quat(link_name), dtype=float).reshape(4)
            w, x, y, z = quat
            rot = np.array(
                [
                    [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                    [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                    [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
                ]
            )
            return pos + rot @ pads_local[link_name]

        pads = {name: pad_world(name) for name in pads_local}
        target = pads["left_left_finger"]

        def pin_mug(pos: np.ndarray) -> None:
            for axis, value in zip("xyz", pos):
                qpos[names.index(f"mug.pos.{axis}")] = value
            world.set_qpos(qpos)

        # Mug on the left finger pad (the 13 cm-wide body spans both jaws of
        # the open gripper): the left grasp must register.
        grasped = False
        for _ in range(15):
            pin_mug(target)
            _, _, _, _, info = lt.env.step(nop)
            grasped = grasped or ws.is_grasping("left", "mug")
        assert grasped, "mug on the left finger pads did not read as a grasp"
        assert not ws.is_grasping("right", "mug"), "right gripper far away"
        # Pad height is table level — the pick AND's lift leg fails, so the
        # stage must not latch no matter how long the grasp holds.
        assert base._judge.stages["pick"] is False
        assert info["yamlab_verdict_pass"] is False

        # Mug lifted clear of the gripper: released again.
        tree = np.array([qpos[names.index(f"mug_tree.pos.{a}")] for a in "xyz"])
        high = np.array([tree[0], tree[1], meta["success_params"]["hang_min_z"] + 0.02])
        for _ in range(5):
            pin_mug(high)
            _, _, _, _, info = lt.env.step(nop)
        assert not ws.is_grasping("left", "mug"), "lifted mug still grasped"
        assert base._judge.stages == {"pick": False, "handover": False, "hang": False}
        assert info["yamlab_verdict_pass"] is False
    finally:
        destroy = getattr(lt.env.scene_backend, "destroy", None)
        if destroy is not None:
            destroy()
