"""Engine-level smoke for the compiled AM-Bench EFE suite (slow).

Each task's frozen scene (wall/mechanism primitives + free objects in one
whole-world MJCF + the FA-Hexa URDF robot) builds on Genesis, the frozen
mechanism qpos applies at reset, and the compiled success condition is
False at the start state. Judge bridges are proven by teleporting the
world into the success region and back (stateless checks) — and for NDT
by driving the kinematic-base servo to the goal with action rows (the
100-step ee hold doubles as an end-to-end controller check).

One Genesis session per process (``gs.init`` constraint).

Skipped when the compiled configs or the AM-Bench asset mirror are absent.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

REPO_ROOT = Path(__file__).resolve().parents[2]
SUITE_YAML = REPO_ROOT / "data" / "suites" / "efe_ambench.yaml"
MODEL_MIRROR = REPO_ROOT / "assets" / "ambench"

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(
        not SUITE_YAML.is_file() or not MODEL_MIRROR.is_dir(),
        reason="compiled AM-Bench configs or asset mirror not present",
    ),
]

MECH_FLIPS = {
    "press_button": ("PlungerSlideJoint", 0.005),
    "push_slider": ("SliderJoint", 0.45),
    "rotate_valve": ("base_to_shaft", 3.0),
    "pull_lever": ("lever_joint", 0.75),
    "open_door": ("Hinge", 0.4),
}


def _task_paths() -> list[Path]:
    import yaml

    data = yaml.safe_load(SUITE_YAML.read_text(encoding="utf-8"))
    return [(SUITE_YAML.parent / p).resolve() for p in data["tasks"]]


def _meta(path: Path) -> dict:
    import yaml

    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    rel = cfg["task"]["world"]["meta_path"]
    return json.loads((REPO_ROOT / rel).read_text(encoding="utf-8"))


def _family(path: Path) -> str:
    return _meta(path)["task"]


def test_compiled_tasks_compose_and_nop_fails() -> None:
    """Every compiled AM-Bench task: build on Genesis, reset, nop fails."""
    pytest.importorskip("genesis")
    import cloud_robotics_sim.runtime.main  # noqa: F401
    from cloud_robotics_sim.core.task_loader import load_task
    from cloud_robotics_sim.runtime.efe import EfeAmbenchTask

    tasks = _task_paths()
    assert tasks, "suite lists no tasks"

    failures = []
    for path in tasks:
        print(f"[smoke] {path.name}", flush=True)
        lt = load_task(path)
        base = getattr(lt.env.task, "base_task", lt.env.task)
        assert isinstance(
            base, EfeAmbenchTask
        ), f"{path}: expected EfeAmbenchTask, got {type(base).__name__}"
        try:
            obs, info = lt.reset_episode(seed=0)
            assert obs is not None, f"{path}: reset returned no observation"
            condition = lt.success_condition
            assert condition is not None, f"{path}: no success condition"
            if condition.evaluate(lt.env.scene, lt.env.robot, info) is not False:
                failures.append(path.name)
            entities = getattr(lt.env.scene, "entities", {})
            assert "world" in entities, f"{path}: world entity missing"
            assert getattr(lt.env.robot, "kinematics", None) is not None
            nop = np.zeros(8)
            for _ in range(3):
                _, _, _, _, info = lt.env.step(nop)
            if info["ambench_verdict_pass"] is not False:
                failures.append(f"{path.name} (nop steps)")
        finally:
            destroy = getattr(lt.env.scene_backend, "destroy", None)
            if destroy is not None:
                destroy()
    assert not failures, (
        f"{len(failures)} task(s) score under the nop policy on the engine: "
        f"{failures}"
    )


@pytest.mark.parametrize("family", sorted(MECH_FLIPS))
def test_mech_judge_flips(family: str) -> None:
    """Mechanism families: teleported joint past threshold flips the verdict."""
    pytest.importorskip("genesis")
    import cloud_robotics_sim.runtime.main  # noqa: F401
    from cloud_robotics_sim.core.task_loader import load_task

    path = next((p for p in _task_paths() if _family(p) == family), None)
    if path is None:
        pytest.skip(f"{family} not compiled")
    joint, hot = MECH_FLIPS[family]
    lt = load_task(path)
    try:
        _, info = lt.reset_episode(seed=0)
        assert info["ambench_verdict_pass"] is False
        base = getattr(lt.env.task, "base_task", lt.env.task)
        assert base._judge is not None
        meta = _meta(path)
        idx = int(meta["joints"][joint])
        world = lt.env.scene.entities["world"]
        qpos_path = (base._world_cfg or {}).get("qpos_path")
        frozen = np.load(REPO_ROOT / qpos_path).astype(float)
        qpos = np.asarray(world.get_qpos(), dtype=float).reshape(-1).copy()

        qpos[idx] = hot
        world.set_qpos(qpos)
        # 直接评 judge（不 env.step）：弹簧机构（柱塞/杠杆）在无接触保持时
        # 一个物理步内即被弹回，物理侧保持由 oracle 回放验证。
        assert base._judge is not None
        assert (
            base._judge.evaluate() is True
        ), f"{family}: {joint}={hot} did not satisfy the judge"

        world.set_qpos(frozen[: len(qpos)])
        # 无位限关节的解绕角保持历史，不回退——只断言有阈值的家族归零
        if family != "rotate_valve":
            assert (
                base._judge.evaluate() is False
            ), f"{family}: restored joint still scores"
    finally:
        destroy = getattr(lt.env.scene_backend, "destroy", None)
        if destroy is not None:
            destroy()


def test_cabinet_can_placement_flips() -> None:
    """Cabinet: can on the drawer top at rest flips the verdict."""
    pytest.importorskip("genesis")
    import cloud_robotics_sim.runtime.main  # noqa: F401
    from cloud_robotics_sim.core.task_loader import load_task

    path = next((p for p in _task_paths() if _family(p) == "cabinet_pick_place"), None)
    if path is None:
        pytest.skip("cabinet not compiled")
    lt = load_task(path)
    try:
        _, info = lt.reset_episode(seed=0)
        assert info["ambench_verdict_pass"] is False
        meta = _meta(path)
        adr = meta["qpos_names"].index("can.x")  # can 是唯一自由体
        world = lt.env.scene.entities["world"]
        qpos = np.asarray(world.get_qpos(), dtype=float).reshape(-1).copy()
        frozen = qpos.copy()
        qpos[adr] = 2.0  # 罐顶面上方
        qpos[adr + 1] = 0.0
        qpos[adr + 2] = 1.702
        world.set_qpos(qpos)
        passed = False
        nop = np.zeros(8)
        for _ in range(30):
            _, _, _, _, info = lt.env.step(nop)
            passed = passed or bool(info["ambench_verdict_pass"])
        assert passed, "can on drawer top did not satisfy the judge"
        world.set_qpos(frozen)
        _, _, _, _, info = lt.env.step(nop)
        assert info["ambench_verdict_pass"] is False
    finally:
        destroy = getattr(lt.env.scene_backend, "destroy", None)
        if destroy is not None:
            destroy()


def test_ndt_servo_holds_at_goal() -> None:
    """NDT: ee rows at the goal flip the verdict after the 100-step hold.

    Exercises the kinematic-base follow (fly to z = 7 m) and the DLS arm
    servo end to end — the controller path the other eight suites also use.
    """
    pytest.importorskip("genesis")
    import cloud_robotics_sim.runtime.main  # noqa: F401
    from cloud_robotics_sim.core.task_loader import load_task

    path = next((p for p in _task_paths() if _family(p) == "ndt"), None)
    if path is None:
        pytest.skip("ndt not compiled")
    lt = load_task(path)
    try:
        _, info = lt.reset_episode(seed=0)
        assert info["ambench_verdict_pass"] is False
        # 目标：ee_link 到 (1.77, 0, 7.0)；tcp 目标 = ee_link 目标（同帧）
        row = np.array([1.77, 0.0, 7.0, 1.0, 0.0, 0.0, 0.0, -1.0])
        passed = False
        for _ in range(400):
            _, _, _, _, info = lt.env.step(row)
            passed = passed or bool(info["ambench_verdict_pass"])
            if passed:
                break
        assert passed, "servo never held the ee at the NDT goal for 100 steps"
    finally:
        destroy = getattr(lt.env.scene_backend, "destroy", None)
        if destroy is not None:
            destroy()
