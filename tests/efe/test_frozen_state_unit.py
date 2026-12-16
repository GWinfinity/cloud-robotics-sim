"""Unit tests for the generic EFE frozen-state prototype.

These tests keep the lifecycle contract honest without Genesis or asset
mirrors: qpos/qvel restore order, suite hooks, nop-safe verdict keys and the
thin suite declarations that now delegate to :class:`EfeFrozenStateTask`.
"""

from __future__ import annotations

import inspect
import json
import logging
from types import SimpleNamespace

import numpy as np
import pytest

from cloud_robotics_sim.core.task import TaskConfig
from cloud_robotics_sim.runtime import efe, efe_judge
from cloud_robotics_sim.runtime.efe import (
    EfeDexhandTask,
    EfeDjxTask,
    EfeDtbTask,
    EfeFrozenStateTask,
    EfeHbTask,
    EfeKinderTask,
    EfeLiberoMaxTask,
    EfeOlympicsFunTask,
    EfePredicateTask,
    EfeRobocasaTask,
    EfeRobotwin2Task,
)


class _World:
    def __init__(self) -> None:
        self.qpos: np.ndarray | None = None
        self.qvel: np.ndarray | None = None
        self.calls: list[str] = []

    def set_qpos(self, qpos: np.ndarray) -> None:
        self.qpos = np.asarray(qpos, dtype=float)
        self.calls.append("qpos")

    def set_qvel(self, qvel: np.ndarray) -> None:
        self.qvel = np.asarray(qvel, dtype=float)
        self.calls.append("qvel")

    def get_qpos(self) -> np.ndarray:
        assert self.qpos is not None
        return self.qpos


class _ProbeTask(EfeFrozenStateTask):
    verdict_keys = ("probe_pass",)

    def __init__(self, config: TaskConfig, world: dict | None = None) -> None:
        super().__init__(config, world=world)
        self.events: list[object] = []

    def _before_frozen_state(self, scene, robot, info: dict) -> None:
        self.events.append(("before", dict(info)))

    def _after_frozen_state(self, scene, robot, info: dict) -> None:
        world = self._world(scene)
        qpos = None if world.qpos is None else world.qpos.copy()
        qvel = None if world.qvel is None else world.qvel.copy()
        self.events.append(("after", qpos, qvel))
        info["reset_seen"] = True

    def _after_step(
        self, scene, robot, action, info: dict, terminated: bool, truncated: bool
    ) -> bool:
        self.events.append(("step", dict(info)))
        return terminated


class _VerdictOverrideTask(_ProbeTask):
    def _after_step(
        self, scene, robot, action, info: dict, terminated: bool, truncated: bool
    ) -> bool:
        super()._after_step(scene, robot, action, info, terminated, truncated)
        info["probe_pass"] = True
        return True


def _config() -> TaskConfig:
    return TaskConfig(name="efe", max_episode_steps=10)


def _frozen_files(tmp_path):
    qpos = np.array([0.1, 0.2, 0.3])
    qvel = np.array([0.4, 0.5])
    qpos_path = tmp_path / "qpos.npy"
    qvel_path = tmp_path / "qvel.npy"
    np.save(qpos_path, qpos)
    np.save(qvel_path, qvel)
    return qpos, qvel, str(qpos_path), str(qvel_path)


def test_frozen_state_lifecycle_order_and_verdict(tmp_path) -> None:
    """Apply qpos/qvel between hooks and keep the verdict nop-safe."""
    qpos, qvel, qpos_path, qvel_path = _frozen_files(tmp_path)
    world = _World()
    scene = SimpleNamespace(entities={"world": world})
    task = _ProbeTask(_config(), world={"qpos_path": qpos_path, "qvel_path": qvel_path})

    info = task.reset(scene, None, seed=7)

    assert task.events[0] == ("before", {"task": "efe", "seed": 7})
    assert task.events[1][0] == "after"
    np.testing.assert_allclose(task.events[1][1], qpos)
    np.testing.assert_allclose(task.events[1][2], qvel)
    np.testing.assert_allclose(world.qpos, qpos)
    np.testing.assert_allclose(world.qvel, qvel)
    assert world.calls == ["qpos", "qvel"]
    assert info["reset_seen"] is True
    assert info["probe_pass"] is False

    reward, terminated, truncated, step_info = task.step(scene, None, np.zeros(1))

    assert reward == 0.0
    assert terminated is False
    assert truncated is False
    assert step_info["probe_pass"] is False
    assert task.events[-1][0] == "step"
    assert task.step_count == 1


def test_step_hook_can_override_verdict_and_terminate() -> None:
    """The step hook may publish a real verdict and force termination."""
    world = _World()
    scene = SimpleNamespace(entities={"world": world})
    task = _VerdictOverrideTask(_config(), world={})

    task.reset(scene, None, seed=0)
    _, terminated, _, info = task.step(scene, None, np.zeros(1))

    assert terminated is True
    assert info["probe_pass"] is True


def test_missing_world_names_the_suite_class() -> None:
    """A missing world entity must identify the concrete suite class."""
    task = EfeKinderTask(_config(), world={}, kinder={})
    with pytest.raises(KeyError, match="EfeKinderTask"):
        task.reset(SimpleNamespace(entities={}), None, seed=0)


def test_kinder_is_a_thin_frozen_state_declaration(tmp_path) -> None:
    """KinDER keeps only its block and verdict key, delegating the lifecycle."""
    qpos, qvel, qpos_path, qvel_path = _frozen_files(tmp_path)
    world = _World()
    scene = SimpleNamespace(entities={"world": world})
    task = EfeKinderTask(
        _config(),
        world={"qpos_path": qpos_path, "qvel_path": qvel_path},
        kinder={"env_id": "KinderTest"},
    )

    assert task._world_cfg["qpos_path"] == qpos_path
    assert task._kinder == {"env_id": "KinderTest"}
    info = task.reset(scene, None, seed=0)
    np.testing.assert_allclose(world.qpos, qpos)
    np.testing.assert_allclose(world.qvel, qvel)
    assert info["kinder_verdict_pass"] is False

    _, _, _, step_info = task.step(scene, None, np.zeros(1))
    assert step_info["kinder_verdict_pass"] is False


def test_dtb_goal_latch_advances_through_hooks() -> None:
    """DTB advances every satisfiable goal in one step, then latches."""
    world = _World()
    scene = SimpleNamespace(entities={"world": world})
    task = EfeDtbTask(
        _config(),
        world={},
        dtb={"goals": [[0, 0, 0, 1, 0, 0, 0], [1, 1, 1, 1, 0, 0, 0]]},
    )
    task._goal_reached = lambda scene: True  # type: ignore[method-assign]

    info = task.reset(scene, None, seed=0)
    assert info["dtb_goals_reached"] == 0

    _, _, _, info = task.step(scene, None, np.zeros(1))
    assert info["dtb_goals_reached"] == 2
    _, _, _, info = task.step(scene, None, np.zeros(1))
    assert info["dtb_goals_reached"] == 2


def test_djx_hook_publishes_success_and_forces_terminal() -> None:
    """DexJoCo's family latch publishes success and forces termination."""
    world = _World()
    scene = SimpleNamespace(entities={"world": world})
    task = EfeDjxTask(_config(), world={}, djx={"family": "test"})

    info = task.reset(scene, None, seed=0)
    assert info["djx_success"] is False

    task._step_family = lambda scene: True  # type: ignore[method-assign]
    task._failure = True
    _, terminated, _, info = task.step(scene, None, np.zeros(1))

    assert terminated is True
    assert info["djx_success"] is True


def test_robotwin2_controller_hook_restores_named_joints(tmp_path, monkeypatch) -> None:
    """RoboTwin-2 restores both frozen halves through the controller hook."""
    monkeypatch.setattr(efe, "_REPO_ROOT", tmp_path)
    (tmp_path / "meta.json").write_text(
        json.dumps({"robot_qpos_names": ["arm/j1", "arm/j2"]}),
        encoding="utf-8",
    )
    np.save(tmp_path / "robot_qpos.npy", np.array([0.25, 0.5]))
    qpos = np.array([1.0])
    qvel = np.array([2.0])
    np.save(tmp_path / "qpos.npy", qpos)
    np.save(tmp_path / "qvel.npy", qvel)

    class _Joint:
        def __init__(self) -> None:
            self.value: float | None = None

        def set_qpos(self, value: float) -> None:
            self.value = value

    joints = {"j1": _Joint(), "j2": _Joint()}
    robot = SimpleNamespace(joints=joints)
    world = _World()
    scene = SimpleNamespace(entities={"world": world})
    task = EfeRobotwin2Task(
        _config(),
        world={
            "qpos_path": str(tmp_path / "qpos.npy"),
            "qvel_path": str(tmp_path / "qvel.npy"),
            "meta_path": "meta.json",
            "robot_qpos_path": "robot_qpos.npy",
        },
        robotwin2={},
    )

    info = task.reset(scene, robot, seed=0)

    np.testing.assert_allclose(world.qpos, qpos)
    np.testing.assert_allclose(world.qvel, qvel)
    assert joints["j1"].value == pytest.approx(0.25)
    assert joints["j2"].value == pytest.approx(0.5)
    assert info["robotwin2_verdict_pass"] is False

    _, _, _, step_info = task.step(scene, robot, np.zeros(1))
    assert step_info["robotwin2_verdict_pass"] is False


def test_frozen_suites_only_use_prototype_lifecycle() -> None:
    """Step 6 invariant: suites declare hooks, not their own reset/step."""
    overrides = []
    for name, cls in inspect.getmembers(efe, inspect.isclass):
        if cls is EfeFrozenStateTask or not issubclass(cls, EfeFrozenStateTask):
            continue
        if cls.__module__ != efe.__name__:
            continue
        if "reset" in cls.__dict__ or "step" in cls.__dict__:
            overrides.append(name)
    assert overrides == [], f"frozen-state suites still override lifecycle: {overrides}"


def test_predicate_suite_only_uses_prototype_lifecycle() -> None:
    """LIBERO-MAX declares an event hook, not its own reset/step."""
    assert "reset" not in EfeLiberoMaxTask.__dict__
    assert "step" not in EfeLiberoMaxTask.__dict__
    assert "_reset_predicate" in EfeLiberoMaxTask.__dict__
    assert "_after_step" in EfeLiberoMaxTask.__dict__
    assert issubclass(EfeLiberoMaxTask, EfePredicateTask)


def test_robocasa_qpos_overrides_go_through_prepare_hook(tmp_path) -> None:
    """RoboCasa's per-joint overrides are a prototype qpos hook now."""
    (tmp_path / "meta.json").write_text(
        json.dumps(
            {
                "joints": [
                    {"name": "j0", "type": "hinge"},
                    {"name": "j1", "type": "hinge"},
                ]
            }
        ),
        encoding="utf-8",
    )
    np.save(tmp_path / "qpos.npy", np.array([0.1, 0.2, 0.3]))
    world = _World()
    task = EfeRobocasaTask(
        _config(),
        world={
            "qpos_path": str(tmp_path / "qpos.npy"),
            "meta_path": str(tmp_path / "meta.json"),
            "qpos_overrides": {"j1": 0.9},
        },
    )

    info = task.reset(SimpleNamespace(entities={"world": world}), None, seed=0)

    np.testing.assert_allclose(world.qpos, np.array([0.1, 0.9, 0.3]))
    assert info["rc_appliance"] == {}
    assert info["rc_timer"] == {}


def test_hb_step_reward_hook_forwards_dense_reward() -> None:
    """HB's dense reward replaces the neutral EFE reward via the hook."""
    world = _World()
    scene = SimpleNamespace(entities={"world": world})
    task = EfeHbTask(
        _config(),
        world={},
        hb={"task_state": {}, "success_bar": 1.0},
    )
    task.reset(scene, None, seed=0)
    task._apply_targets = lambda scene, action: None  # type: ignore[method-assign]
    task._reward = lambda scene: (0.5, {"detail": 1})  # type: ignore[method-assign]
    task._check_terminated = lambda scene: False  # type: ignore[method-assign]

    reward, terminated, _, info = task.step(scene, None, np.zeros(1))

    assert reward == pytest.approx(0.5)
    assert terminated is False
    assert info["hb"]["reward_sum"] == pytest.approx(0.5)
    assert info["hb"]["success"] is False

    reward, _, _, info = task.step(scene, None, np.zeros(1))
    assert reward == pytest.approx(0.5)
    assert info["hb"]["reward_sum"] == pytest.approx(1.0)
    assert info["hb"]["success"] is True


_JUDGE_CASES = [
    (EfeOlympicsFunTask, "olympics", "rfo_verdict_pass", "OlympicsJudgeBridge"),
    (EfeDexhandTask, "dexhand", "dexhand_verdict_pass", "DexhandJudgeBridge"),
]


class _FakeJudgeBridge:
    """Stand-in judge bridge recording construction without spawning a process."""

    instances: list[tuple[str, str]] = []

    def __init__(self, sim_dir: str, instance: str) -> None:
        type(self).instances.append((sim_dir, instance))


@pytest.mark.parametrize(
    ("task_cls", "suite", "verdict_key", "bridge_attr"), _JUDGE_CASES
)
def test_optional_judge_missing_venv_warns_once_and_stays_nop_safe(
    tmp_path, monkeypatch, caplog, task_cls, suite, verdict_key, bridge_attr
) -> None:
    """Opted in without the optional venv: warn once, never spawn, stay False."""
    missing = tmp_path / "missing-venv" / "python.exe"
    monkeypatch.setenv(efe_judge.ENABLE_ENV, "1")
    monkeypatch.setitem(efe_judge.VENV_PYTHON, suite, missing)
    monkeypatch.setattr(efe_judge, "_WARNED_MISSING", set())

    def _forbid_popen(*args, **kwargs):
        raise AssertionError("missing optional venv must not spawn a subprocess")

    monkeypatch.setattr(efe_judge.subprocess, "Popen", _forbid_popen)
    scene = SimpleNamespace(entities={"world": _World()})

    with caplog.at_level(logging.WARNING, logger=efe_judge.__name__):
        for _ in range(2):
            task = task_cls(
                _config(),
                world={
                    "sim_dir": "assets/x/sim",
                    "instance": "assets/x/instance.json",
                },
            )
            info = task.reset(scene, None, seed=0)
            assert info[verdict_key] is False
            _, terminated, _, step_info = task.step(scene, None, np.zeros(3))
            assert terminated is False
            assert step_info[verdict_key] is False

    assert efe_judge.judge_enabled()
    assert not efe_judge.judge_available(suite)
    records = [r for r in caplog.records if r.name == efe_judge.__name__]
    assert len(records) == 1
    assert suite in records[0].getMessage()
    assert str(missing) in records[0].getMessage()


@pytest.mark.parametrize(
    ("task_cls", "suite", "verdict_key", "bridge_attr"), _JUDGE_CASES
)
def test_optional_judge_disabled_by_default_is_silent(
    tmp_path, monkeypatch, caplog, task_cls, suite, verdict_key, bridge_attr
) -> None:
    """Without the opt-in flag, a missing venv stays silent and nop-safe."""
    monkeypatch.delenv(efe_judge.ENABLE_ENV, raising=False)
    monkeypatch.setitem(
        efe_judge.VENV_PYTHON, suite, tmp_path / "missing-venv" / "python.exe"
    )
    monkeypatch.setattr(efe_judge, "_WARNED_MISSING", set())
    scene = SimpleNamespace(entities={"world": _World()})

    with caplog.at_level(logging.WARNING, logger=efe_judge.__name__):
        task = task_cls(
            _config(),
            world={"sim_dir": "assets/x/sim", "instance": "assets/x/instance.json"},
        )
        info = task.reset(scene, None, seed=0)
        _, terminated, _, step_info = task.step(scene, None, np.zeros(3))

    assert info[verdict_key] is False
    assert terminated is False
    assert step_info[verdict_key] is False
    assert task._judge is None
    assert not efe_judge.judge_available(suite)
    assert [r for r in caplog.records if r.name == efe_judge.__name__] == []


@pytest.mark.parametrize(
    ("task_cls", "suite", "verdict_key", "bridge_attr"), _JUDGE_CASES
)
def test_optional_judge_present_venv_opens_bridge(
    tmp_path, monkeypatch, task_cls, suite, verdict_key, bridge_attr
) -> None:
    """With the opt-in flag and venv present, the task opens the suite bridge."""
    fake_python = tmp_path / "python.exe"
    fake_python.touch()
    monkeypatch.setenv(efe_judge.ENABLE_ENV, "1")
    monkeypatch.setitem(efe_judge.VENV_PYTHON, suite, fake_python)
    monkeypatch.setattr(efe_judge, "_WARNED_MISSING", set())
    _FakeJudgeBridge.instances = []
    monkeypatch.setattr(efe_judge, bridge_attr, _FakeJudgeBridge)
    scene = SimpleNamespace(entities={"world": _World()})

    task = task_cls(
        _config(),
        world={"sim_dir": "assets/x/sim", "instance": "assets/x/instance.json"},
    )
    info = task.reset(scene, None, seed=0)

    assert efe_judge.judge_available(suite)
    assert isinstance(task._judge, _FakeJudgeBridge)
    assert info[verdict_key] is False
    assert len(_FakeJudgeBridge.instances) == 1
