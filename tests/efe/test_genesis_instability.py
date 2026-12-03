"""Unit tests for the Genesis-side rfo divergence predicates.

The monitor is exercised with torch tensors and the ``RigidEntity`` surface it
reads, so no Genesis session is needed.  The Olympics engine smoke builds a
real venue and asserts that the monitor attaches there.
"""

from __future__ import annotations

import sys

import numpy as np
import pytest
import torch

from cloud_robotics_sim.runtime.genesis_instability import (
    MUJOCO_MAXVAL,
    RFO_MAX_SPEED,
    GenesisInstabilityMonitor,
    Instability,
    bad_index,
    check_arrays,
    first_nonfinite,
    free_lin_dofs,
)


class _Joint:
    """Stand-in for a Genesis RigidJoint with the fields the monitor reads."""

    def __init__(self, name: str, dofs: list[int], joint_type: int = 1) -> None:
        self.name = name
        self.dofs_idx_local = dofs
        self.n_dofs = len(dofs)
        self.type = joint_type


class _Entity:
    """Stand-in for a built Genesis RigidEntity."""

    def __init__(self, qpos, qvel, qacc, joints=None) -> None:
        self.qpos = torch.as_tensor(qpos, dtype=torch.float64)
        self.qvel = torch.as_tensor(qvel, dtype=torch.float64)
        self.qacc = None if qacc is None else torch.as_tensor(qacc, dtype=torch.float64)
        self.joints = (
            [_Joint("floating_base_joint", [0, 1, 2, 3, 4, 5])]
            if joints is None
            else joints
        )

    def get_qpos(self):
        """Current generalized positions."""
        return self.qpos

    def get_dofs_velocity(self):
        """Current generalized velocities."""
        return self.qvel

    def get_dofs_acc(self):
        """Acceleration of the last integrated step (None before one)."""
        return self.qacc


def test_bad_index_matches_mju_isbad() -> None:
    """The bad-number predicate is NaN or strictly beyond mjMAXVAL."""
    assert bad_index([0.0, 1.0]) is None
    assert bad_index([0.0, np.nan]) == 1
    assert bad_index([np.inf]) == 0
    assert bad_index([-np.inf]) == 0
    assert bad_index([MUJOCO_MAXVAL]) is None
    assert bad_index([MUJOCO_MAXVAL * 2]) == 0
    assert bad_index([-MUJOCO_MAXVAL * 2]) == 0


def test_first_nonfinite_flags_nan_and_inf() -> None:
    """The qpos guard is finiteness, not the mjMAXVAL bound."""
    assert first_nonfinite([0.0, 1e11]) is None
    assert first_nonfinite([0.0, np.nan]) == 1
    assert first_nonfinite([np.inf, 0.0]) == 0


def test_qpos_uses_finiteness_not_maxval() -> None:
    """A huge but finite qpos passes, matching rfo's explicit guard."""
    assert not check_arrays(qpos=[1e11]).unstable
    verdict = check_arrays(qpos=[0.0, np.nan])
    assert verdict.reason == "nonfinite_qpos"
    assert verdict.index == 1


def test_bad_qacc_reports_first_offending_dof() -> None:
    """The acceleration predicate mirrors mjWARN_BADQACC."""
    verdict = check_arrays(qacc=[0.0, 2e10, np.nan])
    assert verdict.reason == "bad_qacc"
    assert verdict.index == 1
    assert verdict.value == 2e10


def test_linear_speed_is_strictly_greater_than_threshold() -> None:
    """Exactly MAX_SPEED is accepted; anything above it diverges."""
    at_limit = [0.0, 0.0, RFO_MAX_SPEED]
    assert not check_arrays(qvel=at_limit, lin_dofs=[0, 1, 2]).unstable
    verdict = check_arrays(qvel=[0.0, 0.0, RFO_MAX_SPEED + 0.5], lin_dofs=[2])
    assert verdict.reason == "linear_speed"
    assert verdict.index == 2
    assert verdict.value == RFO_MAX_SPEED + 0.5


def test_linear_speed_needs_lin_dofs() -> None:
    """Without the base dof indices the speed predicate is skipped."""
    assert not check_arrays(qvel=[1e6]).unstable


def test_out_of_range_lin_dofs_raises() -> None:
    """A bad dof selection is a programming error, not a verdict."""
    with pytest.raises(ValueError, match="out of range"):
        check_arrays(qvel=[0.0], lin_dofs=[3])


def test_free_lin_dofs_prefers_the_rfo_joint_name() -> None:
    """The exporter's floating_base_joint wins over earlier free bodies."""
    joints = [
        _Joint("ball", [0, 1, 2, 3, 4, 5]),
        _Joint("floating_base_joint", [6, 7, 8, 9, 10, 11]),
    ]
    entity = _Entity([0.0], [0.0], [0.0], joints=joints)
    assert free_lin_dofs(entity) == [6, 7, 8]


def test_free_lin_dofs_falls_back_to_a_free_joint(monkeypatch) -> None:
    """Worlds without the expected name still find the base free joint."""

    class _JointType:
        FREE = 1

    class _Genesis:
        JOINT_TYPE = _JointType

    monkeypatch.setitem(sys.modules, "genesis", _Genesis)
    joints = [
        _Joint("hinge", [0], joint_type=0),
        _Joint("root", [3, 4, 5, 6, 7, 8], joint_type=1),
    ]
    entity = _Entity([0.0], [0.0], [0.0], joints=joints)
    assert free_lin_dofs(entity) == [3, 4, 5]


def test_free_lin_dofs_rejects_an_entity_without_a_free_joint() -> None:
    """No free joint means the monitor cannot be built."""
    entity = _Entity([0.0], [0.0], [0.0], joints=[_Joint("hinge", [0], 0)])
    with pytest.raises(ValueError, match="no free joint"):
        free_lin_dofs(entity)


def test_monitor_latches_the_first_reason() -> None:
    """The latch mirrors rfo's sticky self.unstable."""
    entity = _Entity(np.zeros(7), np.zeros(6), np.zeros(6))
    monitor = GenesisInstabilityMonitor(entity)
    assert monitor.lin_dofs == [0, 1, 2]
    assert not monitor.check().unstable

    entity.qacc = torch.tensor([0.0, np.nan, 0.0, 0.0, 0.0, 0.0])
    assert monitor.check().reason == "bad_qacc"
    entity.qacc = torch.zeros(6)
    assert monitor.check().reason == "bad_qacc"
    assert monitor.unstable

    monitor.reset()
    assert not monitor.check().unstable


def test_monitor_skips_acceleration_before_a_step() -> None:
    """get_dofs_acc is None after reset until the engine integrates."""
    entity = _Entity(np.zeros(7), np.zeros(6), None)
    monitor = GenesisInstabilityMonitor(entity)
    assert not monitor.check().unstable

    entity.qpos = torch.tensor([0.0, 0.0, np.inf, 0.0, 0.0, 0.0, 0.0])
    assert monitor.check().reason == "nonfinite_qpos"


def test_monitor_reads_the_base_dofs_for_speed() -> None:
    """Speed is read from the floating base's linear dofs, not every dof."""
    entity = _Entity(
        np.zeros(7),
        np.array([0.0, 0.0, 0.0, 1e6, 0.0, 0.0]),
        np.zeros(6),
    )
    monitor = GenesisInstabilityMonitor(entity)
    assert not monitor.check().unstable

    entity.qvel = torch.tensor([0.0, 0.0, RFO_MAX_SPEED + 1.0, 0.0, 0.0, 0.0])
    verdict = monitor.check()
    assert verdict.reason == "linear_speed"
    assert verdict.index == 2


def test_monitor_rejects_batched_state() -> None:
    """One monitor serves one environment; batch reads are ambiguous."""
    entity = _Entity(np.zeros((2, 7)), np.zeros((2, 6)), np.zeros((2, 6)))
    monitor = GenesisInstabilityMonitor(entity)
    with pytest.raises(ValueError, match="batched"):
        monitor.check()


class _StubScene:
    """Scene with just the world entity the Olympics task resolves."""

    def __init__(self) -> None:
        self.entities = {"world": object()}


class _FixedMonitor:
    """Monitor stand-in that always returns the same verdict."""

    def __init__(self, verdict: Instability) -> None:
        self.verdict = verdict

    def check(self) -> Instability:
        """Return the configured verdict."""
        return self.verdict


def test_olympics_task_publishes_and_terminates_on_divergence() -> None:
    """A divergence voids the attempt and is surfaced in task info."""
    from cloud_robotics_sim.core.task import TaskConfig
    from cloud_robotics_sim.runtime.efe import EfeOlympicsFunTask

    task = EfeOlympicsFunTask(TaskConfig(name="efe", max_episode_steps=5))
    task.reset(_StubScene(), None, 0)
    assert task._instability is None

    task._instability = _FixedMonitor(Instability("bad_qacc", 2, float("nan")))
    _reward, terminated, _truncated, info = task.step(None, None, np.zeros(1))
    assert terminated is True
    assert info["rfo_genesis_unstable"] is True
    assert info["rfo_genesis_unstable_reason"] == "bad_qacc"
    assert info["rfo_genesis_unstable_index"] == 2
    assert info["rfo_verdict_pass"] is False


def test_olympics_task_keeps_running_when_healthy() -> None:
    """A healthy step publishes False and does not terminate."""
    from cloud_robotics_sim.core.task import TaskConfig
    from cloud_robotics_sim.runtime.efe import EfeOlympicsFunTask

    task = EfeOlympicsFunTask(TaskConfig(name="efe", max_episode_steps=5))
    task.reset(_StubScene(), None, 0)
    task._instability = _FixedMonitor(Instability())

    _reward, terminated, _truncated, info = task.step(None, None, np.zeros(1))
    assert terminated is False
    assert info["rfo_genesis_unstable"] is False
