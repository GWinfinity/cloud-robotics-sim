"""GenesisArmSink 单测：原语语义、状态机、工作空间拒绝、loop 集成。离线。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

_CORE_DIR = Path(__file__).resolve().parents[1] / "core"
if str(_CORE_DIR) not in sys.path:
    sys.path.insert(0, str(_CORE_DIR))

from freefall_genesis.arm import (  # noqa: E402
    APPROACH_HEIGHT_M,
    GRASP_OFFSET_M,
    ArmError,
    GenesisArmSink,
)
from freefall_genesis.gate import ObjectInfo, SafetyGate  # noqa: E402
from freefall_genesis.host import EpisodeHost  # noqa: E402
from freefall_genesis.vendor.providers.fake import FakeProvider  # noqa: E402

from conftest import StaticFrameSource, make_frame  # noqa: E402

pytestmark = pytest.mark.asyncio


class FakeLink:
    def __init__(self, pos=(0.0, 0.0, 0.0)):
        self._pos = np.asarray(pos, dtype=np.float64)

    def get_pos(self):
        return self._pos.copy()

    def set_pos(self, pos):
        self._pos = np.asarray(pos, dtype=np.float64)


class FakeArm:
    """IK 恒等（目标 dof 值 = init），只记录 control 调用。"""

    def __init__(self, n_dofs: int = 5):
        self.qpos = np.zeros(n_dofs, dtype=np.float64)
        self.control_calls: list[tuple[list[int], np.ndarray]] = []

    def get_qpos(self):
        return self.qpos.copy()

    def inverse_kinematics(self, *, link, pos, quat, dofs_idx_local, init_qpos=None):
        del link, pos, quat
        out = self.qpos.copy()
        if init_qpos is not None:
            init = np.asarray(init_qpos, dtype=np.float64).reshape(-1)
            # genesis 1.5.1 语义：init_qpos 为全长，按 dofs_idx_local 取种子
            out[list(dofs_idx_local)] = init[list(dofs_idx_local)]
        return out

    def control_dofs_position(self, values, dofs_idx_local=None):
        values = np.asarray(values, dtype=np.float64).reshape(-1)
        self.qpos[list(dofs_idx_local)] = values
        self.control_calls.append((list(dofs_idx_local), values.copy()))


class FakeStepper:
    def __init__(self):
        self.steps = 0

    def step(self):
        self.steps += 1


def make_sink(positions=None, workspace=None, n_dofs=5):
    arm = FakeArm(n_dofs=n_dofs)
    link = FakeLink()
    sink = GenesisArmSink(
        arm=arm,
        arm_dofs=(0, 1, 2),
        gripper_dofs=(3, 4),
        grasp_link=link,
        joint_limits=np.array([(-2.9, 2.9)] * n_dofs, dtype=np.float64),
        gripper_limits=(0.0, 0.04),
        stepper=FakeStepper(),
        ticks_per_control=2,
        object_pos=(
            (lambda name: positions.get(name)) if positions is not None else None
        ),
        workspace=workspace,
    )
    return sink, arm, link


def cmd(line):
    from freefall_genesis.grammar import parse_line

    parsed = parse_line(line)
    assert parsed is not None and parsed.ok
    return parsed


class TestMoveAndGrip:
    async def test_move_target(self):
        sink, arm, _ = make_sink()
        await sink.emit(cmd("move 0.1 0 0.05"))
        assert sink.last_receipt.target_pos == pytest.approx((0.1, 0.0, 0.05))
        assert sink.last_receipt.steps == 2
        assert sink.stepper.steps == 2
        dofs, values = arm.control_calls[-1]
        assert dofs == [0, 1, 2]

    async def test_grip_close_open(self):
        sink, arm, _ = make_sink()
        await sink.emit(cmd("grip close"))
        assert arm.control_calls[-1][0] == [3, 4]
        assert np.allclose(arm.control_calls[-1][1], 0.0)
        await sink.emit(cmd("grip open"))
        assert np.allclose(arm.control_calls[-1][1], 0.04)

    async def test_workspace_denial(self):
        sink, _, _ = make_sink(workspace=((-1, -1, -1), (0.05, 0.05, 0.05)))
        with pytest.raises(ArmError, match="outside workspace"):
            await sink.emit(cmd("move 0.1 0 0"))

    async def test_joint_clamp_recorded(self):
        sink, arm, _ = make_sink()
        # IK 恒等时 dofs 保持 init=0，clamp 不触发；注入超界 solver 目标不可行，
        # 这里直接验证 limits 内目标不标 clamp
        await sink.emit(cmd("move 0.1 0 0"))
        assert sink.last_receipt.clamped is False


class TestPickPlace:
    async def test_pick_sequence(self):
        sink, arm, _ = make_sink(positions={"cup": np.array([0.3, 0.0, 0.1])})
        await sink.emit(cmd("pick cup"))
        assert sink.held_object == "cup"
        # 1 open + approach + descend + close + lift = 5 次 control
        assert len(arm.control_calls) == 5
        assert sink.stepper.steps == 5 * 2
        targets = [c for c in arm.control_calls]
        assert targets[1][0] == [0, 1, 2]  # approach

    async def test_pick_descend_height(self):
        sink, arm, _ = make_sink(positions={"cup": np.array([0.3, 0.0, 0.1])})
        await sink.emit(cmd("pick cup"))
        # descend 目标 = 物体上方 GRASP_OFFSET：由 _goto 的 pos 参数决定，
        # 这里通过 receipt 链验证最后一次 move 是 lift（同 approach 高度）
        assert sink.last_receipt.target_pos == pytest.approx(
            (0.3, 0.0, 0.1 + APPROACH_HEIGHT_M)
        )

    async def test_grasp_height_constants(self):
        assert GRASP_OFFSET_M == 0.02

    async def test_double_pick_rejected(self):
        sink, _, _ = make_sink(positions={"cup": np.zeros(3), "bowl": np.ones(3)})
        await sink.emit(cmd("pick cup"))
        with pytest.raises(ArmError, match="already holding"):
            await sink.emit(cmd("pick bowl"))

    async def test_place_requires_holding(self):
        sink, _, _ = make_sink(positions={"tray": np.ones(3)})
        with pytest.raises(ArmError, match="not holding"):
            await sink.emit(cmd("place cup tray"))

    async def test_place_sequence_clears_hold(self):
        sink, _, _ = make_sink(
            positions={"cup": np.zeros(3), "tray": np.array([0.5, 0.0, 0.1])}
        )
        await sink.emit(cmd("pick cup"))
        await sink.emit(cmd("place cup tray"))
        assert sink.held_object is None

    async def test_pick_without_resolver(self):
        sink, _, _ = make_sink(positions=None)
        with pytest.raises(ArmError, match="no object position resolver"):
            await sink.emit(cmd("pick cup"))


class TestStickGrasp:
    """粘抓随动：pick 后物体跟随末端；place 释放后不再随动。"""

    def _sink_with_teleport(self):
        positions = {
            "cup": np.array([0.3, 0.0, 0.1]),
            "tray": np.array([0.5, 0.0, 0.1]),
        }
        teleports: list[tuple[str, np.ndarray]] = []
        sink, arm, link = make_sink(positions=positions)
        sink.object_teleport = lambda name, pos: teleports.append(
            (name, np.asarray(pos))
        )
        return sink, teleports, link

    async def test_pick_syncs_object_to_eef(self):
        sink, teleports, link = self._sink_with_teleport()
        link.set_pos((0.0, 0.0, 0.0))
        await sink.emit(cmd("pick cup"))
        assert teleports, "pick 后应有随动传送"
        # 随动位置 = 末端当前位姿 + 抓取偏移（cup 原 pos - grasp pos）
        name, pos = teleports[-1]
        assert name == "cup"
        grasp_now = np.asarray(link.get_pos()).reshape(3)
        assert pos == pytest.approx(grasp_now + np.array([0.3, 0.0, 0.1]))

    async def test_place_stops_syncing(self):
        sink, teleports, _ = self._sink_with_teleport()
        await sink.emit(cmd("pick cup"))
        n_after_pick = len(teleports)
        await sink.emit(cmd("place cup tray"))
        # place 的 approach/descend 持物跟随（+2），释放后的 retreat 不再随动。
        # 精确跟随位置由真实引擎的 harness 运行验证（FakeLink 不随 IK 运动）。
        assert len(teleports) == n_after_pick + 2
        assert teleports[-1][0] == "cup"
        assert sink.held_object is None


class TestLiveSinkLoopIntegration:
    def _host(self, sink, scripts):
        objects = {
            "cup": ObjectInfo("cup"),
            "tray": ObjectInfo("tray", receptacle=True),
        }
        return EpisodeHost(
            frames=StaticFrameSource(make_frame()),
            sink=sink,
            gate=SafetyGate(objects=objects, autonomous=True),
        ), FakeProvider(script=scripts)

    async def test_live_episode(self):
        sink, arm, _ = make_sink(
            positions={"cup": np.zeros(3), "tray": np.array([0.4, 0, 0.1])}
        )
        host, provider = self._host(sink, 'pick cup\nplace cup tray\ndone "sorted"')
        result = await host.episode("put cup on tray", provider)
        assert result.done
        executed = [s.command.verb for s in result.steps if s.executed]
        assert executed == ["pick", "place"]
        assert sink.held_object is None
        assert sink.stepper.steps > 0

    async def test_sink_refusal_is_deny(self):
        # manifest 有 cup 但没 resolver：门放行，sink 拒绝 → deny 终止
        sink, _, _ = make_sink(positions=None)
        host, provider = self._host(sink, 'pick cup\ndone "x"')
        result = await host.episode("t", provider)
        assert not result.done
        assert result.steps[0].assessment.by_rule == "sink"
        assert not result.steps[0].executed
