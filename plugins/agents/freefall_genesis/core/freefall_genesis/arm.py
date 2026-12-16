"""GenesisArmSink：命令 → 真实臂控制的 live sink（Phase 1）。

duck-typed 依赖（不 import uni-robot-agent，契约与 uni_robot 插件的
BuiltArm 对齐）：

- arm.get_qpos() → (N,) 关节角
- arm.inverse_kinematics(link=..., pos=(3,), quat=(4,)|None,
  dofs_idx_local=..., init_qpos=...) → 全量 qpos（genesis 语义）
- arm.control_dofs_position(values, dofs_idx_local=...)
- grasp_link.get_pos() → 末端世界坐标
- stepper.step() → 推进一个物理步

安全设计（呼应仓库安全要求，纵深防御——门之后还有一层）：
- 世界工作空间边界：IK 解算前先验目标末端位置，越界即拒（ArmError）。
- 关节限位：IK 目标一律 clip 进 limits，越限量记录在 receipt。
- 持物状态机：pick 前必须空爪、place 前必须持物，否则拒绝。
- sink 抛出的 ArmError 由 loop 捕获并记为 deny，episode 继续不下去。

pick/place 是简单顶抓原语序列（接近→下降→抓/放→提升），正式抓取策略
（6D 抓取、力控）属于后续迭代，不在本 sink 内实现。
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from .grammar import Command

APPROACH_HEIGHT_M = 0.15
GRASP_OFFSET_M = 0.02
PLACE_HEIGHT_M = 0.03


class ArmError(RuntimeError):
    """执行端拒绝（世界越界、状态机冲突、无解析器）。由 loop 记为 deny。"""


@dataclass
class ArmReceipt:
    """最近一次 emit 的执行回执（测试与遥测可读）。"""

    verb: str = ""
    target_pos: tuple[float, ...] | None = None
    clamped: bool = False
    steps: int = 0
    detail: str = ""


@dataclass
class GenesisArmSink:
    arm: object
    arm_dofs: tuple[int, ...]
    gripper_dofs: tuple[int, ...]
    grasp_link: object
    joint_limits: np.ndarray  # (N, 2)
    gripper_limits: tuple[float, float]  # (close, open) 各 gripper dof 的目标标量
    stepper: object  # duck: step()
    ticks_per_control: int = 2
    converge_tol: float | None = None
    max_ticks: int = 300
    object_pos: Callable[[str], np.ndarray | None] | None = None
    object_teleport: Callable[[str, np.ndarray], None] | None = None
    workspace: tuple[tuple[float, float, float], tuple[float, float, float]] | None = (
        None
    )
    last_receipt: ArmReceipt = field(default_factory=ArmReceipt, init=False)
    held_object: str | None = field(default=None, init=False)
    _held_offset: np.ndarray | None = field(default=None, init=False, repr=False)

    async def emit(self, cmd: Command) -> None:
        if cmd.verb == "move":
            self._move(np.array([float(v) for v in cmd.args], dtype=np.float64))
        elif cmd.verb == "grip":
            self._grip(str(cmd.args[0]) == "close")
        elif cmd.verb == "pick":
            self._pick(str(cmd.args[0]))
        elif cmd.verb == "place":
            self._place(str(cmd.args[0]), str(cmd.args[1]))
        else:
            raise ArmError(f"unsupported verb for live sink: {cmd.verb}")

    # ---- primitives ----

    def _move(self, delta: np.ndarray) -> None:
        cur = np.asarray(self.grasp_link.get_pos(), dtype=np.float64).reshape(3)
        self._goto(cur + delta, detail=f"move {np.round(delta, 3).tolist()}")

    def _grip(self, close: bool) -> None:
        target = self.gripper_limits[0] if close else self.gripper_limits[1]
        self.arm.control_dofs_position(
            np.full(len(self.gripper_dofs), target, dtype=np.float64),
            dofs_idx_local=list(self.gripper_dofs),
        )
        self._tick()
        self.last_receipt = ArmReceipt("grip", detail="close" if close else "open")

    def _pick(self, obj: str) -> None:
        if self.held_object is not None:
            raise ArmError(f"already holding {self.held_object}")
        pos = self._resolve(obj)
        self._grip_open_only()
        self._goto(pos + np.array([0.0, 0.0, APPROACH_HEIGHT_M]), detail="approach")
        self._goto(
            pos + np.array([0.0, 0.0, GRASP_OFFSET_M]),
            detail="descend",
        )
        # 粘抓（stick grasp）：genesis 无原生抓取附着，靠接触物理不可靠；
        # 记录物体-末端相对偏移，闭合后随动传送。调用方注入 object_teleport。
        grasp_pos = np.asarray(self.grasp_link.get_pos(), dtype=np.float64).reshape(3)
        self._held_offset = pos - grasp_pos
        self._grip(True)
        self.held_object = obj
        self._sync_holding()
        self._goto(pos + np.array([0.0, 0.0, APPROACH_HEIGHT_M]), detail="lift")
        self.last_receipt.detail = f"pick {obj}"

    def _place(self, obj: str, target: str) -> None:
        if self.held_object != obj:
            raise ArmError(
                "not holding that object"
                if self.held_object is None
                else f"holding {self.held_object}"
            )
        pos = self._resolve(target)
        self._goto(pos + np.array([0.0, 0.0, APPROACH_HEIGHT_M]), detail="approach")
        self._goto(pos + np.array([0.0, 0.0, PLACE_HEIGHT_M]), detail="descend")
        self._grip(False)
        self.held_object = None  # 先释放再后撤，避免把物体带回
        self._held_offset = None
        self._goto(pos + np.array([0.0, 0.0, APPROACH_HEIGHT_M]), detail="retreat")
        self.last_receipt.detail = f"place {obj} {target}"

    def _sync_holding(self) -> None:
        """持物随动：把被持物体传送到 末端位姿 + 抓取时刻记录的偏移。"""
        if self.held_object is None or self._held_offset is None:
            return
        if self.object_teleport is None:
            return
        grasp_pos = np.asarray(self.grasp_link.get_pos(), dtype=np.float64).reshape(3)
        self.object_teleport(self.held_object, grasp_pos + self._held_offset)

    # ---- internals ----

    def _resolve(self, name: str) -> np.ndarray:
        if self.object_pos is None:
            raise ArmError("no object position resolver configured")
        pos = self.object_pos(name)
        if pos is None:
            raise ArmError(f"unknown object position: {name}")
        return np.asarray(pos, dtype=np.float64).reshape(3)

    def _grip_open_only(self) -> None:
        target = self.gripper_limits[1]
        self.arm.control_dofs_position(
            np.full(len(self.gripper_dofs), target, dtype=np.float64),
            dofs_idx_local=list(self.gripper_dofs),
        )
        self._tick()

    def _goto(self, pos: np.ndarray, detail: str) -> None:
        if self.workspace is not None:
            lo, hi = (
                np.asarray(b, dtype=np.float64).reshape(3) for b in self.workspace
            )
            if np.any(pos < lo) or np.any(pos > hi):
                raise ArmError(f"target {np.round(pos, 3).tolist()} outside workspace")
        qpos = np.asarray(self.arm.get_qpos(), dtype=np.float64).reshape(-1)
        solved = self.arm.inverse_kinematics(
            link=self.grasp_link,
            pos=tuple(pos),
            quat=None,
            dofs_idx_local=list(self.arm_dofs),
            init_qpos=qpos,  # 1.5.1 语义：全长 qpos，由 dofs_idx_local 选解算列
        )
        solved = np.asarray(solved, dtype=np.float64).reshape(-1)
        target = solved[list(self.arm_dofs)].copy()
        lo_lim = self.joint_limits[list(self.arm_dofs), 0]
        hi_lim = self.joint_limits[list(self.arm_dofs), 1]
        clamped_arr = np.clip(target, lo_lim, hi_lim)
        self.arm.control_dofs_position(clamped_arr, dofs_idx_local=list(self.arm_dofs))
        ticks = self._tick_to_convergence(pos)
        self._sync_holding()
        self.last_receipt = ArmReceipt(
            "move",
            target_pos=tuple(float(v) for v in pos),
            clamped=bool(np.any(clamped_arr != target)),
            steps=ticks,
            detail=detail,
        )

    def _tick_to_convergence(self, target: np.ndarray) -> int:
        """步进并（可选）等待末端收敛到目标。返回实际步数。

        ``converge_tol=None`` 时保持固定 ``ticks_per_control`` 步的旧行为
        （测试/开环场景）；否则每步校验 |eef - target|，收敛或达
        ``max_ticks`` 即停。
        """
        ticks = 0
        for _ in range(self.ticks_per_control):
            self.stepper.step()
            ticks += 1
        if self.converge_tol is None:
            return ticks
        for _ in range(self.max_ticks):
            eef = np.asarray(self.grasp_link.get_pos(), dtype=np.float64).reshape(3)
            if np.linalg.norm(eef - target) <= self.converge_tol:
                break
            self.stepper.step()
            ticks += 1
        return ticks

    def _tick(self) -> None:
        for _ in range(self.ticks_per_control):
            self.stepper.step()
