"""AM-Bench success predicates, evaluated each control step.

World-state reads go through :class:`AmbenchWorldState`, a thin scalar
shim over the Genesis world entity (mechanism joints / free bodies) and
the FA-Hexa robot entity (tcp pose, gripper width) — same pattern as
``runtime/robolab_judge`` but AM-Bench's criteria are simple enough to
keep one module.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


class AmbenchJudgeError(Exception):
    """A judge spec is structurally invalid (data defect — fail loudly)."""


@dataclass
class AmbenchWorldState:
    """Scalar reads over the live Genesis world + FA-Hexa entities.

    Free bodies are read from the world qpos/qvel vector via the
    ``qpos_names`` table (``"{body}.x"…"qw"`` labels); static bodies
    (socket) carry their frozen pose in the meta ``objects`` table.
    """

    world: Any  #: Genesis backend wrapper for the whole-world MJCF asset
    robot: Any  #: FA-Hexa embodiment ( exposes .entity )
    meta: dict[str, Any]

    def __post_init__(self) -> None:
        """Index free-body qpos slices from the ``qpos_names`` table."""
        names = list(self.meta.get("qpos_names") or [])
        mech_n = len(self.meta.get("joints") or {})
        self._free_qpos: dict[str, int] = {}
        # 自由体 7 元组（pos+quat xyzw）连续存放，按标签分组
        i = mech_n
        while i < len(names):
            body = str(names[i]).split(".")[0]
            if f"{body}.x" in names[i:] and f"{body}.qw" in names:
                self._free_qpos[body] = i
            i += 1

    def joint_qpos(self, name: str) -> float:
        idx = int(self.meta.get("joints", {}).get(name, -1))
        if idx < 0:
            raise AmbenchJudgeError(f"meta 缺机构关节 {name!r}")
        qpos = np.asarray(self.world.get_qpos(), dtype=float).reshape(-1)
        return float(qpos[idx])

    def _free_adr(self, name: str) -> int:
        adr = self._free_qpos.get(name)
        if adr is None:
            raise AmbenchJudgeError(f"{name!r} 不是世界自由体")
        return adr

    def _qpos(self) -> np.ndarray:
        qpos = np.asarray(self.world.get_qpos(), dtype=float).reshape(-1)
        if qpos.size < 7:
            raise AmbenchJudgeError("世界 qpos 缓冲未就绪")
        return qpos

    def body_pos(self, name: str) -> np.ndarray:
        qpos = self._qpos()
        adr = self._free_adr(name)
        return qpos[adr : adr + 3].copy()

    def body_quat(self, name: str) -> np.ndarray:
        """World-frame quaternion wxyz."""
        adr = self._free_adr(name)
        # Genesis freejoint qpos 四元组即 wxyz（probe_quat 实测）
        return self._qpos()[adr + 3 : adr + 7].copy()

    def body_vel(self, name: str) -> np.ndarray:
        mech_n = len(self.meta.get("joints") or {})
        adr = mech_n + 6 * list(self._free_qpos).index(name)
        world = self.world
        raw = None
        get_qvel = getattr(world, "get_qvel", None)
        if get_qvel is not None:
            try:
                raw = get_qvel()
            except TypeError:
                raw = None
        if raw is None:
            # MJCF 刚体实体无 get_qvel——经原生实体回退 dofs 速度
            native = getattr(world, "_entity", world)
            get_dv = getattr(native, "get_dofs_velocity", None)
            if get_dv is None:
                raise AmbenchJudgeError(f"世界无速度读取途径（{name!r}）")
            raw = get_dv()
        qvel = np.asarray(raw, dtype=float).reshape(-1)
        if qvel.size < adr + 3:
            raise AmbenchJudgeError("世界 qvel 缓冲未就绪")
        return qvel[adr : adr + 3].copy()

    def ee_pos(self) -> np.ndarray:
        entity = self.robot._native(self.robot.entity)
        return np.asarray(
            entity.get_link(self.robot.ee_link_name).get_pos(), dtype=float
        ).reshape(3)

    def gripper_width(self) -> float:
        entity = self.robot.entity
        qpos = np.asarray(entity.get_qpos(), dtype=float).reshape(-1)
        total = 0.0
        for name in self.robot.finger_joint_names:
            idx = self.robot.joint_qpos_indices[name]
            total += float(qpos[idx])
        return total


@dataclass
class AmbenchJudge:
    """Evaluate one pack's ``judge`` spec each control step.

    Success semantics (EFE AM-Bench): predicates are evaluated after every
    control step; the episode terminates at the first step where the check
    holds — except ``ee_hold_region`` which needs a consecutive-step
    counter (NDT). Missing state is a failure (nop-safe).
    """

    spec: dict[str, Any]
    state: AmbenchWorldState
    _unwrapped: dict[str, float] = field(default_factory=dict)
    _prev_qpos: dict[str, float] = field(default_factory=dict)
    _hold: int = 0

    def evaluate(self) -> bool:
        return self._eval(self.spec)

    def _eval(self, spec: dict[str, Any]) -> bool:
        kind = spec.get("type")
        if kind == "joint_threshold":
            q = self.state.joint_qpos(str(spec["joint"]))
            return _compare(q, str(spec["op"]), float(spec["value"]))
        if kind == "joint_unwrapped":
            # 解绕角：逐步 delta 之和（rcb_ambench 对无位限回转关节的语义）
            name = str(spec["joint"])
            q = self.state.joint_qpos(name)
            if name in self._prev_qpos:
                delta = q - self._prev_qpos[name]
                if delta > np.pi:
                    delta -= 2 * np.pi
                elif delta < -np.pi:
                    delta += 2 * np.pi
                self._unwrapped[name] = self._unwrapped.get(name, 0.0) + delta
            self._prev_qpos[name] = q
            return self._unwrapped.get(name, 0.0) >= float(spec["value"])
        if kind == "and":
            return all(self._eval(c) for c in spec.get("conditions", []))
        if kind == "body_z_window":
            z = float(self.state.body_pos(str(spec["body"]))[2])
            return float(spec["min"]) <= z < float(spec["max"])
        if kind == "body_speed_lt":
            return float(
                np.linalg.norm(self.state.body_vel(str(spec["body"])))
            ) < float(spec["value"])
        if kind == "body_in_box":
            box = (self.state.meta.get("objects") or {}).get(str(spec["box"])) or {}
            lo = np.asarray(box.get("box_min"), dtype=float)
            hi = np.asarray(box.get("box_max"), dtype=float)
            p = self.state.body_pos(str(spec["body"]))
            return bool(np.all(p >= lo) and np.all(p <= hi))
        if kind == "gripper_width_gt":
            return self.state.gripper_width() > float(spec["value"])
        if kind == "peg_in_socket":
            # 钉尖 = 钉根 + R(peg)·(0.075,0,0)；插座系 q = R(socket)^T (p - s)
            peg = str(spec.get("peg", "peg"))
            sock = str(spec.get("socket", "socket"))
            p_root = self.state.body_pos(peg)
            r_peg = _quat_to_mat(self.state.body_quat(peg))
            tip = p_root + r_peg @ np.array([0.075, 0.0, 0.0])
            sock_obj = (self.state.meta.get("objects") or {}).get(sock) or {}
            s_root = np.asarray(sock_obj.get("pos"), dtype=float)
            r_sock = _quat_to_mat(np.asarray(sock_obj.get("quat_wxyz"), dtype=float))
            q = r_sock.T @ (tip - s_root)
            half = float(sock_obj.get("half_side", 0.03))
            return bool(q[0] > 0.0 and abs(q[1]) < half and abs(q[2]) < half)
        if kind == "ee_hold_region":
            e = self.state.ee_pos()
            c = np.asarray(spec["center"], dtype=float)
            if abs(e[0] - c[0]) < float(spec["abs_dx_lt"]) and np.linalg.norm(
                e[1:] - c[1:]
            ) < float(spec["radial_lt"]):
                self._hold += 1
            else:
                self._hold = 0
            return self._hold >= int(spec["hold_steps"])
        raise AmbenchJudgeError(f"未知判据类型 {kind!r}")


def _compare(q: float, op: str, value: float) -> bool:
    # Genesis 以 float32 存储关节位形，阈值比较留存储精度余量
    eps = 1e-6
    if op == ">=":
        return q >= value - eps
    if op == ">":
        return q > value + eps
    if op == "<=":
        return q <= value + eps
    if op == "<":
        return q < value - eps
    raise AmbenchJudgeError(f"未知比较符 {op!r}")


def _quat_to_mat(q_wxyz: np.ndarray) -> np.ndarray:
    w, x, y, z = (float(v) for v in np.asarray(q_wxyz, dtype=float).flat)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )
