"""FA-Hexa arm kinematics: URDF-chain FK + damped-least-squares IK.

The FA-Hexa arm is 4 joints (3 pitch + 1 wrist roll) on a floating base;
EFE's action is a full tcp target pose, which 4 DOF cannot meet exactly —
the IK therefore minimizes a weighted position+orientation residual
(same underactuation AM-Bench's own whole-body IK works against). Pure
numpy, no Genesis dependency: unit-testable offline.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

ARM_JOINTS = [
    "arm_link1_pitch_joint",
    "arm_link2_pitch_joint",
    "arm_link3_pitch_joint",
    "arm_link4_roll_joint",
]
FINGER_JOINTS = ["arm_lfinger_joint", "arm_rfinger_joint"]
TCP_LINK = "arm_link4_roll_link"  # ee_fixed 原点在 0，Genesis 合并 fixed 子链


@dataclass
class _Joint:
    name: str
    parent: str
    origin_xyz: np.ndarray
    origin_rpy: np.ndarray
    axis: np.ndarray
    lower: float
    upper: float


def _attr_vec(elem: ET.Element | None, attr: str, default: str = "0 0 0") -> np.ndarray:
    """Parse an XML ``attr="x y z"`` into a float64 vector."""
    raw = default if elem is None else (elem.get(attr) or default)
    return np.asarray([float(v) for v in raw.split()], dtype=np.float64)


class FahexaKinematics:
    """Static FK/Jacobian for the FA-Hexa arm chain (base → tcp)."""

    def __init__(self, urdf_path: str | Path) -> None:
        root = ET.parse(str(urdf_path)).getroot()
        joints: dict[str, _Joint] = {}
        for j in root.findall("joint"):
            name = j.get("name", "")
            if name not in ARM_JOINTS:
                continue
            origin = j.find("origin")
            xyz = _attr_vec(origin, "xyz")
            rpy = _attr_vec(origin, "rpy")
            axis_el = j.find("axis")
            axis = _attr_vec(axis_el, "xyz", "0 1 0")
            limit = j.find("limit")
            lower = float(limit.get("lower", "-inf")) if limit is not None else -np.inf
            upper = float(limit.get("upper", "inf")) if limit is not None else np.inf
            parent_el = j.find("parent")
            parent = parent_el.get("link") if parent_el is not None else ""
            joints[name] = _Joint(
                name=name,
                parent=str(parent),
                origin_xyz=xyz,
                origin_rpy=rpy,
                axis=axis / float(np.linalg.norm(axis)),
                lower=lower,
                upper=upper,
            )
        self.joints = joints
        self.limits = np.array([[joints[n].lower, joints[n].upper] for n in ARM_JOINTS])
        # 链序：URDF 文档序即 base→tcp 拓扑序（父子关系单一链）
        self.chain = [joints[n] for n in ARM_JOINTS]
        self._arm_base_offset = self._arm_base_xyz(root)

    @staticmethod
    def _arm_base_xyz(root: ET.Element) -> np.ndarray:
        for j in root.findall("joint"):
            if j.get("name") == "arm_base_fixed":
                return _attr_vec(j.find("origin"), "xyz")
        return np.zeros(3)

    def fk(
        self, q: np.ndarray, base_pos: np.ndarray, base_quat_wxyz: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Tcp 位姿（世界系，wxyz）。"""
        r_base = _quat_to_mat(base_quat_wxyz)
        p = np.asarray(base_pos, dtype=float) + r_base @ self._arm_base_offset
        r = r_base.copy()
        for joint, qi in zip(self.chain, q):
            p = p + r @ joint.origin_xyz
            r = r @ Rotation.from_euler("XYZ", joint.origin_rpy).as_matrix()
            r = r @ Rotation.from_rotvec(joint.axis * float(qi)).as_matrix()
        return p, _mat_to_quat_wxyz(r)

    def jacobian(
        self,
        q: np.ndarray,
        base_pos: np.ndarray,
        base_quat_wxyz: np.ndarray,
        eps: float = 1e-5,
    ) -> np.ndarray:
        """6x4 数值雅可比 [线速度;角速度]（tcp, 世界系）。"""
        p0, quat0 = self.fk(q, base_pos, base_quat_wxyz)
        r0 = _quat_to_mat(quat0)
        jac = np.zeros((6, len(self.chain)))
        for i in range(len(self.chain)):
            dq = q.copy()
            dq[i] += eps
            pi, qi_ = self.fk(dq, base_pos, base_quat_wxyz)
            jac[:3, i] = (pi - p0) / eps
            ri = _quat_to_mat(qi_)
            jac[3:, i] = _rotation_error(r0, ri) / eps
        return jac

    def solve(
        self,
        q_seed: np.ndarray,
        target_pos: np.ndarray,
        target_quat_wxyz: np.ndarray,
        base_pos: np.ndarray,
        base_quat_wxyz: np.ndarray,
        pos_weight: float = 1.0,
        rot_weight: float = 0.35,
        max_iters: int = 12,
        damping: float = 0.05,
        pos_tol: float = 1e-3,
    ) -> tuple[np.ndarray, float, float]:
        """DLS IK；返回 (q, 位置残差 m, 姿态残差 rad)。"""
        q = np.clip(
            np.asarray(q_seed, dtype=float).copy(), self.limits[:, 0], self.limits[:, 1]
        )
        w = np.diag([pos_weight] * 3 + [rot_weight] * 3)
        for _ in range(max_iters):
            p, quat = self.fk(q, base_pos, base_quat_wxyz)
            r_cur = _quat_to_mat(quat)
            r_tgt = _quat_to_mat(target_quat_wxyz)
            e = np.concatenate(
                [np.asarray(target_pos) - p, _rotation_error(r_cur, r_tgt)]
            )
            if np.linalg.norm(e[:3]) < pos_tol:
                break
            jac = self.jacobian(q, base_pos, base_quat_wxyz)
            dq = np.linalg.solve(
                jac.T @ w @ jac + damping * np.eye(len(self.chain)), jac.T @ w @ e
            )
            q = np.clip(q + dq, self.limits[:, 0], self.limits[:, 1])
        p, quat = self.fk(q, base_pos, base_quat_wxyz)
        pos_err = float(np.linalg.norm(np.asarray(target_pos) - p))
        rot_err = float(
            np.linalg.norm(
                _rotation_error(_quat_to_mat(quat), _quat_to_mat(target_quat_wxyz))
            )
        )
        return q, pos_err, rot_err


def _quat_to_mat(q_wxyz: Any) -> np.ndarray:
    w, x, y, z = (float(v) for v in np.asarray(q_wxyz, dtype=float).flat)
    n = float(np.sqrt(w * w + x * x + y * y + z * z))
    if n < 1e-12:
        return np.eye(3)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def _mat_to_quat_wxyz(r: np.ndarray) -> np.ndarray:
    quat = Rotation.from_matrix(np.asarray(r, dtype=np.float64)).as_quat()  # xyzw
    return np.array([quat[3], quat[0], quat[1], quat[2]])


def _rotation_error(r_from: np.ndarray, r_to: np.ndarray) -> np.ndarray:
    """世界系旋转误差向量（r_from → r_to 的旋转向量）。"""
    r_delta = r_to @ r_from.T
    quat = Rotation.from_matrix(_nearest_rotation(r_delta)).as_quat()
    angle = 2.0 * np.arccos(np.clip(quat[3], -1.0, 1.0))
    if angle < 1e-9:
        return np.zeros(3)
    axis = np.asarray(quat[:3] / np.sin(angle / 2.0), dtype=np.float64)
    return np.asarray(axis * angle, dtype=np.float64)


def _nearest_rotation(m: np.ndarray) -> np.ndarray:
    u, _, vt = np.linalg.svd(np.asarray(m, dtype=np.float64))
    d = float(np.sign(np.linalg.det(u @ vt)))
    return np.asarray(u @ np.diag([1.0, 1.0, d]) @ vt, dtype=np.float64)
