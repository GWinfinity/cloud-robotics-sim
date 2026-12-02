"""Franka operational-space control (OSC) for the EmbodiedSWE Genesis worlds.

Formula-level port of robobench's ``controllers/task_space.py``
(`OperationalSpaceController`, mirrored at
``.efe_stage/rb_pkg/robobench/controllers/task_space.py``) driving the repo's
VLABench panda MJCF in Genesis:

* arm dofs run in FORCE mode (``control_dofs_force`` — Genesis switches the
  dof's ctrl_mode to FORCE, bypassing the MJCF position servos), the two
  finger dofs stay in position mode (robobench: gripper is always PD);
* ``J`` = ``entity.get_jacobian(hand)`` (world frame, link origin — the same
  point Isaac's body-origin Jacobian uses), ``M`` = ``entity.get_mass_mat``
  (armature included), both sliced to the 7 arm dofs;
* the law has NO gravity term (robobench runs the arm with gravity on and
  lets the task gains fight the weight — same here).

The AM-Bench lesson applies: never trust the engine Jacobian's dof
ordering / frame convention blind. ``calibrate()`` re-measures it against
FK perturbation at the frozen posture and reports the residual; the smoke
gate refuses to run on a miscalibrated engine.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

# robobench FrankaRobotCfg defaults (robots/franka.py)
DEFAULT_DOF_POS = (0.0015, -0.197, -0.0014, -1.976, -0.00028, 1.78, 0.786)
NULLSPACE_DOF_POS = (-1.3003, -0.4015, 1.1791, -2.1493, 0.4001, 1.9425, 0.4754)
ARM_JOINTS = tuple(f"joint{i}" for i in range(1, 8))
FINGER_JOINTS = ("finger_joint1", "finger_joint2")
EE_LINK = "hand"


def _quat_to_mat(q_wxyz: np.ndarray) -> np.ndarray:
    q = np.asarray(q_wxyz, dtype=np.float64)
    m: np.ndarray = Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
    return m


def _mat_to_quat_wxyz(rot: np.ndarray) -> np.ndarray:
    x, y, z, w = Rotation.from_matrix(rot).as_quat()
    return np.array([w, x, y, z], dtype=np.float64)


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product of two wxyz quaternions."""
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ]
    )


def _axis_angle_from_quat(q_wxyz: np.ndarray) -> np.ndarray:
    """Shortest-path axis-angle vector of a wxyz quaternion."""
    q = np.asarray(q_wxyz, dtype=np.float64)
    if q[0] < 0:
        q = -q
    angle = float(2.0 * np.arccos(np.clip(float(q[0]), -1.0, 1.0)))
    s = float(np.sqrt(max(1.0 - float(q[0]) * float(q[0]), 0.0)))
    if s < 1e-8:
        return np.zeros(3)
    return q[1:4] / s * angle


@dataclass
class OSCGains:
    """robobench TaskSpaceControllerCfg values (task_space.py defaults)."""

    task_prop_gains: tuple = (100.0, 100.0, 100.0, 30.0, 30.0, 30.0)
    task_deriv_gains: tuple = ()  # () -> critical damping 2*sqrt(kp)
    pos_scale: float = 0.02
    rot_scale: float = 0.097
    nullspace_dof_pos: tuple = NULLSPACE_DOF_POS
    kp_null: float = 10.0
    kd_null: float = 6.3246
    torque_limit: float = 100.0
    control_period: int = 16  # physics substeps per control step (1/240 -> 0.0667 s)
    ema_factor: float = 0.2  # robobench franka build_controller: action smoothing


def _parse_mjcf_inertials(mjcf_path: str) -> dict:
    """Body name -> (mass, com_local) from an MJCF's <inertial> elements."""
    import xml.etree.ElementTree as ET

    root = ET.parse(str(mjcf_path)).getroot()
    out = {}
    for body in root.iter("body"):
        inertial = body.find("inertial")
        if inertial is None:
            continue
        mass = float(inertial.get("mass", "0"))
        pos = inertial.get("pos", "0 0 0")
        com = np.asarray([float(v) for v in pos.split()], dtype=np.float64)
        if mass > 0:
            out[body.get("name")] = (mass, com)
    return out


@dataclass
class FrankaOSC:
    """Operational-space torque controller for one Genesis panda entity."""

    entity: Any
    gains: OSCGains = field(default_factory=OSCGains)
    ee_link_name: str = EE_LINK
    arm_joint_names: tuple = ARM_JOINTS
    finger_joint_names: tuple = FINGER_JOINTS
    #: gravity compensation (the real Panda compensates internally; robobench's
    #: law has no gravity term and its own cfg documents the gravity fight).
    #: G(q) = sum_links J_com^T (m g), cached per control period.
    gravity_compensation: bool = True

    def bind(self, mjcf_path: str | None = None) -> None:
        """Resolve dof indices / EE link and pre-build gain tensors.

        `mjcf_path` (the entity's MJCF) feeds the per-link inertial parse for
        the gravity-compensation term; without it compensation is disabled.
        """
        e = self.entity
        name_to_dof = {}
        for j in e.joints:
            # Genesis joints expose dof_idx_local (single-dof joints here)
            idx = getattr(j, "dof_idx_local", None)
            if idx is None:
                idx = getattr(j, "dof_start", None)
            name_to_dof[j.name] = int(np.asarray(idx).reshape(-1)[0])
        self.arm_dofs = [name_to_dof[n] for n in self.arm_joint_names]
        self.finger_dofs = [name_to_dof[n] for n in self.finger_joint_names]
        self.ee_link = e.get_link(self.ee_link_name)
        c = self.gains
        self._kp = np.asarray(c.task_prop_gains, dtype=np.float64)
        self._kd = (
            np.asarray(c.task_deriv_gains, dtype=np.float64)
            if c.task_deriv_gains
            else 2.0 * np.sqrt(self._kp)
        )
        self._q_null = np.asarray(c.nullspace_dof_pos, dtype=np.float64)
        self._target_pos: np.ndarray | None = None
        self._target_quat: np.ndarray | None = None
        self._prev_action: np.ndarray | None = None
        self._tau_grav = np.zeros(len(self.arm_dofs))
        self._link_inertials = _parse_mjcf_inertials(mjcf_path) if mjcf_path else {}

    # ----- state reads ---------------------------------------------------------
    def ee_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """(pos, quat wxyz) of the EE link origin in world frame."""
        pos = np.asarray(self.ee_link.get_pos()).reshape(-1)[:3]
        quat = np.asarray(self.ee_link.get_quat()).reshape(-1)[:4]
        return pos, quat

    def ee_velocity(self) -> np.ndarray:
        """(6,) [linear; angular] world-frame EE velocity."""
        lin = np.asarray(self.ee_link.get_vel()).reshape(-1)[:3]
        ang = np.asarray(self.ee_link.get_ang()).reshape(-1)[:3]
        return np.concatenate([lin, ang])

    def _arm_state(self) -> tuple[np.ndarray, np.ndarray]:
        q = np.asarray(
            self.entity.get_dofs_position(dofs_idx_local=self.arm_dofs)
        ).reshape(-1)
        dq = np.asarray(
            self.entity.get_dofs_velocity(dofs_idx_local=self.arm_dofs)
        ).reshape(-1)
        return q, dq

    def _jacobian_mass(self) -> tuple[np.ndarray, np.ndarray]:
        jac = np.asarray(self.entity.get_jacobian(self.ee_link), dtype=np.float64)
        jac = jac.reshape(6, -1)[:, self.arm_dofs]
        mass = np.asarray(self.entity.get_mass_mat(), dtype=np.float64)
        mass = mass.reshape(mass.shape[-2], mass.shape[-1])[
            np.ix_(self.arm_dofs, self.arm_dofs)
        ]
        return jac, mass

    # ----- the two rates (task_space.py: latch at control rate, torque every step) --
    def latch(self, action: np.ndarray) -> None:
        """Latch the EE pose target (current pose + scaled delta) from `action`."""
        c = self.gains
        a = np.asarray(action, dtype=np.float64).reshape(-1)
        if c.ema_factor < 1.0:  # robobench action smoothing (control rate)
            if self._prev_action is None:
                self._prev_action = np.zeros_like(a)
            a = c.ema_factor * a + (1.0 - c.ema_factor) * self._prev_action
            self._prev_action = a.copy()
        ee_pos, ee_quat = self.ee_pose()
        self._target_pos = ee_pos + a[0:3] * c.pos_scale
        rot = a[3:6] * c.rot_scale
        angle = float(np.linalg.norm(rot))
        if angle > 1e-12:
            axis = rot / angle
            dq = np.array([np.cos(angle / 2), *(np.sin(angle / 2) * axis)])
        else:
            dq = np.array([1.0, 0.0, 0.0, 0.0])
        self._target_quat = _quat_mul(dq, ee_quat)

    def _gravity_torque(self) -> np.ndarray:
        """G(q) on the arm dofs: sum_links J_com^T (m * g), world frame."""
        tau_g = np.zeros(len(self.arm_dofs))
        g_vec = np.array([0.0, 0.0, 9.81])  # compensation (upward)
        for link in self.entity.links:
            inertia = self._link_inertials.get(link.name)
            if inertia is None:
                continue
            mass, com_local = inertia
            jac = np.asarray(
                self.entity.get_jacobian(link, local_point=com_local),
                dtype=np.float64,
            ).reshape(6, -1)
            tau_g += jac[:3, self.arm_dofs].T @ (mass * g_vec)
        return tau_g

    def compute_torque(self) -> np.ndarray:
        """Joint torque toward the latched target from the LIVE state."""
        c = self.gains
        if self._target_pos is None or self._target_quat is None:
            raise RuntimeError(
                "OSC target not latched yet — call latch()/apply() first"
            )
        ee_pos, ee_quat = self.ee_pose()
        ee_vel = self.ee_velocity()
        target_quat = self._target_quat
        if float((target_quat * ee_quat).sum()) < 0:
            target_quat = -target_quat
        quat_error = _quat_mul(target_quat, ee_quat * np.array([1, -1, -1, -1]))
        pose_error = np.concatenate(
            [self._target_pos - ee_pos, _axis_angle_from_quat(quat_error)]
        )
        jac, mass = self._jacobian_mass()
        mass_inv = np.linalg.inv(mass)
        lambda_task = np.linalg.inv(jac @ mass_inv @ jac.T)
        f = lambda_task @ (self._kp * pose_error - self._kd * ee_vel)
        tau = jac.T @ f
        q, dq = self._arm_state()
        u_null = mass @ (c.kp_null * (self._q_null - q) - c.kd_null * dq)
        eye = np.eye(len(self.arm_dofs))
        tau_null = (eye - jac.T @ (lambda_task @ jac @ mass_inv)) @ u_null
        tau = tau + tau_null
        if self.gravity_compensation:
            tau = tau + self._tau_grav
        out: np.ndarray = np.clip(tau, -c.torque_limit, c.torque_limit)
        return out

    def apply(self, action: np.ndarray, substep: int = 0) -> None:
        """Latch on the control subdivision, write torque + finger targets every step."""
        if substep % self.gains.control_period == 0 or self._target_pos is None:
            self.latch(action)
            if self.gravity_compensation and self._link_inertials:
                # G(q) drifts slowly; refresh once per control period
                self._tau_grav = self._gravity_torque()
        tau = self.compute_torque()
        self.entity.control_dofs_force(tau, dofs_idx_local=self.arm_dofs)
        a = np.asarray(action, dtype=np.float64).reshape(-1)
        if a.size >= 8:
            self.entity.control_dofs_position(a[6:8], dofs_idx_local=self.finger_dofs)

    # ----- one-time engine calibration (the AM-Bench lesson) -------------------
    def calibrate(self, eps: float = 1e-4) -> dict:
        """Re-measure the engine Jacobian against FK perturbation.

        Returns a report dict; `ok` is True when the engine Jacobian matches
        the numerical one (columns = arm dof order, world frame, link origin)
        within tolerance. Run once per world build, at the frozen posture.
        eps is 1e-4: Genesis runs float32, so a smaller perturbation drowns
        in position/quat quantization noise (measured: 1e-6 -> 0.19 rad err).
        """
        p0, q0 = self.ee_pose()
        r0 = _quat_to_mat(q0)
        q_arm0, _ = self._arm_state()
        jac_num = np.zeros((6, len(self.arm_dofs)))
        for col, d in enumerate(self.arm_dofs):
            dq = q_arm0.copy()
            dq[col] += eps
            # set_dofs_position recomputes FK in-kernel (no physics step)
            self.entity.set_dofs_position(dq, dofs_idx_local=self.arm_dofs)
            p1, q1 = self.ee_pose()
            r1 = _quat_to_mat(q1)
            jac_num[:3, col] = (p1 - p0) / eps
            jac_num[3:, col] = Rotation.from_matrix(r1 @ r0.T).as_rotvec() / eps
        self.entity.set_dofs_position(q_arm0, dofs_idx_local=self.arm_dofs)
        jac_eng, mass = self._jacobian_mass()
        diff = float(np.abs(jac_eng - jac_num).max())
        report = {
            # 5e-3: float32 noise floor after the 1e-4 perturbation is ~1.6e-3
            # (measured); convention errors (dof order / frame) are O(1).
            "ok": diff < 5e-3,
            "jacobian_max_abs_diff": diff,
            "mass_symmetric": bool(np.allclose(mass, mass.T, atol=1e-9)),
            "mass_min_eig": float(np.linalg.eigvalsh(mass).min()),
        }
        return report
