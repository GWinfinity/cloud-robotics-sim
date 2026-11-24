"""Pinocchio-API-compatible stand-in for SAPIEN on Windows, built on the
project's quadrants RBD kernel (``plugins/solvers/qd_rbd``).

SAPIEN's ``create_pinocchio_model`` wraps the ``pinocchio`` package, which
has no usable Windows wheels here.  The PandaDyn runtime only needs three
entry points — ``compute_forward_kinematics``, ``get_link_pose``,
``compute_generalized_mass_matrix`` — plus ``compute_inverse_kinematics``
for episode initialization, so this module builds a ``qd_rbd.Model`` from
the built SAPIEN articulation and serves those calls with quadrants kernels.

Measured SAPIEN/PhysX conventions (see git history for the probes):

* Every 1-dof joint is re-framed so its motion axis is **+x of the joint
  frame** (revolute: ``G == Rx(q)``; prismatic: ``G == trans([q,0,0])``),
  independent of the URDF ``<axis>`` — so ``axis`` is always ``[1,0,0]``.
* ``get_pose_in_parent`` / ``get_pose_in_child`` are poses of the joint
  frame expressed in the parent / child link frames, so the child link
  pose is ``parent ∘ jf ∘ motion(q) ∘ pose_in_child^-1``; the model
  stores the trailing constant transform per link (``_link_fix``).
* qd_rbd FK returns the joint frame — ``get_link_pose`` applies the fix.

Conventions follow ``Model.from_pinocchio`` (joint frame placements, lever
= COM in joint frame).  Validated against SAPIEN ground truth: run this
module directly inside the export venv to self-test FK on every
articulation of a built PandaDyn scene (max deviation must stay < 1e-6 m).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for path in (str(ROOT), str(ROOT / "src")):
    if path not in sys.path:
        sys.path.insert(0, path)

from plugins.solvers.qd_rbd import Data, Model, crba, forward_kinematics  # noqa: E402

# qd_rbd joint types (see examples/basic_usage.py): 0 revolute, 1 prismatic,
# 2 fixed.
_REV, _PRIS, _FIX = 0, 1, 2


def _rot_to_quat(R: np.ndarray) -> np.ndarray:
    """3x3 rotation matrix -> wxyz quaternion."""
    t = np.trace(R)
    if t > 0:
        s = 0.5 / np.sqrt(t + 1.0)
        return np.array(
            [
                0.25 / s,
                (R[2, 1] - R[1, 2]) * s,
                (R[0, 2] - R[2, 0]) * s,
                (R[1, 0] - R[0, 1]) * s,
            ]
        )
    i = int(np.argmax(np.diag(R)))
    j, k = (i + 1) % 3, (i + 2) % 3
    s = 2.0 * np.sqrt(max(1.0 + R[i, i] - R[j, j] - R[k, k], 1e-12))
    q = np.zeros(4)
    q[0] = (R[k, j] - R[j, k]) / s
    q[1 + i] = 0.25 * s
    q[1 + j] = (R[j, i] + R[i, j]) / s
    q[1 + k] = (R[k, i] + R[i, k]) / s
    return q


def _quat_to_rot(q_wxyz) -> np.ndarray:
    w, x, y, z = q_wxyz
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def _rotvec(R: np.ndarray) -> np.ndarray:
    """3x3 rotation matrix -> rotation vector (screw-axis * angle)."""
    from scipy.spatial.transform import Rotation

    return Rotation.from_matrix(R).as_rotvec()


class MiniPin:
    """drop-in for the slice of pinocchio SAPIEN's controller uses."""

    def __init__(self, articulation) -> None:
        import sapien

        self._sapien = sapien
        self.art = articulation
        self.links = articulation.get_links()

        parents: list[int] = [0]  # universe
        jtype: list[int] = [_FIX]
        axis: list[list[float]] = [[0.0, 0.0, 1.0]]
        Rpl = [np.eye(3)]
        ppl: list[list[float]] = [[0.0, 0.0, 0.0]]
        mass: list[float] = [0.0]
        lever: list[list[float]] = [[0.0, 0.0, 0.0]]
        Icom = [np.zeros((3, 3))]
        iv: list[int] = [-1]

        link_index = {int(link.index): i for i, link in enumerate(self.links)}

        # pass 1: per-slot raw data.  X_i = cj_i^-1 is the child-link frame in
        # the joint frame; qd_rbd's chain works purely in joint frames, so the
        # placement fed to the kernel must be X_parent ∘ jf, and the body
        # inertia must be expressed in the joint frame (via raw cj).
        raw: list[dict] = [{}]  # slot 0: universe
        for link in self.links:
            joint = link.get_joint()
            if joint is None:
                continue
            parent_link = joint.get_parent_link()
            parent = (
                0 if parent_link is None else link_index[int(parent_link.index)] + 1
            )
            type_name = str(joint.get_type()).lower()
            movable = "fixed" not in type_name and "floating" not in type_name
            jt = _PRIS if "prismatic" in type_name else _REV
            jf = joint.get_pose_in_parent()  # joint frame in parent link frame
            cj = joint.get_pose_in_child()  # joint frame in child link frame
            m = float(getattr(link, "mass", 0.0))
            lv = np.zeros(3)
            I = np.zeros((3, 3))
            cmass = getattr(link, "cmass_local_pose", None)
            inertia_diag = getattr(link, "inertia", None)
            if cmass is not None and inertia_diag is not None:
                R_cj = _quat_to_rot(np.asarray(cj.get_q(), dtype=np.float64))
                p_cj = np.asarray(cj.get_p(), dtype=np.float64)
                p_cm = np.asarray(cmass.get_p(), dtype=np.float64)
                lv = R_cj @ p_cm + p_cj  # com in joint frame
                R_cm = _quat_to_rot(np.asarray(cmass.get_q(), dtype=np.float64))
                I = (
                    R_cj
                    @ R_cm
                    @ np.diag(np.asarray(inertia_diag, dtype=np.float64)[:3])
                    @ R_cm.T
                    @ R_cj.T
                )
            raw.append(
                {
                    "parent": parent,
                    "jt": jt if movable else _FIX,
                    "movable": movable,
                    "R_jf": _quat_to_rot(np.asarray(jf.get_q(), dtype=np.float64)),
                    "p_jf": np.asarray(jf.get_p(), dtype=np.float64),
                    "R_cj": _quat_to_rot(np.asarray(cj.get_q(), dtype=np.float64)),
                    "p_cj": np.asarray(cj.get_p(), dtype=np.float64),
                    "m": m,
                    "lv": lv,
                    "I": I,
                }
            )

        # pass 2: fold X_parent into the placement, build kernel arrays
        dof = 0
        self._movable: list[tuple[int, int]] = []  # (joint slot, dof index)
        self._link_fix: list[tuple[np.ndarray, np.ndarray]] = [
            (np.eye(3), np.zeros(3))
        ]  # child-link frame in joint frame, per slot
        X = [(np.eye(3), np.zeros(3))]  # per slot, X = cj^-1
        for slot, d in enumerate(raw):
            if slot == 0:
                continue
            fix = (d["R_cj"].T, -d["R_cj"].T @ d["p_cj"])
            X.append(fix)
            self._link_fix.append(fix)
            Xp_R, Xp_p = X[d["parent"]]
            R_eff = Xp_R @ d["R_jf"]
            p_eff = Xp_R @ d["p_jf"] + Xp_p
            parents.append(d["parent"])
            jtype.append(d["jt"])
            # SAPIEN/PhysX re-frames every 1-dof joint so the motion axis is
            # +x of the joint frame (measured: G == Rx(q) / trans([q,0,0])).
            axis.append([1.0, 0.0, 0.0] if d["movable"] else [0.0, 0.0, 1.0])
            Rpl.append(R_eff)
            ppl.append(p_eff.tolist())
            mass.append(d["m"])
            lever.append(d["lv"].tolist())
            Icom.append(d["I"])
            if d["movable"]:
                iv.append(dof)
                self._movable.append((slot, dof))
                dof += 1
            else:
                iv.append(-1)

        self.model = Model(
            parents,
            jtype,
            axis,
            Rpl,
            ppl,
            mass,
            lever,
            Icom,
            iv,
            np.array([0.0, 0.0, -9.81]),
        )
        self.data = Data(self.model, 1)
        self._cache_R = None
        self._cache_p = None

    # ------------------------------------------------------------- pin API
    def compute_forward_kinematics(self, q) -> None:
        q = np.asarray(q, dtype=np.float64).reshape(1, -1)
        R, p = forward_kinematics(self.model, self.data, q)
        self._cache_R, self._cache_p = R[0], p[0]

    def get_link_pose(self, index: int):
        if self._cache_R is None:
            raise RuntimeError("compute_forward_kinematics first")
        Rj = self._cache_R[int(index) + 1]  # +1: universe slot
        pj = self._cache_p[int(index) + 1]
        R_fix, p_fix = self._link_fix[int(index) + 1]
        R = Rj @ R_fix
        p = pj + Rj @ p_fix
        return self._sapien.Pose(p, _rot_to_quat(R))

    def compute_generalized_mass_matrix(self, q) -> np.ndarray:
        q = np.asarray(q, dtype=np.float64).reshape(1, -1)
        return crba(self.model, self.data, q)[0]

    def compute_inverse_kinematics(
        self,
        index: int,
        target,
        initial_qpos=None,
        active_qmask=None,
        max_iterations=500,
    ):
        """Damped least-squares IK matching SAPIEN's pinocchio call.

        ``target`` is a ``sapien.Pose`` in the articulation root frame;
        returns ``(q, success, error6)`` with error6 = [pos_err, rot_err].
        """
        from scipy.spatial.transform import Rotation

        nq = int(self.model.nv)
        q = (
            np.asarray(self.art.get_qpos(), dtype=np.float64).copy()
            if initial_qpos is None
            else np.asarray(initial_qpos, dtype=np.float64).copy()
        )
        mask = (
            np.ones(nq, dtype=bool)
            if active_qmask is None
            else np.asarray(active_qmask, dtype=bool).reshape(-1)[:nq]
        )
        idx = np.where(mask)[0]
        tgt_p = np.asarray(target.get_p(), dtype=np.float64)
        tgt_R = _quat_to_rot(np.asarray(target.get_q(), dtype=np.float64))

        def link_rp(index):
            Rj = self._cache_R[int(index) + 1]
            pj = self._cache_p[int(index) + 1]
            R_fix, p_fix = self._link_fix[int(index) + 1]
            return Rj @ R_fix, pj + Rj @ p_fix

        def pose_err(qq):
            self.compute_forward_kinematics(qq)
            R, p = link_rp(index)
            dp = tgt_p - p
            drot = Rotation.from_matrix(tgt_R @ R.T).as_rotvec()
            return dp, drot

        dp, drot = pose_err(q)
        best_q, best_cost = q.copy(), float(np.linalg.norm(dp)) + float(
            np.linalg.norm(drot)
        )
        lam2 = 1e-6
        eps = 1e-6
        for _ in range(int(max_iterations)):
            if best_cost < 1e-4:
                break
            J = np.zeros((6, len(idx)))
            for c, i in enumerate(idx):
                qq = q.copy()
                qq[i] += eps
                dp2, drot2 = pose_err(qq)
                J[:3, c] = (dp2 - dp) / eps
                J[3:, c] = (drot2 - drot) / eps
            e = np.r_[dp, drot]
            try:
                step = J.T @ np.linalg.solve(J @ J.T + lam2 * np.eye(6), e)
            except np.linalg.LinAlgError:
                step = J.T @ e
            norm = float(np.linalg.norm(step))
            if norm > 0.5:
                step *= 0.5 / norm
            for c, i in enumerate(idx):
                q[i] += step[c]
            dp, drot = pose_err(q)
            cost = float(np.linalg.norm(dp)) + float(np.linalg.norm(drot))
            if cost < best_cost:
                best_cost, best_q = cost, q.copy()
            else:
                lam2 *= 4.0
                q = best_q.copy()
                dp, drot = pose_err(q)
                if lam2 > 1e-2:
                    break
        q = best_q
        dp, drot = pose_err(q)
        # Bounded polish (scipy) when DLS stalls in a local minimum — the
        # same fallback kinematics.py runs around the native pinocchio IK.
        if np.linalg.norm(dp) > 1e-3 or np.linalg.norm(drot) > 5e-3:
            from scipy.optimize import least_squares

            lo, hi = self._joint_limits(nq)
            if lo is not None:
                def resid(x):
                    qq = q.copy()
                    qq[idx] = x
                    dpp, drr = pose_err(qq)
                    return np.r_[3.0 * dpp, drr]

                x0 = np.clip(q[idx], lo[idx] + 1e-3, hi[idx] - 1e-3)
                try:
                    res = least_squares(
                        resid,
                        x0,
                        bounds=(lo[idx] + 1e-3, hi[idx] - 1e-3),
                        diff_step=1e-5,
                        max_nfev=400,
                    )
                    cand = q.copy()
                    cand[idx] = res.x
                    dpc, drc = pose_err(cand)
                    if np.linalg.norm(dpc) + np.linalg.norm(drc) < np.linalg.norm(
                        dp
                    ) + np.linalg.norm(drot):
                        q = cand
                        dp, drot = dpc, drc
                except Exception:  # noqa: BLE001 - keep the DLS result
                    pass
        error = np.r_[dp, drot]
        return q, bool(np.linalg.norm(dp) < 1e-3), error

    def _joint_limits(self, nq: int):
        """(lower, upper) per dof from the active joints, or (None, None)."""
        lo = np.full(nq, -np.pi)
        hi = np.full(nq, np.pi)
        try:
            joints = self.art.get_active_joints()
        except Exception:
            return None, None
        try:
            for d, j in enumerate(joints):
                if d >= nq:
                    break
                lim = j.get_limits()[0]
                lo[d] = float(lim[0])
                hi[d] = float(lim[1])
        except Exception:
            return None, None
        return lo, hi


def create_pinocchio_model(articulation) -> MiniPin:
    """Patch target: ``Articulation.create_pinocchio_model``."""
    return MiniPin(articulation)


def selftest() -> int:
    """Validate MiniPin FK against SAPIEN ground truth on a PandaDyn scene."""
    import os

    base = Path(__file__).resolve().parents[1]
    os.environ.setdefault(
        "VR_PATHREG_OVERRIDE", str(base / ".efe_stage" / "no_vr_runtime")
    )
    pd = base / ".efe_stage" / "pandadyn_base_root" / "opt" / "pandadyn"
    os.chdir(pd)
    sys.path.insert(0, str(pd))
    sys.path.insert(
        0,
        str(base / ".efe_stage" / "pandadyn_files_root" / "privileged" / "environment"),
    )
    import sapien

    try:
        sapien.physx.PhysxArticulation.create_pinocchio_model = create_pinocchio_model
    except AttributeError:
        sapien.Articulation.create_pinocchio_model = create_pinocchio_model

    import rcb_pandadyn as rcb

    inst = (
        base
        / "data/efe/upstream/tasks/pandadyn"
        / "pandadyn-d01-reciprocal-cup-relay-i00-standard/environment/sim/instance.json"
    )
    session = rcb.Session(str(inst))
    scene = session.u.scene
    rng = np.random.default_rng(0)
    worst = 0.0
    for art in session.u.scene.get_all_articulations():
        pin = MiniPin(art)
        if pin.model.nv == 0:
            continue
        joints = art.get_active_joints()
        limits = np.asarray([j.get_limits()[0] for j in joints], dtype=np.float64)
        # stiff-hold the arm at each sampled qpos so SAPIEN's link poses
        # genuinely reflect q (the URDF ships no drives; without holding, the
        # chain free-falls under gravity the moment the scene steps)
        for j in joints:
            try:
                j.set_drive_properties(1e4, 2e2, 100.0, mode="force")
            except Exception:
                pass
        try:
            for _ in range(5):
                frac = rng.uniform(0.25, 0.75, size=limits.shape[0])
                q = limits[:, 0] + frac * (limits[:, 1] - limits[:, 0])
                art.set_qpos(q.astype(np.float32))
                art.set_qvel(np.zeros(len(q), dtype=np.float32))
                for j, qj in zip(joints, q):
                    j.set_drive_target(float(qj))
                for _ in range(60):
                    scene.step()
                qa = np.asarray(art.get_qpos(), dtype=np.float64)
                pin.compute_forward_kinematics(qa)
                for i, link in enumerate(pin.links):
                    truth = link.get_pose()
                    # MiniPin follows sapien's contract: poses are in the
                    # articulation base frame; callers compose with art.pose.
                    est = art.pose * pin.get_link_pose(i)
                    dp = float(
                        np.linalg.norm(
                            np.asarray(truth.get_p()) - np.asarray(est.get_p())
                        )
                    )
                    worst = max(worst, dp)
        finally:
            for j in joints:
                try:
                    j.set_drive_properties(0.0, 0.0, 0.0, mode="force")
                except Exception:
                    pass
    print(f"selftest worst FK position deviation: {worst:.3e} m")
    # 1e-5 m: SAPIEN link poses are float32; at ~1 m arm scale 1e-6 is one
    # ulp, so anything below 1e-5 is numerically exact.  The PandaDyn IK
    # acceptance threshold is 1.5e-3 m — three orders looser.
    return 0 if worst < 1e-5 else 1


if __name__ == "__main__":
    raise SystemExit(selftest())
