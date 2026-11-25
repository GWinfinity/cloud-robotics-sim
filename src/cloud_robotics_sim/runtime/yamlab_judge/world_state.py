"""Genesis-backed scalar world state for the YAMLab stage judge.

YAMLab's staged success checks (``yamlab/utils/task_logic.py``) read object
root poses and per-arm grasp flags. Our EFE worlds bake the dual YAM arms +
task objects into one MJCF entity, so this module re-implements those reads
against the Genesis world entity plus the exporter's ``<task>.meta.json``.

Differences from the robolab world state:

* object free-joint quats are stored **xyzw** in the qpos vector (the
  exporter's layout); poses are returned wxyz like everywhere else;
* grasp detection is YAMLab's ``Gripper.is_grasping``: EACH finger link of
  the arm must have net contact-force magnitude ``>= 0.1`` N against the
  target object (``normal_force_thresh`` from ``configs/robot/yam.yaml``;
  the pad band is [0, 1] — no extra constraint).
"""

from __future__ import annotations

from typing import Any

import numpy as np

#: yam.yaml grasp block: per-finger net contact force threshold (N).
NORMAL_FORCE_THRESH = 0.1

#: Arm name -> its two finger link names in the baked MJCF.
FINGER_LINKS: dict[str, tuple[str, str]] = {
    "left": ("left_left_finger", "left_right_finger"),
    "right": ("right_left_finger", "right_right_finger"),
}


class YamlabJudgeError(RuntimeError):
    """The judge cannot evaluate this task/spec (unsupported content)."""


def quat_xyzw_to_wxyz(quat: np.ndarray) -> np.ndarray:
    """Re-order an (..., 4) xyzw quaternion to wxyz."""
    q = np.asarray(quat, dtype=np.float64)
    return q[..., [3, 0, 1, 2]]


class YamlabWorldState:
    """Scalar pose/contact reads over the live Genesis world entity."""

    def __init__(self, world: Any, meta: dict):
        self._world = world
        self._meta = meta
        self._qpos_names: list[str] = list(meta.get("qpos_names") or [])
        self._qpos_index = {name: i for i, name in enumerate(self._qpos_names)}
        self._link_names: list[str] | None = None

    # ------------------------------------------------------------------
    # naming / lookup
    # ------------------------------------------------------------------

    def _link_name_list(self) -> list[str]:
        if self._link_names is None:
            self._link_names = list(self._world.link_names())
        return self._link_names

    def _link_index(self, name: str) -> int:
        try:
            return self._link_name_list().index(name)
        except ValueError as exc:
            raise YamlabJudgeError(f"world has no link {name!r}") from exc

    def free_labels(self) -> list[str]:
        """Object labels with a free joint, in qpos order."""
        return [
            name[: -len(".pos.x")]
            for name in self._qpos_names
            if name.endswith(".pos.x")
        ]

    # ------------------------------------------------------------------
    # pose
    # ------------------------------------------------------------------

    def get_pose(self, body: str) -> tuple[np.ndarray, np.ndarray]:
        """World pose (pos xyz, quat wxyz) of one free body."""
        if f"{body}.pos.x" not in self._qpos_index:
            raise YamlabJudgeError(f"unknown free body {body!r} in world meta")
        qpos = np.asarray(self._world.get_qpos(), dtype=np.float64).reshape(-1)
        base = self._qpos_index[f"{body}.pos.x"]
        pos = qpos[base : base + 3].copy()
        quat = quat_xyzw_to_wxyz(qpos[base + 3 : base + 7])
        return pos, quat

    # ------------------------------------------------------------------
    # contact / grasp
    # ------------------------------------------------------------------

    def _contact_rows(self) -> dict[str, np.ndarray]:
        contacts = self._world.get_self_contacts()
        out: dict[str, np.ndarray] = {}
        for key in ("link_a", "link_b", "force_a", "force_b"):
            value = contacts.get(key)
            if value is None:
                out[key] = np.zeros(0)
            else:
                out[key] = (
                    np.asarray(value).reshape(-1, 3)
                    if key.startswith("force")
                    else np.asarray(value).reshape(-1)
                )
        return out

    def contact_force(self, link_name: str, target: str) -> np.ndarray:
        """Net contact force (3,) ON ``link_name`` FROM ``target``'s body."""
        rows = self._contact_rows()
        if rows["link_a"].size == 0 or rows["force_a"].size == 0:
            return np.zeros(3, dtype=np.float64)
        idx_link = self._link_index(link_name)
        idx_target = self._link_index(target)
        total = np.zeros(3, dtype=np.float64)
        la, lb = rows["link_a"], rows["link_b"]
        fa, fb = rows["force_a"], rows["force_b"]
        for i in range(la.size):
            idx_a, idx_b = int(la[i]), int(lb[i])
            if idx_a == idx_link and idx_b == idx_target:
                total += fa[i]
            elif idx_a == idx_target and idx_b == idx_link:
                total += fb[i]
        return total

    def is_grasping(self, arm: str, target: str) -> bool:
        """YAMLab ``Gripper.is_grasping``: both fingers touch the target.

        Each finger's net contact-force magnitude must reach
        ``NORMAL_FORCE_THRESH`` (the pad band [0, 1] adds no constraint).
        """
        fingers = FINGER_LINKS.get(arm)
        if fingers is None:
            raise YamlabJudgeError(f"unknown arm {arm!r} (expected left/right)")
        for finger in fingers:
            force = self.contact_force(finger, target)
            if float(np.linalg.norm(force)) < NORMAL_FORCE_THRESH:
                return False
        return True
