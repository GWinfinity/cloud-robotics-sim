"""Genesis-backed scalar port of RoboLab's ``WorldState`` read API.

RoboLab's conditionals (``robolab/core/task/conditionals.py``) judge episodes
through ``robolab/core/world/world_state.py`` — poses, OBBs, centroids,
velocities, contact forces and stateful predicate latches. Our EFE worlds are
a single baked MJCF entity (DROID Franka+Robotiq + table + task objects), so
this module re-implements that read API against the Genesis world entity plus
the exporter's ``<task>.meta.json`` (object free-body table, baked convex
hulls, static table bbox).

Only the single-env scalar path (upstream ``env_id: int``) is ported — the
EFE runtime rolls out one episode at a time.

Contact semantics mirror upstream:

* ``in_contact(b1, b2, force_threshold)`` — net force between the two bodies
  (summed over every geom pair) has any axis component above the threshold.
* ``is_supported_on_surface(obj, surface)`` — net force ON ``obj`` FROM
  ``surface`` is non-trivial, upward (``fz > 0``) and within a 45° cone of
  vertical (upstream ``WorldState.is_supported_on_surface``).
* ``"gripper"`` resolves through the robot's ``contact_gripper`` declaration
  (DROID: ``Robotiq_2F_85/left_inner_finger``), matching upstream
  ``resolve_contact_bodies``.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
import torch

from .vendor_hull_check import LocalHull, point_in_hull

#: Upstream droid.py: contact_gripper = {"gripper": ".../Robotiq_2F_85/left_inner_finger"}
CONTACT_GRIPPER: dict[str, list[str]] = {"gripper": ["left_inner_finger"]}

_ROBOT_BODY = "robot"
_TABLE_BODY = "table"


class RobolabJudgeError(RuntimeError):
    """The judge cannot evaluate this task/spec (unsupported content)."""


def _quat_rotate(quat_wxyz: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Rotate (..., 3) points by a wxyz quaternion."""
    w, x, y, z = quat_wxyz
    u = np.array([x, y, z], dtype=np.float64)
    pts = np.asarray(points, dtype=np.float64)
    result: np.ndarray = (
        pts * (2.0 * w * w - 1.0)
        + 2.0 * u * (pts @ u)[..., None]
        + 2.0 * w * np.cross(u, pts)
    )
    return result


def _quat_rotate_inverse(quat_wxyz: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Rotate (..., 3) points by the inverse of a wxyz quaternion."""
    conj = np.array(
        [quat_wxyz[0], -quat_wxyz[1], -quat_wxyz[2], -quat_wxyz[3]],
        dtype=np.float64,
    )
    return _quat_rotate(conj, points)


class RobolabWorldState:
    """Scalar WorldState over the live Genesis world entity (num_envs == 1)."""

    def __init__(self, world: Any, meta: dict):
        self._world = world
        self._meta = meta
        self._objects: dict[str, dict] = meta.get("objects") or {}
        self._qpos_names: list[str] = list(meta.get("qpos_names") or [])
        self._qpos_index = {name: i for i, name in enumerate(self._qpos_names)}
        self._predicate_state: dict[str, dict] = {}
        self._hull_cache: dict[str, LocalHull] = {}
        self._aabb_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._link_names: list[str] | None = None
        self._episode_step = 0

    # ------------------------------------------------------------------
    # naming / lookup
    # ------------------------------------------------------------------

    def _link_name_list(self) -> list[str]:
        if self._link_names is None:
            self._link_names = list(self._world.link_names())
        return self._link_names

    def _contact_link_sets(self, body: str) -> list[set[int]]:
        """Link-index sets for a contact check (alias groups OR-ed as members)."""
        members = CONTACT_GRIPPER.get(body, [body])
        link_names = self._link_name_list()
        obj_bodies = {
            (self._objects.get(label) or {}).get("body") for label in self._objects
        }
        sets: list[set[int]] = []
        for member in members:
            if member == _ROBOT_BODY:
                # The whole arm: every link that is not an object or the table.
                sets.append(
                    {
                        i
                        for i, name in enumerate(link_names)
                        if name not in obj_bodies and name != _TABLE_BODY
                    }
                )
            else:
                obj = self._objects.get(member)
                link_name = obj["body"] if obj is not None else member
                try:
                    sets.append({link_names.index(link_name)})
                except ValueError:
                    sets.append(set())
        return sets

    # ------------------------------------------------------------------
    # pose / velocity
    # ------------------------------------------------------------------

    def get_pose(self, body: str) -> tuple[np.ndarray, np.ndarray]:
        """World pose (pos xyz, quat wxyz) of one body."""
        if body == _ROBOT_BODY:
            pos = np.asarray(self._world.get_link_pos(_ROBOT_BODY), dtype=np.float64)
            quat = np.asarray(self._world.get_link_quat(_ROBOT_BODY), dtype=np.float64)
            return pos.reshape(3), quat.reshape(4)
        if body == _TABLE_BODY:
            bbox = (self._objects.get(_TABLE_BODY) or {}).get("bbox")
            if bbox is None:
                raise RobolabJudgeError("world has no table (meta objects.table)")
            bmin = np.asarray(bbox["min"], dtype=np.float64)
            bmax = np.asarray(bbox["max"], dtype=np.float64)
            return (bmin + bmax) / 2.0, np.array([1.0, 0.0, 0.0, 0.0])
        obj = self._objects.get(body)
        if obj is None or not obj.get("free"):
            raise RobolabJudgeError(f"unknown free body {body!r} in world meta")
        qpos = np.asarray(self._world.get_qpos(), dtype=np.float64).reshape(-1)
        base = self._qpos_index[f"{body}.pos.x"]
        pos = qpos[base : base + 3]
        quat = qpos[base + 3 : base + 7]
        return pos.copy(), quat.copy()

    def get_velocity(self, body: str) -> np.ndarray:
        """(6,) linear+angular velocity; static bodies report zeros."""
        if body not in self._objects or not (self._objects[body] or {}).get("free"):
            return np.zeros(6, dtype=np.float64)
        qvel = np.asarray(self._world.get_qvel(), dtype=np.float64).reshape(-1)
        free_labels = [
            name[: -len(".pos.x")]
            for name in self._qpos_names
            if name.endswith(".pos.x")
        ]
        # Robot joints occupy the dofs before the first free body; each free
        # body adds 6 (3 linear + 3 angular).
        n_robot = self._qpos_index[f"{free_labels[0]}.pos.x"] if free_labels else 0
        try:
            order = free_labels.index(body)
        except ValueError as exc:
            raise RobolabJudgeError(f"no free body {body!r} in qvel table") from exc
        base = n_robot + 6 * order
        return qvel[base : base + 6].copy()

    def get_bbox(self, body: str) -> tuple[np.ndarray, np.ndarray]:
        """World OBB corners (8, 3) and centroid (3,) of one body."""
        if body == _TABLE_BODY:
            bbox = (self._objects.get(_TABLE_BODY) or {}).get("bbox")
            if bbox is None:
                raise RobolabJudgeError("world has no table (meta objects.table)")
            bmin = np.asarray(bbox["min"], dtype=np.float64)
            bmax = np.asarray(bbox["max"], dtype=np.float64)
            corners = np.array(
                [
                    [x, y, z]
                    for x in (bmin[0], bmax[0])
                    for y in (bmin[1], bmax[1])
                    for z in (bmin[2], bmax[2])
                ]
            )
            return corners, (bmin + bmax) / 2.0
        lower, upper = self._local_aabb(body)
        local_corners = np.array(
            [
                [x, y, z]
                for x in (lower[0], upper[0])
                for y in (lower[1], upper[1])
                for z in (lower[2], upper[2])
            ]
        )
        local_centroid = (lower + upper) / 2.0
        pos, quat = self.get_pose(body)
        corners = _quat_rotate(quat, local_corners) + pos
        centroid = _quat_rotate(quat, local_centroid[None, :])[0] + pos
        return corners, centroid

    def get_centroid(self, body: str) -> np.ndarray:
        """World geometric center of the body's OBB."""
        return self.get_bbox(body)[1]

    def _local_aabb(self, body: str) -> tuple[np.ndarray, np.ndarray]:
        """Body-local AABB (lower, upper), from the baked hull vertices."""
        cached = self._aabb_cache.get(body)
        if cached is not None:
            return cached
        hull = (self._objects.get(body) or {}).get("hull") or {}
        vertices = hull.get("vertices")
        if not vertices:
            raise RobolabJudgeError(f"world meta has no hull for {body!r}")
        v = np.asarray(vertices, dtype=np.float64)
        cached = (v.min(axis=0), v.max(axis=0))
        self._aabb_cache[body] = cached
        return cached

    # ------------------------------------------------------------------
    # convex hulls (baked at export; upstream _untransformed_hull)
    # ------------------------------------------------------------------

    def local_hull(self, body: str) -> LocalHull:
        """Baked body-local convex hull (vertices/centroid/plane sets)."""
        cached = self._hull_cache.get(body)
        if cached is not None:
            return cached
        hull = (self._objects.get(body) or {}).get("hull") or {}
        if not hull.get("vertices"):
            raise RobolabJudgeError(f"world meta has no hull for {body!r}")
        cached = LocalHull(
            vertices=torch.tensor(hull["vertices"], dtype=torch.float32),
            centroid=torch.tensor(hull["centroid"], dtype=torch.float32),
            planes_full=torch.tensor(hull["planes_full"], dtype=torch.float32),
            planes_open_top=torch.tensor(hull["planes_open_top"], dtype=torch.float32),
        )
        self._hull_cache[body] = cached
        return cached

    def centroid_in_hull(
        self, inside_obj: str, container: str, planes_attr: str
    ) -> bool:
        """Upstream ``_obj_centroid_in_container`` (scalar path)."""
        obj_hull = self.local_hull(inside_obj)
        cav_hull = self.local_hull(container)
        planes = getattr(cav_hull, planes_attr)
        obj_pos, obj_quat = self.get_pose(inside_obj)
        cav_pos, cav_quat = self.get_pose(container)
        centroid_b = obj_hull.centroid.numpy().astype(np.float64)[None, :]
        pt_world = _quat_rotate(obj_quat, centroid_b)[0] + obj_pos
        pt_cav = _quat_rotate_inverse(cav_quat, (pt_world - cav_pos)[None, :])[0]
        inside = point_in_hull(
            torch.tensor(pt_cav, dtype=torch.float32)[None, :], planes
        )
        return bool(inside[0])

    # ------------------------------------------------------------------
    # contact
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

    def get_contact_force(self, body1: str, body2: str) -> np.ndarray:
        """Net force (3,) ON ``body1`` FROM ``body2`` (upstream get_contact_force)."""
        rows = self._contact_rows()
        if rows["link_a"].size == 0 or rows["force_a"].size == 0:
            return np.zeros(3, dtype=np.float64)
        sets1 = self._contact_link_sets(body1)
        sets2 = self._contact_link_sets(body2)
        total = np.zeros(3, dtype=np.float64)
        la, lb = rows["link_a"], rows["link_b"]
        fa, fb = rows["force_a"], rows["force_b"]
        for i in range(la.size):
            idx_a, idx_b = int(la[i]), int(lb[i])
            for s1 in sets1:
                for s2 in sets2:
                    if idx_a in s1 and idx_b in s2:
                        total += fa[i]
                    elif idx_a in s2 and idx_b in s1:
                        total += fb[i]
        return total

    def in_contact(self, body1: str, body2: str, force_threshold: float = 0.1) -> bool:
        """Upstream scalar ``WorldState.in_contact`` (alias groups OR-ed)."""
        force = self.get_contact_force(body1, body2)
        return bool(np.any(np.abs(force) > force_threshold))

    def is_supported_on_surface(
        self,
        obj: str,
        surface: str,
        cone_half_angle_deg: float = 45.0,
        force_threshold: float = 0.1,
    ) -> bool:
        """Upstream ``WorldState.is_supported_on_surface`` (scalar path)."""
        force = self.get_contact_force(obj, surface)
        magnitude = float(np.linalg.norm(force))
        if magnitude < force_threshold:
            return False
        fz = float(force[2])
        if fz <= 0:
            return False
        cos_max = float(np.cos(np.radians(cone_half_angle_deg)))
        return fz >= magnitude * cos_max

    # ------------------------------------------------------------------
    # stateful predicate storage (upstream get_or_init_predicate_state)
    # ------------------------------------------------------------------

    @property
    def episode_step(self) -> int:
        """Steps since episode start (upstream ``episode_length_buf``)."""
        return self._episode_step

    def advance_step(self) -> None:
        self._episode_step += 1

    def reset_episode(self) -> None:
        self._episode_step = 0
        self.reset_predicate_state()

    def get_or_init_predicate_state(
        self, key: str, factory: Callable[[], dict]
    ) -> dict:
        if key not in self._predicate_state:
            self._predicate_state[key] = factory()
        return self._predicate_state[key]

    def reset_predicate_state(self) -> None:
        for state in self._predicate_state.values():
            reset = state.get("__reset__")
            if callable(reset):
                reset(None)
        self._predicate_state = {}
