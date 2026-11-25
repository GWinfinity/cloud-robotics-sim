#!/usr/bin/env python3
"""USD geometry loader for the RoboDojo EFE port.

Reads RoboDojo ``object.usdz`` assets (Hugging Face dataset
``RoboDojo-Benchmark/RoboDojo``, Apache-2.0) with usd-core.  Unlike the
yamlab assets these have no ``/visuals`` vs ``/colliders`` split: every mesh
carries ``UsdPhysics.CollisionAPI`` with ``physics:approximation`` of
``convexHull`` / ``convexDecomposition`` and sits under a per-part Xform
(``/root/<Part>/...``); articulations add ``PhysicsPrismaticJoint`` /
``PhysicsRevoluteJoint`` / ``PhysicsFixedJoint`` prims between parts.

Exposes:

* ``load_object_geometry(path)`` — parts (meshes grouped by their top-level
  part Xform, vertices in the part frame) + joints, for the world builder
* mass properties are NOT derived here: the EFE layout carries the
  authoritative ``physics.mass`` / ``friction`` per object (RoboDojo caps
  mass at 0.5 kg in ``env/scene_manager/objects/rigid.py``)

Run inside ``.usdvenv`` (usd-core + numpy; no project deps).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from yamlab_usd import _mesh_faces


@dataclass
class ObjectMesh:
    """One mesh piece of an object part (vertices in the part frame)."""

    name: str
    vertices: np.ndarray  # (N, 3) in the part frame
    triangles: np.ndarray  # (M, 3) int
    approximation: str  # convexHull | convexDecomposition | ...


@dataclass
class ObjectPart:
    """A rigid part of an object: the meshes under one top-level Xform."""

    name: str
    meshes: list[ObjectMesh] = field(default_factory=list)


@dataclass
class ObjectJoint:
    """A physics joint between two parts of an articulated object."""

    name: str
    joint_type: str  # fixed | prismatic | revolute
    body0: str  # part name (parent)
    body1: str  # part name (child)
    local_pos0: np.ndarray
    local_rot0: np.ndarray  # quat wxyz
    local_pos1: np.ndarray
    local_rot1: np.ndarray
    axis: np.ndarray
    lower: float
    upper: float
    drive_kp: float = 0.0  # UsdPhysics.DriveAPI stiffness (0 = no position drive)
    drive_kd: float = 0.0  # DriveAPI damping
    drive_target: float = 0.0  # DriveAPI target position


@dataclass
class ObjectGeometry:
    """A whole object: its parts (bodies) and the joints between them."""

    parts: list[ObjectPart] = field(default_factory=list)
    joints: list[ObjectJoint] = field(default_factory=list)
    anchored: bool = False  # a fixed joint ties the root part to the world

    @property
    def size(self) -> np.ndarray:
        all_v = [m.vertices for p in self.parts for m in p.meshes]
        if not all_v:
            return np.zeros(3)
        v = np.concatenate(all_v)
        return v.max(axis=0) - v.min(axis=0)

    @property
    def bbox(self) -> tuple[np.ndarray, np.ndarray]:
        all_v = [m.vertices for p in self.parts for m in p.meshes]
        if not all_v:
            return np.zeros(3), np.zeros(3)
        v = np.concatenate(all_v)
        return v.min(axis=0), v.max(axis=0)


def _part_root(path: str) -> str:
    """Top-level part Xform of a prim path (``/root/<Part>/...`` -> ``<Part>``)."""
    parts = [p for p in path.split("/") if p]
    return parts[1] if len(parts) >= 2 else (parts[0] if parts else "root")


#: Scene scaffolding roots some asset USDs ship alongside the object (e.g.
#: RoboLab's objaverse apples carry a ``/GroundPlane/CollisionMesh`` plane);
#: never part of the manipulable object — a flat plane has no convex hull.
_SCAFFOLD_ROOTS = frozenset({"groundplane"})


def _is_scaffold(path: str) -> bool:
    parts = [p for p in path.split("/") if p]
    return bool(parts) and parts[0].lower() in _SCAFFOLD_ROOTS


def load_object_geometry(path: str | Path) -> ObjectGeometry:
    """Load one ``object.usdz`` into parts + joints (part-frame vertices)."""
    from pxr import Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.Open(str(path))
    geom = ObjectGeometry()
    parts: dict[str, ObjectPart] = {}
    world_xf: dict[str, np.ndarray] = {}

    for prim in stage.Traverse():
        if prim.IsA(UsdGeom.Xform) or prim.IsA(UsdGeom.Mesh):
            world_xf[str(prim.GetPath())] = np.asarray(
                UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(
                    Usd.TimeCode.Default()
                )
            )

    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        if _is_scaffold(str(prim.GetPath())):
            continue
        mesh = UsdGeom.Mesh(prim)
        pts = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
        if pts.size == 0:
            continue
        tris = _mesh_faces(mesh)
        part_name = _part_root(str(prim.GetPath()))
        part_path = f"/root/{part_name}"
        part_inv = np.linalg.inv(world_xf.get(part_path, np.eye(4)))
        mesh_world = world_xf[str(prim.GetPath())]
        local = part_inv @ mesh_world
        pts_h = np.c_[pts, np.ones(len(pts))] @ local.T
        approx = prim.GetAttribute("physics:approximation")
        part = parts.setdefault(part_name, ObjectPart(name=part_name))
        part.meshes.append(
            ObjectMesh(
                name=f"{part_name}_{len(part.meshes)}",
                vertices=pts_h[:, :3],
                triangles=tris,
                approximation=str(approx.Get()) if approx else "convexHull",
            )
        )

    for prim in stage.Traverse():
        if not prim.IsA(UsdPhysics.Joint):
            continue
        joint = UsdPhysics.Joint(prim)
        body0 = joint.GetBody0Rel().GetTargets()
        body1 = joint.GetBody1Rel().GetTargets()
        if not body0 or not body1:
            # A fixed joint with no body0 anchors the root part to the world
            # (the URDF->USD fixed-base pattern); record it, skip the joint.
            if body1 and prim.IsA(UsdPhysics.FixedJoint):
                geom.anchored = True
            continue
        jtype = "fixed"
        if prim.IsA(UsdPhysics.PrismaticJoint):
            jtype = "prismatic"
        elif prim.IsA(UsdPhysics.RevoluteJoint):
            jtype = "revolute"

        def _axis(attr) -> np.ndarray:
            v = attr.Get()
            if v is None:
                return np.array([0.0, 0.0, 1.0])
            if isinstance(v, str):
                return {
                    "X": np.array([1.0, 0.0, 0.0]),
                    "Y": np.array([0.0, 1.0, 0.0]),
                    "Z": np.array([0.0, 0.0, 1.0]),
                }.get(v.upper(), np.array([0.0, 0.0, 1.0]))
            return np.asarray(v, dtype=np.float64)

        lower = upper = 0.0
        axis = np.array([0.0, 0.0, 1.0])
        if jtype == "prismatic":
            pj = UsdPhysics.PrismaticJoint(prim)
            axis = _axis(pj.GetAxisAttr())
            lower = float(pj.GetLowerLimitAttr().Get() or 0.0)
            upper = float(pj.GetUpperLimitAttr().Get() or 0.0)
        elif jtype == "revolute":
            rj = UsdPhysics.RevoluteJoint(prim)
            axis = _axis(rj.GetAxisAttr())
            lower = float(rj.GetLowerLimitAttr().Get() or 0.0)
            upper = float(rj.GetUpperLimitAttr().Get() or 0.0)

        def _vec(attr, default):
            v = attr.Get()
            return np.asarray(v if v is not None else default, dtype=np.float64)

        def _quat(attr):
            q = attr.Get()
            if q is None:
                return np.array([1.0, 0.0, 0.0, 0.0])
            return np.array([q.GetReal(), *q.GetImaginary()], dtype=np.float64)

        drive_kp = drive_kd = drive_target = 0.0
        for drive_type in ("linear", "angular"):
            if prim.HasAPI(UsdPhysics.DriveAPI, drive_type):
                drive = UsdPhysics.DriveAPI.Get(prim, drive_type)
                drive_kp = float(drive.GetStiffnessAttr().Get() or 0.0)
                drive_kd = float(drive.GetDampingAttr().Get() or 0.0)
                drive_target = float(drive.GetTargetPositionAttr().Get() or 0.0)
                break

        geom.joints.append(
            ObjectJoint(
                name=prim.GetName(),
                joint_type=jtype,
                body0=_part_root(str(body0[0])),
                body1=_part_root(str(body1[0])),
                local_pos0=_vec(joint.GetLocalPos0Attr(), [0, 0, 0]),
                local_rot0=_quat(joint.GetLocalRot0Attr()),
                local_pos1=_vec(joint.GetLocalPos1Attr(), [0, 0, 0]),
                local_rot1=_quat(joint.GetLocalRot1Attr()),
                axis=np.asarray(axis, dtype=np.float64),
                lower=lower,
                upper=upper,
                drive_kp=drive_kp,
                drive_kd=drive_kd,
                drive_target=drive_target,
            )
        )

    geom.parts = list(parts.values())
    return geom


if __name__ == "__main__":
    import sys

    g = load_object_geometry(sys.argv[1])
    print(f"parts={len(g.parts)} joints={len(g.joints)} size={g.size.round(4)}")
    for p in g.parts:
        print(f"  part {p.name}: {len(p.meshes)} meshes")
    for j in g.joints:
        print(
            f"  joint {j.name}: {j.joint_type} {j.body0}->{j.body1} axis={j.axis} [{j.lower},{j.upper}]"
        )
