#!/usr/bin/env python3
"""Franka + Robotiq 2F-85 robot template for the RoboLab EFE port.

Parses the flattened ``franka_robotiq_2f_85_flattened.usd`` (NVlabs/RoboLab,
Apache-2.0 — the DROID robot the robolab suite's frozen 13-joint state
targets) into the same joint-tree template shape that
``tools/robodojo_arm.py`` produces from a URDF, so the world builder can
bake the robot into whole-world MJCF with the same emission path:

* ``links``: name -> {inertial {mass, com, diag_inertia}, meshes (vertices/
  triangles in the link frame, for STL export), visual_only}
* ``tree``: joint nodes rooted at ``panda_link0`` — {name, type, child, pos,
  quat_wxyz, axis, limits, children}; fixed joints fold into their parent
  body (no DOF), the root joint (``rootJoint``) is dropped (welded base).

Movable joints (13 = the frozen state's dimension): 7 panda arm + 6 Robotiq
linkage (``finger_joint`` + ``right_outer_knuckle_joint`` driven [0, 45°],
4 inner passive [±180°]). Run inside ``.usdvenv`` (usd-core + numpy).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROBOT_USD = (
    ROOT / "assets/robolab/assets/robots/franka_robotiq_2f_85_flattened.usd"
)

#: Links whose meshes are pure visuals (no collision role) — the wrist camera
#: mounts the runtime never collides with.
_VISUAL_ONLY_LINKS: tuple[str, ...] = ()

#: Robotiq links carry no MassAPI; floor their mass so the linkage simulates.
_DEFAULT_LINK_MASS = 0.02


def _mesh_data(prim, link_inv: np.ndarray) -> dict[str, Any] | None:
    """One UsdGeom.Mesh's vertices/triangles in the link frame."""
    from pxr import Usd, UsdGeom

    mesh = UsdGeom.Mesh(prim)
    pts = mesh.GetPointsAttr().Get()
    counts = mesh.GetFaceVertexCountsAttr().Get()
    idxs = mesh.GetFaceVertexIndicesAttr().Get()
    if pts is None or counts is None or idxs is None:
        return None
    pts = np.asarray(pts, dtype=np.float64)
    xf = np.asarray(
        UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    )
    local = link_inv @ xf
    pts_h = np.c_[pts, np.ones(len(pts))] @ local.T
    # fan-triangulate the polygon faces
    tris: list[list[int]] = []
    cursor = 0
    for count in counts:
        face = idxs[cursor : cursor + count]
        cursor += count
        for k in range(1, count - 1):
            tris.append([face[0], face[k], face[k + 1]])
    return {"vertices": pts_h[:, :3], "triangles": np.asarray(tris, dtype=np.int64)}


def _link_inertial(prim) -> dict[str, Any]:
    from pxr import UsdPhysics

    mass_api = UsdPhysics.MassAPI(prim)
    mass = mass_api.GetMassAttr().Get() if mass_api else None
    com = mass_api.GetCenterOfMassAttr().Get() if mass_api else None
    inertia = mass_api.GetDiagonalInertiaAttr().Get() if mass_api else None
    return {
        "mass": float(mass) if mass else _DEFAULT_LINK_MASS,
        "com": [float(v) for v in com] if com else [0.0, 0.0, 0.0],
        "diag_inertia": [float(v) for v in inertia]
        if inertia and any(inertia)
        else [1e-4, 1e-4, 1e-4],
    }


def load_robot_template(usd_path: str | Path = DEFAULT_ROBOT_USD) -> dict[str, Any]:
    """Parse the flattened robot USD into the arm-template dict."""
    from pxr import Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.Open(str(usd_path))

    world_xf: dict[str, np.ndarray] = {}
    for prim in stage.Traverse():
        if prim.IsA(UsdGeom.Xform) or prim.IsA(UsdGeom.Mesh):
            world_xf[str(prim.GetPath())] = np.asarray(
                UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(
                    Usd.TimeCode.Default()
                )
            )

    links: dict[str, Any] = {}
    for prim in stage.Traverse():
        if not prim.HasAPI(UsdPhysics.RigidBodyAPI):
            continue
        name = prim.GetName()
        if name in ("banana", "bowl"):  # flattened scene objects, not the robot
            continue
        link_inv = np.linalg.inv(world_xf.get(str(prim.GetPath()), np.eye(4)))
        meshes = []
        for child in Usd.PrimRange(prim):
            if child.IsA(UsdGeom.Mesh):
                data = _mesh_data(child, link_inv)
                if data is not None:
                    meshes.append(data)
        links[name] = {
            "inertial": _link_inertial(prim),
            "meshes": meshes,
            "visual_only": name in _VISUAL_ONLY_LINKS,
        }

    children_of: dict[str, list] = {}
    child_links: set[str] = set()
    joint_prims: list = []
    for prim in stage.Traverse():
        if not prim.IsA(UsdPhysics.Joint):
            continue
        joint = UsdPhysics.Joint(prim)
        body0 = joint.GetBody0Rel().GetTargets()
        body1 = joint.GetBody1Rel().GetTargets()
        if not body0 or not body1:
            continue  # rootJoint (world anchor) — the base is welded
        parent = str(body0[0]).split("/")[-1]
        child = str(body1[0]).split("/")[-1]
        if parent not in links or child not in links:
            continue  # scene-object joints, not the robot tree
        children_of.setdefault(parent, []).append(prim)
        child_links.add(child)
        joint_prims.append(prim)

    def _axis(prim) -> list[float]:
        if prim.IsA(UsdPhysics.RevoluteJoint):
            v = UsdPhysics.RevoluteJoint(prim).GetAxisAttr().Get()
        elif prim.IsA(UsdPhysics.PrismaticJoint):
            v = UsdPhysics.PrismaticJoint(prim).GetAxisAttr().Get()
        else:
            return [0.0, 0.0, 1.0]
        if v is None:
            return [0.0, 0.0, 1.0]
        if isinstance(v, str):
            return {
                "X": [1.0, 0.0, 0.0],
                "Y": [0.0, 1.0, 0.0],
                "Z": [0.0, 0.0, 1.0],
            }.get(v.upper(), [0.0, 0.0, 1.0])
        return [float(x) for x in v]

    def _limits(prim) -> list[float] | None:
        if prim.IsA(UsdPhysics.RevoluteJoint):
            r = UsdPhysics.RevoluteJoint(prim)
            lo, hi = r.GetLowerLimitAttr().Get(), r.GetUpperLimitAttr().Get()
            if lo is None or hi is None:
                return None
            return [float(np.deg2rad(lo)), float(np.deg2rad(hi))]
        if prim.IsA(UsdPhysics.PrismaticJoint):
            p = UsdPhysics.PrismaticJoint(prim)
            lo, hi = p.GetLowerLimitAttr().Get(), p.GetUpperLimitAttr().Get()
            if lo is None or hi is None:
                return None
            return [float(lo), float(hi)]
        return None

    def emit(prim) -> dict[str, Any]:
        joint = UsdPhysics.Joint(prim)
        child = str(joint.GetBody1Rel().GetTargets()[0]).split("/")[-1]
        parent = str(joint.GetBody0Rel().GetTargets()[0]).split("/")[-1]
        pos0 = joint.GetLocalPos0Attr().Get()
        rot0 = joint.GetLocalRot0Attr().Get()
        pos1 = joint.GetLocalPos1Attr().Get()
        rot1 = joint.GetLocalRot1Attr().Get()
        pos0 = np.asarray(pos0, dtype=np.float64) if pos0 else np.zeros(3)
        pos1 = np.asarray(pos1, dtype=np.float64) if pos1 else np.zeros(3)
        rot0 = (
            np.array([rot0.GetReal(), *rot0.GetImaginary()], dtype=np.float64)
            if rot0
            else np.array([1.0, 0.0, 0.0, 0.0])
        )
        rot1 = (
            np.array([rot1.GetReal(), *rot1.GetImaginary()], dtype=np.float64)
            if rot1
            else np.array([1.0, 0.0, 0.0, 0.0])
        )
        # child body frame in the parent frame: T_p_j @ T_c_j^-1
        quat = _quat_mul(rot0, _quat_conj(rot1))
        pos = pos0 - _quat_rot_vec(quat, pos1)
        jtype = "fixed"
        if prim.IsA(UsdPhysics.RevoluteJoint):
            jtype = "revolute"
        elif prim.IsA(UsdPhysics.PrismaticJoint):
            jtype = "prismatic"
        return {
            "name": prim.GetName(),
            "type": jtype,
            "child": child,
            "parent": parent,
            "pos": pos.tolist(),
            "quat_wxyz": quat.tolist(),
            "axis": _axis(prim),
            "limits": _limits(prim),
            "children": [emit(c) for c in children_of.get(child, [])],
        }

    roots = [name for name in children_of if name not in child_links]
    if roots != ["panda_link0"]:
        raise ValueError(f"robot tree root != panda_link0: {roots}")
    tree = [emit(j) for j in children_of["panda_link0"]]
    return {"links": links, "tree": tree, "urdf": str(usd_path)}


def _quat_mul(q1, q2):
    w1, x1, y1, z1 = (float(v) for v in q1)
    w2, x2, y2, z2 = (float(v) for v in q2)
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ]
    )


def _quat_conj(q):
    return np.array([float(q[0]), -float(q[1]), -float(q[2]), -float(q[3])])


def _quat_rot_vec(q, v):
    w, x, y, z = (float(c) for c in q)
    qv = np.array([x, y, z])
    vv = np.asarray(v, dtype=np.float64)
    t = 2.0 * np.cross(qv, vv)
    return vv + w * t + np.cross(qv, t)


if __name__ == "__main__":
    template = load_robot_template()
    n_joints = 0

    def count(nodes):
        """Count movable (non-fixed) joints depth-first."""
        global n_joints
        for node in nodes:
            if node["type"] != "fixed":
                n_joints += 1
            count(node["children"])

    count(template["tree"])
    print(f"links={len(template['links'])} movable_joints={n_joints}")
    for name, link in template["links"].items():
        print(f"  {name}: {len(link['meshes'])} meshes, mass={link['inertial']['mass']:.3f}")
