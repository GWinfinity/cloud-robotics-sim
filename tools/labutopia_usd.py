#!/usr/bin/env python3
"""Extract a LabUtopia stage (lab_001 / lab_003) into a scene JSON + STL meshes.

Runs in ``.usdvenv`` (usd-core + numpy + scipy + trimesh; no project deps).
The output is the input of ``tools/labutopia_worlds.py`` (project venv),
which runs convex decomposition and emits the MJCF world.

What is extracted (physics-relevant content only):

* **bodies** — every prim with ``UsdPhysics.RigidBodyAPI``: its meshes (in the
  body prim's local frame, written as one STL per mesh piece), authored mass /
  density, and its world pose at author time. Meshes under a non-body prim
  that a joint anchors to the world stay static.
* **joints** — ``UsdPhysics`` joint prims: type, bodies, axis, limits, local
  frames. A joint whose body0/body1 is not itself a rigid body anchors to the
  world (PhysX semantics), which the world builder turns into a static frame.
* **statics** — ``/World`` children with meshes but no rigid-body descendants
  (table, ground, plats, the lounge booth): meshes in world frame.
* **cabinets** — ``/World/Cabinet_01|02`` reference the NVIDIA Sektion cabinet
  (an http payload, unreachable offline); the subtree is extracted from the
  local NVIDIA mirror and grafted at the Cabinet prim's world pose.

Mass rule (PhysX): authored ``physics:mass`` wins; else authored
``physics:density`` x convex-hull volume; else Isaac's default 1000 kg/m3.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
NVIDIA_MIRROR = ROOT / ".efe_stage/labutopia_nvidia_assets"
SEKTION = (
    NVIDIA_MIRROR
    / "Assets/Isaac/4.2/Isaac/Props/Sektion_Cabinet/sektion_cabinet_instanceable.usd"
)
ISAAC_DEFAULT_DENSITY = 1000.0  # kg/m3


# --------------------------------------------------------------------------- mesh helpers
def _mesh_faces(mesh) -> np.ndarray:
    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=np.int64)
    indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int64)
    if counts.size == 0 or indices.size == 0:
        return np.zeros((0, 3), dtype=np.int64)
    tris: list[np.ndarray] = []
    cursor = 0
    for c in counts:
        face = indices[cursor : cursor + c]
        cursor += c
        if c < 3:
            continue
        for k in range(1, c - 1):
            tris.append(face[[0, k, k + 1]])
    return np.stack(tris) if tris else np.zeros((0, 3), dtype=np.int64)


def _local_to_world(prim) -> np.ndarray:
    from pxr import Usd, UsdGeom

    m = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    return np.asarray(m, dtype=np.float64).T  # column-vector convention


def _quat_wxyz_to_mat(q) -> np.ndarray:
    w, x, y, z = (float(v) for v in q)
    n = math.sqrt(w * w + x * x + y * y + z * z) or 1.0
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def _compose_local_ops(prim) -> np.ndarray:
    """Compose the prim's own ordered xform ops into a column-vector 4x4.

    ComputeLocalToWorldTransform degenerates to identity for prims whose
    payload cannot be resolved offline (the Cabinet S3 references), while the
    locally authored ops still carry the real pose.
    """
    from pxr import UsdGeom

    m = np.eye(4)
    for op in UsdGeom.Xformable(prim).GetOrderedXformOps():
        v = op.Get()
        if v is None:
            continue
        name = str(op.GetOpName())
        o = np.eye(4)
        if "translate" in name:
            o[:3, 3] = [float(x) for x in v]
        elif "scale" in name:
            o[0, 0], o[1, 1], o[2, 2] = [float(x) for x in v]
        elif "orient" in name:
            o[:3, :3] = _quat_wxyz_to_mat(
                [v.GetReal(), *[float(c) for c in v.GetImaginary()]]
            )
        elif "rotateXYZ" in name:
            rx, ry, rz = (math.radians(float(c)) for c in v)
            cx, sx = math.cos(rx), math.sin(rx)
            cy, sy = math.cos(ry), math.sin(ry)
            cz, sz = math.cos(rz), math.sin(rz)
            o[:3, :3] = np.array(
                [
                    [cy * cz, -cy * sz, sy],
                    [cx * sz + sx * sy * cz, cx * cz - sx * sy * sz, -sx * cy],
                    [sx * sz - cx * sy * cz, sx * cz + cx * sy * sz, cx * cy],
                ]
            )
        m = m @ o
    return m


def _rigid_frame(xf: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """(R, t, s) of a world transform: rotation, translation, uniform scale."""
    s = float(np.cbrt(abs(np.linalg.det(xf[:3, :3]))))
    s = s if s > 1e-12 else 1.0
    return xf[:3, :3] / s, xf[:3, 3].copy(), s


def _mat_to_quat_wxyz(R: np.ndarray) -> list[float]:
    """Wxyz quaternion of a rotation matrix (w >= 0)."""
    import math

    m = np.asarray(R, dtype=np.float64)
    tr = float(np.trace(m))
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        q = [
            0.25 * s,
            (m[2, 1] - m[1, 2]) / s,
            (m[0, 2] - m[2, 0]) / s,
            (m[1, 0] - m[0, 1]) / s,
        ]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = [
            (m[2, 1] - m[1, 2]) / s,
            0.25 * s,
            (m[0, 1] + m[1, 0]) / s,
            (m[0, 2] + m[2, 0]) / s,
        ]
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = [
            (m[0, 2] - m[2, 0]) / s,
            (m[0, 1] + m[1, 0]) / s,
            0.25 * s,
            (m[1, 2] + m[2, 1]) / s,
        ]
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = [
            (m[1, 0] - m[0, 1]) / s,
            (m[0, 2] + m[2, 0]) / s,
            (m[1, 2] + m[2, 1]) / s,
            0.25 * s,
        ]
    q = np.asarray(q)
    q /= np.linalg.norm(q)
    if q[0] < 0:
        q = -q
    return [float(v) for v in q]


def _collect_meshes(body_prim) -> tuple[list[dict], np.ndarray, np.ndarray, float]:
    """Mesh pieces under `body_prim` (not crossing into another rigid body).

    Returns (pieces, R, t, s): each piece's `vertices` are WORLD-frame metres;
    (R, t, s) is the body prim's world frame (rotation, translation, uniform
    scale) so the caller can re-express points in the body frame in metres:
    ``(R.T @ (p - t).T).T``.
    """
    from pxr import Usd, UsdGeom, UsdPhysics

    pieces = []
    body_path = body_prim.GetPath()
    R, t, s = _rigid_frame(_local_to_world(body_prim))
    for prim in Usd.PrimRange(body_prim):
        if prim.GetPath() != body_path and prim.HasAPI(UsdPhysics.RigidBodyAPI):
            continue  # a nested rigid body owns its own meshes
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        pts = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
        if pts.size == 0:
            continue
        xf = _local_to_world(prim)
        pts = np.c_[pts, np.ones(len(pts))] @ xf.T
        collides = True
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            enabled = UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()
            collides = enabled is not False
        else:
            # 无 CollisionAPI 的网格在 PhysX 里不是碰撞体（视觉专用，如
            # instrument 的 8 块外壳板）——发射碰撞会把按钮/把手顶飞。
            collides = False
        pieces.append(
            {
                "name": prim.GetName(),
                "vertices": pts[:, :3],
                "triangles": _mesh_faces(mesh),
                "collides": collides,
            }
        )
    return pieces, R, t, s


def _collision_approx(body_prim) -> str:
    """USD MeshCollisionAPI approximation for a rigid body ("coacd" when any
    mesh is convexDecomposition — Isaac's setting for graspable glassware,
    whose concave rim a single hull would fill in; "none" when every mesh
    opts out of collision; else "hull").
    """
    from pxr import Usd, UsdGeom, UsdPhysics

    body_path = body_prim.GetPath()
    approxes = []
    for prim in Usd.PrimRange(body_prim):
        if prim.GetPath() != body_path and prim.HasAPI(UsdPhysics.RigidBodyAPI):
            continue
        if not prim.IsA(UsdGeom.Mesh):
            continue
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            enabled = UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()
            if enabled is False:
                approxes.append("none")
                continue
        if prim.HasAPI(UsdPhysics.MeshCollisionAPI):
            approx = UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get()
            approxes.append(str(approx) if approx else "convexHull")
        else:
            approxes.append("convexHull")
    if approxes and all(a == "none" for a in approxes):
        return "none"
    if any(a == "convexDecomposition" for a in approxes):
        return "coacd"
    return "hull"


def _collect_link_meshes(
    body_prim,
) -> tuple[list[dict], list[dict], np.ndarray, np.ndarray, float]:
    """(visual_pieces, collision_pieces, R, t, s) for a Sektion-style link:
    meshes at the composed paths `<body>/visuals/visuals` and
    `<body>/collisions/collisions` (instanceable references; namespace
    traversal skips them).
    """
    from pxr import UsdGeom

    R, t, s = _rigid_frame(_local_to_world(body_prim))
    stage = body_prim.GetStage()

    def _one(rel: str) -> dict | None:
        prim = stage.GetPrimAtPath(
            body_prim.GetPath()
            .AppendChild(rel.split("/")[0])
            .AppendChild(rel.split("/")[1])
        )
        if not prim.IsValid() or not prim.IsA(UsdGeom.Mesh):
            return None
        mesh = UsdGeom.Mesh(prim)
        pts = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
        if pts.size == 0:
            return None
        xf = _local_to_world(prim)
        pts = np.c_[pts, np.ones(len(pts))] @ xf.T
        return {
            "name": f"{body_prim.GetName()}_{rel.replace('/', '_')}",
            "vertices": pts[:, :3],
            "triangles": _mesh_faces(mesh),
        }

    visuals = [p for p in (_one("visuals/visuals"),) if p]
    collisions = [p for p in (_one("collisions/collisions"),) if p]
    return visuals, collisions, R, t, s


def _to_body_frame(pieces: list[dict], R: np.ndarray, t: np.ndarray) -> list[dict]:
    """Re-express world-frame piece vertices in the body frame, in metres."""
    out = []
    for piece in pieces:
        v = (R.T @ (piece["vertices"] - t).T).T
        out.append({**piece, "vertices": v})
    return out


def _mass_properties(pieces: list[dict]) -> tuple[float, np.ndarray, np.ndarray]:
    """(volume, com, inertia tensor about com) from world-frame vertices,
    unit density — hull volume per piece, bbox inertia (structural fidelity,
    same approximation as tools/yamlab_usd.py).
    """
    total_v = 0.0
    weighted_c = np.zeros(3)
    i_origin = np.zeros((3, 3))
    for piece in pieces:
        verts = piece["vertices"][np.isfinite(piece["vertices"]).all(axis=1)]
        if len(verts) < 4:
            continue
        volume = _hull_volume(verts)
        if volume <= 0:
            continue
        lo, hi = verts.min(axis=0), verts.max(axis=0)
        centroid = (lo + hi) / 2.0
        dims = np.maximum(hi - lo, 1e-6)
        ixx = volume * (dims[1] ** 2 + dims[2] ** 2) / 12.0
        iyy = volume * (dims[0] ** 2 + dims[2] ** 2) / 12.0
        izz = volume * (dims[0] ** 2 + dims[1] ** 2) / 12.0
        total_v += volume
        weighted_c += volume * centroid
        # parallel axis to the common origin
        i_origin += np.diag([ixx, iyy, izz]) + volume * (
            np.eye(3) * float(centroid @ centroid) - np.outer(centroid, centroid)
        )
    if total_v <= 0:
        return 0.0, np.zeros(3), np.zeros((3, 3))
    com = weighted_c / total_v
    i_com = i_origin - total_v * (np.eye(3) * float(com @ com) - np.outer(com, com))
    return total_v, com, i_com


def _hull_volume(verts: np.ndarray) -> float:
    from scipy.spatial import ConvexHull, QhullError

    verts = verts[np.isfinite(verts).all(axis=1)]
    if len(verts) < 4:
        return 0.0
    try:
        return float(ConvexHull(verts).volume)
    except QhullError:
        lo, hi = verts.min(axis=0), verts.max(axis=0)
        return float(np.maximum(hi - lo, 1e-9).prod())


def _mass_of(prim, volume: float) -> tuple[float, str]:
    """(mass, source): authored mass > authored density x hull volume > default."""
    mass_attr = prim.GetAttribute("physics:mass")
    mass = float(mass_attr.Get()) if mass_attr and mass_attr.Get() is not None else 0.0
    if mass > 0:
        return mass, "authored"
    dens_attr = prim.GetAttribute("physics:density")
    density = (
        float(dens_attr.Get()) if dens_attr and dens_attr.Get() is not None else 0.0
    )
    if density > 0:
        return density * volume, f"density({density})xvolume"
    return ISAAC_DEFAULT_DENSITY * volume, "default_density"


def _write_stl(path: Path, vertices: np.ndarray, triangles: np.ndarray) -> None:
    import trimesh

    path.parent.mkdir(parents=True, exist_ok=True)
    trimesh.Trimesh(vertices=vertices, faces=triangles, process=False).export(str(path))


# --------------------------------------------------------------------------- stage walk
def extract_stage(stage_path: Path, out_dir: Path, graft_cabinets: bool = True) -> dict:
    """Walk the stage: bodies/joints/statics/cabinets -> scene.json + meshes/."""
    from pxr import Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.Open(str(stage_path))
    out_dir.mkdir(parents=True, exist_ok=True)
    mesh_dir = out_dir / "meshes"
    scene: dict = {
        "stage": str(stage_path),
        "bodies": [],
        "joints": [],
        "statics": [],
        "cabinets": [],
    }

    rigid_paths = {
        str(p.GetPath()) for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)
    }

    # ---- bodies
    for path in sorted(rigid_paths):
        prim = stage.GetPrimAtPath(path)
        pieces_w, R, t, s = _collect_meshes(prim)
        volume, com_w, i_com_w = _mass_properties(pieces_w)
        mass, mass_src = _mass_of(prim, volume)
        # body-frame (metres) geometry + inertia
        pieces_b = _to_body_frame(pieces_w, R, t)
        com_b = R.T @ (com_w - t)
        i_com_b = R.T @ i_com_w @ R
        name = path.strip("/").replace("/", "__")
        mesh_files = []
        for i, piece in enumerate(pieces_b):
            fn = f"{name}__{i}_{piece['name']}.stl"
            _write_stl(mesh_dir / fn, piece["vertices"], piece["triangles"])
            mesh_files.append(fn)
        scene["bodies"].append(
            {
                "path": path,
                "name": name,
                "meshes": mesh_files,
                "collision": _collision_approx(prim),
                "mass": mass,
                "mass_source": mass_src,
                "volume_m3": volume,
                "com_body": com_b.tolist(),
                "inertia_body": i_com_b.tolist(),
                "world_pose": _local_to_world(prim).tolist(),
                "world_pos": t.tolist(),
                "world_quat_wxyz": _mat_to_quat_wxyz(R),
                "frame_scale": s,
            }
        )

    # ---- joints
    for prim in stage.Traverse():
        if not prim.IsA(UsdPhysics.Joint):
            continue
        j = UsdPhysics.Joint(prim)
        type_name = prim.GetTypeName()
        axis = None
        lower = upper = None
        if type_name == "PhysicsRevoluteJoint":
            rj = UsdPhysics.RevoluteJoint(prim)
            axis = str(rj.GetAxisAttr().Get())
            lower = float(rj.GetLowerLimitAttr().Get())
            upper = float(rj.GetUpperLimitAttr().Get())
        elif type_name == "PhysicsPrismaticJoint":
            pj = UsdPhysics.PrismaticJoint(prim)
            axis = str(pj.GetAxisAttr().Get())
            lower = float(pj.GetLowerLimitAttr().Get())
            upper = float(pj.GetUpperLimitAttr().Get())

        def _frame(attr_pos, attr_rot):
            pos = attr_pos.Get()
            rot = attr_rot.Get()
            q = (
                [rot.GetReal(), *rot.GetImaginary()]
                if rot is not None
                else [1.0, 0.0, 0.0, 0.0]
            )
            return {
                "pos": [float(v) for v in (pos or (0, 0, 0))],
                "quat_wxyz": [float(v) for v in q],
            }

        scene["joints"].append(
            {
                "path": str(prim.GetPath()),
                "type": type_name,
                "body0": [str(x) for x in j.GetBody0Rel().GetTargets()],
                "body1": [str(x) for x in j.GetBody1Rel().GetTargets()],
                "axis": axis,
                "lower": lower,
                "upper": upper,
                "local0": _frame(j.GetLocalPos0Attr(), j.GetLocalRot0Attr()),
                "local1": _frame(j.GetLocalPos1Attr(), j.GetLocalRot1Attr()),
            }
        )

    # ---- statics: /World children with meshes but no rigid-body descendants
    world = stage.GetPrimAtPath("/World")
    # every /World child's first xform op (the placement roots' authored translates)
    scene["world_children"] = {}
    for child in world.GetChildren():
        if child.IsA(UsdGeom.Camera):
            continue
        ops = UsdGeom.Xformable(child).GetOrderedXformOps()
        v = ops[0].Get() if ops else None
        try:
            scene["world_children"][str(child.GetPath())] = [float(x) for x in v]
        except TypeError:
            scene["world_children"][str(child.GetPath())] = []

    def _emit_static(cpath: str, meshes_prim) -> None:
        pieces, _R, _t, _s = _collect_meshes(meshes_prim)
        if not pieces:
            return  # e.g. an unresolved payload (Cabinet) — handled below
        name = cpath.strip("/").replace("/", "__")
        mesh_files = []
        for i, piece in enumerate(pieces):
            fn = f"static__{name}__{i}_{piece['name']}.stl"
            _write_stl(mesh_dir / fn, piece["vertices"], piece["triangles"])
            mesh_files.append(fn)
        origin = _local_to_world(meshes_prim)[:3, 3]
        scene["statics"].append(
            {
                "path": cpath,
                "name": name,
                "meshes": mesh_files,
                "mesh_collides": [bool(p.get("collides", True)) for p in pieces],
                "origin_world": [float(v) for v in origin],
            }
        )

    for child in world.GetChildren():
        cpath = str(child.GetPath())
        if child.GetTypeName() in (
            "Scope",
            "PhysicsScene",
            "CylinderLight",
            "DomeLight",
        ) or cpath.endswith("/Looks"):
            continue
        if child.GetName() in ("Looks", "PhysicsScene"):
            continue
        has_rb = any(str(p.GetPath()) in rigid_paths for p in Usd.PrimRange(child))
        if not has_rb:
            _emit_static(cpath, child)
            continue
        # rigid-bearing child: mesh prims outside any rigid prim are the
        # device's static parts (e.g. heat_device's plate, DryingBox panels);
        # in Isaac they move with the parent's xform — emit per-prim statics.
        for p in Usd.PrimRange(child):
            if not p.IsA(UsdGeom.Mesh):
                continue
            anc, under = p, False
            while anc is not None and anc.IsValid():
                if str(anc.GetPath()) in rigid_paths:
                    under = True
                    break
                if anc.GetPath() == child.GetPath():
                    break
                anc = anc.GetParent()
            if not under:
                _emit_static(str(p.GetPath()), p)

    # ---- cabinets: graft the Sektion subtree at each Cabinet prim's pose
    if graft_cabinets and SEKTION.is_file():
        for child in world.GetChildren():
            if not child.GetName().startswith("Cabinet"):
                continue
            # Cabinet prim 是对 S3 外部资产的 payload 引用（离线不可解析），
            # ComputeLocalToWorldTransform 退化为单位阵；但它本地的 xform ops
            # （world_children 同款来源）带有真实的存放位姿——逐 op 组合。
            cxf = _compose_local_ops(child)
            cab = extract_sektion(SEKTION, mesh_dir, child.GetName())
            cab["world_pose"] = cxf.tolist()
            cab["graft_path"] = str(child.GetPath())
            scene["cabinets"].append(cab)

    (out_dir / "scene.json").write_text(
        json.dumps(scene, indent=1) + "\n", encoding="utf-8"
    )
    return scene


def extract_sektion(sektion_path: Path, mesh_dir: Path, prefix: str) -> dict:
    """The Sektion cabinet as its own mini-scene (bodies + joints), meshes in
    the cabinet root's local frame.
    """
    from pxr import Usd, UsdPhysics

    stage = Usd.Stage.Open(str(sektion_path))
    root = stage.GetPrimAtPath("/cabinet")
    root_inv = np.linalg.inv(_local_to_world(root))
    cab: dict = {"source": str(sektion_path), "bodies": [], "joints": []}
    rigid = {
        str(p.GetPath()) for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)
    }
    for path in sorted(rigid):
        prim = stage.GetPrimAtPath(path)
        pieces_w, col_w, R, t, s = _collect_link_meshes(prim)
        volume, com_w, i_com_w = _mass_properties(pieces_w or col_w)
        mass, mass_src = _mass_of(prim, volume)
        pieces_b = _to_body_frame(pieces_w, R, t)
        col_b = _to_body_frame(col_w, R, t)
        com_b = R.T @ (com_w - t)
        i_com_b = R.T @ i_com_w @ R
        # body pose cabinet-relative
        rel = root_inv @ _local_to_world(prim)
        rel_R, rel_t, _ = _rigid_frame(rel)
        name = f"{prefix}__" + path.strip("/").replace("/", "__")
        mesh_files = []
        for i, piece in enumerate(pieces_b):
            fn = f"{name}__{i}_{piece['name']}.stl"
            _write_stl(mesh_dir / fn, piece["vertices"], piece["triangles"])
            mesh_files.append(fn)
        col_files = []
        for i, piece in enumerate(col_b):
            fn = f"{name}__col{i}_{piece['name']}.stl"
            _write_stl(mesh_dir / fn, piece["vertices"], piece["triangles"])
            col_files.append(fn)
        cab["bodies"].append(
            {
                "path": path,
                "name": name,
                "meshes": mesh_files,
                "collision_meshes": col_files,
                "mass": mass,
                "mass_source": mass_src,
                "volume_m3": volume,
                "com_body": com_b.tolist(),
                "inertia_body": i_com_b.tolist(),
                "cabinet_pos": rel_t.tolist(),
                "cabinet_quat_wxyz": _mat_to_quat_wxyz(rel_R),
            }
        )
    for prim in stage.Traverse():
        if not prim.IsA(UsdPhysics.Joint):
            continue
        j = UsdPhysics.Joint(prim)
        type_name = prim.GetTypeName()
        axis = lower = upper = None
        if type_name == "PhysicsRevoluteJoint":
            rj = UsdPhysics.RevoluteJoint(prim)
            axis = str(rj.GetAxisAttr().Get())
            lower = float(rj.GetLowerLimitAttr().Get())
            upper = float(rj.GetUpperLimitAttr().Get())
        elif type_name == "PhysicsPrismaticJoint":
            pj = UsdPhysics.PrismaticJoint(prim)
            axis = str(pj.GetAxisAttr().Get())
            lower = float(pj.GetLowerLimitAttr().Get())
            upper = float(pj.GetUpperLimitAttr().Get())

        def _frame(attr_pos, attr_rot):
            pos = attr_pos.Get()
            rot = attr_rot.Get()
            q = (
                [rot.GetReal(), *rot.GetImaginary()]
                if rot is not None
                else [1.0, 0.0, 0.0, 0.0]
            )
            return {
                "pos": [float(v) for v in (pos or (0, 0, 0))],
                "quat_wxyz": [float(v) for v in q],
            }

        cab["joints"].append(
            {
                "path": str(prim.GetPath()),
                "type": type_name,
                "body0": [str(x) for x in j.GetBody0Rel().GetTargets()],
                "body1": [str(x) for x in j.GetBody1Rel().GetTargets()],
                "axis": axis,
                "lower": lower,
                "upper": upper,
                "local0": _frame(j.GetLocalPos0Attr(), j.GetLocalRot0Attr()),
                "local1": _frame(j.GetLocalPos1Attr(), j.GetLocalRot1Attr()),
            }
        )
    return cab


def main() -> int:
    """CLI: extract one lab stage USD into a scene dir."""
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", help="lab_001.usd / lab_003.usd")
    ap.add_argument("--out", required=True, help="output dir (scene.json + meshes/)")
    ap.add_argument("--no-cabinets", action="store_true")
    args = ap.parse_args()
    scene = extract_stage(
        Path(args.stage), Path(args.out), graft_cabinets=not args.no_cabinets
    )
    print(
        f"bodies={len(scene['bodies'])} joints={len(scene['joints'])} "
        f"statics={len(scene['statics'])} cabinets={len(scene['cabinets'])}"
    )
    for b in scene["bodies"]:
        print(
            f"  body {b['path']}: {len(b['meshes'])} meshes, {b['mass']:.4f} kg ({b['mass_source']})"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
