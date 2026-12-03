#!/usr/bin/env python3
"""Extract the ManiGuard long-finger Franka from its USDA into an MJCF robot.

Parses ``assets/maniguard/robots/usd/franka_panda_longfinger.usda`` (HF
IDEAS-Lab-Northwestern/franka-panda-longfinger @ 5f65ec0a, Apache-2.0)
with usd-core (run inside ``.usdvenv``) and bakes:

* ``assets/maniguard/robots/maniguard_franka.mjcf`` — 9 movable joints
  (7 arm + 2 finger) with limits/drives/inertials, meshes as assets;
* ``assets/maniguard/robots/meshes/<body>.obj`` — per-body collision
  meshes (the "/colliders/" subtrees; the long fin-ray finger geometry is
  what the grasp judging depends on).

Same pattern as tools/yamlab_arm.py (USD row-vector matrices; mesh-local
-> owner-local via ``p @ M_mesh @ inv(M_owner)``).

Usage::

    .usdvenv/Scripts/python.exe tools/maniguard_robot.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
USDA = ROOT / "assets/maniguard/robots/usd/franka_panda_longfinger.usda"
OUT_MJCF = ROOT / "assets/maniguard/robots/maniguard_franka.xml"
MESH_DIR = ROOT / "assets/maniguard/robots/meshes"
OUT_TEMPLATE = ROOT / "assets/maniguard/robots/maniguard_franka.template.json"


def _t3(v):
    return np.asarray(v, dtype=np.float64)[:3]


def _t4(v):
    if hasattr(v, "GetReal"):  # pxr.Gf.Quatf
        im = v.GetImaginary()
        return np.array([v.GetReal(), im[0], im[1], im[2]], dtype=np.float64)
    a = np.asarray(v, dtype=np.float64).reshape(-1)
    return np.array([a[0], a[1], a[2], a[3]])


def q_to_mat(q):
    """Quaternion wxyz -> 3x3 rotation matrix."""
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def mat_to_quat(m):
    """3x3 rotation matrix -> quaternion wxyz."""
    tr = np.trace(m)
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2
        return np.array(
            [
                0.25 * s,
                (m[2, 1] - m[1, 2]) / s,
                (m[0, 2] - m[2, 0]) / s,
                (m[1, 0] - m[0, 1]) / s,
            ]
        )
    i = int(np.argmax(np.diag(m)))
    j, k = (i + 1) % 3, (i + 2) % 3
    s = np.sqrt(m[i, i] - m[j, j] - m[k, k] + 1.0) * 2
    q = np.empty(4)
    q[i + 1] = 0.25 * s
    q[0] = (m[k, j] - m[j, k]) / s
    q[j + 1] = (m[j, i] + m[i, j]) / s
    q[k + 1] = (m[k, i] + m[i, k]) / s
    return q


def tform(p, q):
    """Homogeneous transform from position + wxyz quaternion."""
    m = np.eye(4)
    m[:3, :3] = q_to_mat(q)
    m[:3, 3] = p
    return m


def extract() -> dict:
    """Parse the USDA into a JSON-serializable joint/body/mesh tree."""
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(USDA))

    joints = []
    for prim in stage.Traverse():
        tn = prim.GetTypeName()
        if tn not in (
            "PhysicsRevoluteJoint",
            "PhysicsPrismaticJoint",
            "PhysicsFixedJoint",
        ):
            continue
        a = {x.GetName(): x.Get() for x in prim.GetAttributes() if x.Get() is not None}
        body0 = body1 = None
        for r in prim.GetRelationships():
            if r.GetName() == "physics:body0":
                body0 = str(r.GetTargets()[0])
            elif r.GetName() == "physics:body1":
                body1 = str(r.GetTargets()[0])
        limits = None
        if "physics:lowerLimit" in a:
            lo, hi = float(a["physics:lowerLimit"]), float(a["physics:upperLimit"])
            if tn == "PhysicsRevoluteJoint":
                lo, hi = float(np.deg2rad(lo)), float(np.deg2rad(hi))
            limits = [lo, hi]
        drive_force = a.get("drive:angular:physics:maxForce") or a.get(
            "drive:linear:physics:maxForce"
        )
        joints.append(
            {
                "name": prim.GetName(),
                "type": (
                    "hinge"
                    if tn == "PhysicsRevoluteJoint"
                    else "slide" if tn == "PhysicsPrismaticJoint" else "fixed"
                ),
                "parent": body0,
                "child": body1,
                "pos0": _t3(a.get("physics:localPos0", (0, 0, 0))),
                "rot0": _t4(a.get("physics:localRot0", (1, 0, 0, 0))),
                "pos1": _t3(a.get("physics:localPos1", (0, 0, 0))),
                "rot1": _t4(a.get("physics:localRot1", (1, 0, 0, 0))),
                "limits": limits,
                "max_force": float(drive_force) if drive_force else None,
                "armature": a.get("physxJoint:armature", 0.0),
            }
        )

    child_names = {j["child"] for j in joints}
    roots = [j for j in joints if j["parent"] not in child_names]
    by_parent: dict[str, list[dict]] = {}
    for j in joints:
        by_parent.setdefault(j["parent"], []).append(j)

    world: dict[str, np.ndarray] = {}
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Xformable):
            continue
        xf = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(
            Usd.TimeCode.Default()
        )
        world[str(prim.GetPath())] = np.asarray(xf)

    body_meshes: dict[str, list[dict]] = {}
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        path = str(prim.GetPath())
        owner = None
        for cand in sorted(world, key=len, reverse=True):
            if path == cand or path.startswith(cand + "/"):
                if cand in child_names or cand.endswith("/franka_panda"):
                    owner = cand
                    break
        if owner is None:
            continue
        mesh = UsdGeom.Mesh(prim)
        pts = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
        if pts.size == 0:
            continue
        xf = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(
            Usd.TimeCode.Default()
        )
        # USD 矩阵为行向量约定：mesh-local -> owner-local = p @ M_mesh @ inv(M_owner)
        local = (
            np.c_[pts, np.ones(len(pts))] @ np.asarray(xf) @ np.linalg.inv(world[owner])
        )
        counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=np.int64)
        indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int64)
        tris = []
        cur = 0
        for c in counts:
            face = indices[cur : cur + c]
            cur += c
            for k in range(1, c - 1):
                tris.append([face[0], face[k], face[k + 1]])
        body_meshes.setdefault(owner, []).append(
            {
                "name": f"{prim.GetName()}_{len(tris)}",
                "collider": ("/colliders/" in path) or ("_col_" in prim.GetName()),
                "vertices": local[:, :3].tolist(),
                "triangles": [[int(i) for i in t] for t in tris],
            }
        )

    bodies = {}
    for prim in stage.Traverse():
        path = str(prim.GetPath())
        if path not in child_names and not path.endswith("/franka_panda"):
            continue
        a = {x.GetName(): x.Get() for x in prim.GetAttributes() if x.Get() is not None}
        if "physics:mass" not in a:
            continue
        bodies[path] = {
            "mass": float(a["physics:mass"]),
            "com": _t3(a.get("physics:centerOfMass", (0, 0, 0))),
            "diag_inertia": _t3(a.get("physics:diagonalInertia", (0, 0, 0))),
            "principal_axes": _t4(a.get("physics:principalAxes", (1, 0, 0, 0))),
        }

    def emit(joint: dict) -> dict:
        body = joint["child"]
        cj = tform(joint["pos1"], joint["rot1"])
        cj_inv = np.linalg.inv(cj)
        info = bodies.get(
            body,
            {
                "mass": 0.0,
                "com": [0, 0, 0],
                "diag_inertia": [0, 0, 0],
                "principal_axes": [1, 0, 0, 0],
            },
        )
        com_j = cj_inv @ np.r_[info["com"], 1.0]
        node = {
            "name": joint["name"],
            "joint_type": joint["type"],
            "pos": joint["pos0"].tolist(),
            "quat_wxyz": joint["rot0"].tolist(),
            "limits": joint["limits"],
            "max_force": joint["max_force"],
            "armature": joint["armature"],
            "mass": float(info["mass"]),
            "com": np.asarray(com_j[:3]).tolist(),
            "diag_inertia": np.asarray(info["diag_inertia"]).tolist(),
            "principal_axes": np.asarray(info["principal_axes"]).tolist(),
            "meshes": [],
            "children": [],
        }
        for m in body_meshes.get(body, []):
            v = np.asarray(m["vertices"])
            v = (cj_inv[:3, :3] @ v.T).T + cj_inv[:3, 3]
            node["meshes"].append({**m, "vertices": v.tolist()})
        for child_j in by_parent.get(body, []):
            node["children"].append(emit(child_j))
        return node

    template = [emit(j) for j in roots]
    base_frame = str(roots[0]["parent"]) if roots else ""
    out = {
        "base": base_frame,
        "base_frame_quat_wxyz": (
            mat_to_quat(world[base_frame][:3, :3]).tolist()
            if base_frame in world
            else [1.0, 0.0, 0.0, 0.0]
        ),
        "base_meshes": body_meshes.get(base_frame, []),
        "arms": template,
    }
    return out


def _obj(vertices, triangles) -> str:
    lines = ["# maniguard_franka collision mesh"]
    lines += [f"v {x:.6g} {y:.6g} {z:.6g}" for x, y, z in vertices]
    lines += [f"f {a + 1} {b + 1} {c + 1}" for a, b, c in triangles]
    return "\n".join(lines) + "\n"


def bake_mjcf(template: dict) -> str:
    """Bake the template into a standalone MJCF robot with mesh assets."""
    mesh_files: dict[str, str] = {}
    MESH_DIR.mkdir(parents=True, exist_ok=True)

    def register_mesh(name: str, vertices, triangles) -> str:
        safe = "".join(c if c.isalnum() else "_" for c in name)[:60]
        fname = f"{safe}.obj"
        path = MESH_DIR / fname
        if not path.exists():
            path.write_text(_obj(vertices, triangles), encoding="utf-8")
        return fname

    def emit_body(node: dict, indent: int) -> list[str]:
        pad = "  " * indent
        lines = [
            f'{pad}<body name="{node["name"]}" pos="{" ".join(f"{v:.6g}" for v in node["pos"])}" quat="{" ".join(f"{v:.6g}" for v in node["quat_wxyz"])}">'
        ]
        if node["joint_type"] != "fixed":
            limits = node.get("limits")
            lim = (
                f' range="{limits[0]:.6g} {limits[1]:.6g}" limited="true"'
                if limits
                else ""
            )
            lines.append(
                f'{pad}  <joint name="{node["name"]}" type="{node["joint_type"]}"{lim} armature="{node.get("armature") or 0.0}"/>'
            )
        mass = float(node.get("mass") or 0.0)
        if mass > 0:
            com = " ".join(f"{v:.6g}" for v in node["com"])
            axes = node["principal_axes"]
            if not axes or float(np.linalg.norm(np.asarray(axes, dtype=float))) < 0.5:
                axes = [1.0, 0.0, 0.0, 0.0]
            axes_s = " ".join(f"{v:.6g}" for v in axes)
            inertia = np.asarray(node["diag_inertia"], dtype=float)
            if inertia.max() <= 0:
                # USD 缺惯量：由碰撞网格 bbox 合成 box 惯量（米制）
                pts = []
                for m in node["meshes"]:
                    pts.extend(m["vertices"])
                if pts:
                    arr = np.asarray(pts, dtype=float)
                    lo, hi = arr.min(axis=0), arr.max(axis=0)
                    dims = np.maximum(hi - lo, 1e-3)
                    inertia = (
                        mass
                        / 12.0
                        * np.array(
                            [
                                dims[1] ** 2 + dims[2] ** 2,
                                dims[0] ** 2 + dims[2] ** 2,
                                dims[0] ** 2 + dims[1] ** 2,
                            ]
                        )
                    )
                else:
                    inertia = np.full(3, mass * 1e-4)
            inertia_s = " ".join(f"{v:.6g}" for v in inertia)
            lines.append(
                f'{pad}  <inertial pos="{com}" quat="{axes_s}" mass="{mass:.6g}" diaginertia="{inertia_s}"/>'
            )
        for m in node["meshes"]:
            if not m["collider"]:
                continue
            fname = register_mesh(
                f'{node["name"]}_{m["name"]}', m["vertices"], m["triangles"]
            )
            mesh_files[fname] = fname
            lines.append(
                f'{pad}  <geom type="mesh" mesh="{fname}" contype="1" conaffinity="1"/>'
            )
        for c in node["children"]:
            lines += emit_body(c, indent + 1)
        lines.append(f"{pad}</body>")
        return lines

    # 先产 body 树（期间注册全部网格），再写 asset 表
    body_lines: list[str] = []
    body_lines.append(
        f'    <body name="franka_panda" pos="0 0 0" quat="{" ".join(f"{v:.6g}" for v in template["base_frame_quat_wxyz"])}">'
    )
    for m in template.get("base_meshes") or []:
        if m["collider"]:
            fname = register_mesh(f'base_{m["name"]}', m["vertices"], m["triangles"])
            mesh_files[fname] = fname
            body_lines.append(f'      <geom type="mesh" mesh="{fname}"/>')
    for arm in template["arms"]:
        body_lines += emit_body(arm, 3)
    body_lines.append("    </body>")

    lines = [
        '<mujoco model="maniguard_franka">',
        '  <compiler angle="radian" coordinate="local" inertiafromgeom="false"/>',
        "  <asset>",
    ]
    for fname in sorted(mesh_files):
        lines.append(f'    <mesh name="{fname}" file="meshes/{fname}"/>')
    lines.append("  </asset>")
    lines.append("  <worldbody>")
    lines += body_lines
    lines.append("  </worldbody>")
    lines.append("</mujoco>")
    return "\n".join(lines)


def main() -> int:
    """Extract + bake the MJCF robot (run inside .usdvenv)."""
    template = extract()
    OUT_TEMPLATE.write_text(json.dumps(template), encoding="utf-8")
    OUT_MJCF.write_text(bake_mjcf(template), encoding="utf-8")
    n_j = sum(1 for _ in str(template).split('"name"')) - 1
    print(f"template -> {OUT_TEMPLATE}")
    print(f"mjcf -> {OUT_MJCF}")
    print(f"meshes -> {MESH_DIR} ({len(list(MESH_DIR.glob('*.obj')))} objs)")
    print(f"joint-ish nodes: {n_j}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
