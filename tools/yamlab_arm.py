#!/usr/bin/env python3
"""Extract the YAMLab YAM arm (yamlab/robot/yam/arm/yam.usd) into an MJCF
kinematic subtree that tools/yamlab_worlds.py instantiates twice per task.

Isaac/PhysX conventions (same family as the SAPIEN findings):
* every 1-dof joint's motion axis is +x of the JOINT frame
  (``physics:axis = X`` on PhysicsRevoluteJoint / PhysicsPrismaticJoint,
  joint frames given by localPos0/localRot0 in the parent body and
  localPos1/localRot1 in the child body)
* revolute limits are stored in DEGREES in USD Physics
* links carry explicit physics:mass / centerOfMass / diagonalInertia /
  principalAxes (quaternion of the inertia frame)
* the parallel gripper is two prismatic joints (left_finger /
  right_finger, range [-0.0475, 0] m, yamlab mirrors the command)

MJCF mapping (identical composition to tools/pandadyn_mini_pin.py):
child MJCF body frame := the JOINT frame; body pos/quat = localPos0/
localRot0 (in the parent body frame); hinge/slide axis is always "1 0 0";
geoms and inertial are transformed from the child body frame by cj^-1
(the inverse of localPos1/localRot1).

Run inside .usdvenv (usd-core).  Output: assets/yamlab/arm_template.json
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
YAM = ROOT / ".efe_stage/yamlab_repo/yamlab/robot/yam/arm/yam.usd"
OUT = ROOT / "assets/yamlab/arm_template.json"

# quaternion helpers (wxyz)


def q_to_mat(q):
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def mat_to_quat(m):
    t = np.trace(m)
    if t > 0:
        s = 0.5 / np.sqrt(t + 1.0)
        return np.array([0.25 / s, (m[2, 1] - m[1, 2]) * s, (m[0, 2] - m[2, 0]) * s, (m[1, 0] - m[0, 1]) * s])
    i = int(np.argmax(np.diag(m)))
    j, k = (i + 1) % 3, (i + 2) % 3
    s = 2.0 * np.sqrt(max(1.0 + m[i, i] - m[j, j] - m[k, k], 1e-12))
    q = np.zeros(4)
    q[0] = (m[k, j] - m[j, k]) / s
    q[1 + i] = 0.25 * s
    q[1 + j] = (m[j, i] + m[i, j]) / s
    q[1 + k] = (m[k, i] + m[i, k]) / s
    return q


def T(p, q):
    m = np.eye(4)
    m[:3, :3] = q_to_mat(np.asarray(q, dtype=np.float64))
    m[:3, 3] = np.asarray(p, dtype=np.float64)
    return m


def _t3(v):
    v = list(v)
    return [float(v[0]), float(v[1]), float(v[2])]


def _t4(v):
    try:
        v = list(v)
        return [float(v[0]), float(v[1]), float(v[2]), float(v[3])]
    except TypeError:
        # pxr.Gf.Quatf: w + imaginary
        im = v.imaginary
        return [float(v.real), float(im[0]), float(im[1]), float(im[2])]


def extract():
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(YAM))

    # --- gather joints -----------------------------------------------------
    joints = []
    for prim in stage.Traverse():
        tn = prim.GetTypeName()
        if tn not in ("PhysicsRevoluteJoint", "PhysicsPrismaticJoint"):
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
                lo, hi = np.deg2rad(lo), np.deg2rad(hi)
            limits = [lo, hi]
        drive_force = a.get("drive:angular:physics:maxForce") or a.get(
            "drive:linear:physics:maxForce"
        )
        joints.append(
            {
                "name": prim.GetName(),
                "type": "hinge" if tn == "PhysicsRevoluteJoint" else "slide",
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

    # --- body world transforms within the stage (rest pose) -----------------
    world: dict[str, np.ndarray] = {}
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Xformable):
            continue
        xf = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(
            Usd.TimeCode.Default()
        )
        world[str(prim.GetPath())] = np.asarray(xf)

    def body_frame(path: str) -> np.ndarray:
        return world[path]

    # --- meshes per body (in body frame) ------------------------------------
    body_meshes: dict[str, list[dict]] = {}
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        path = str(prim.GetPath())
        # owning body = deepest ancestor that is a joint child or the arm base
        owner = None
        for cand in sorted(world, key=len, reverse=True):
            if path == cand or path.startswith(cand + "/"):
                if cand in child_names or cand.endswith("/arm"):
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
        # USD matrices are row-vector convention (v_world = v_local @ M), so
        # mesh-local -> owner-local is p @ M_mesh @ inv(M_owner) — transposing
        # here scatters parts across the arm (the 55 cm "finger" bug).
        local = (
            np.c_[pts, np.ones(len(pts))]
            @ np.asarray(xf)
            @ np.linalg.inv(body_frame(owner))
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
                "collider": "/colliders/" in path,
                "vertices": local[:, :3].tolist(),
                "triangles": [[int(i) for i in t] for t in tris],
            }
        )

    # --- bodies (mass properties) -------------------------------------------
    bodies = {}
    for prim in stage.Traverse():
        path = str(prim.GetPath())
        if path not in child_names and not path.endswith("/arm"):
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

    # --- emit MJCF-oriented tree --------------------------------------------
    def emit(joint: dict) -> dict:
        body = joint["child"]
        cj = T(joint["pos1"], joint["rot1"])
        cj_inv = np.linalg.inv(cj)
        info = bodies.get(body, {"mass": 0.0, "com": [0, 0, 0], "diag_inertia": [0, 0, 0], "principal_axes": [1, 0, 0, 0]})
        com_j = cj_inv @ np.r_[info["com"], 1.0]
        node = {
            "name": joint["name"],
            "joint_type": joint["type"],
            "pos": joint["pos0"],
            "quat_wxyz": joint["rot0"],
            "limits": joint["limits"],
            "max_force": joint["max_force"],
            "armature": joint["armature"],
            "mass": info["mass"],
            "com": com_j[:3].tolist(),
            "diag_inertia": info["diag_inertia"],
            "principal_axes": info["principal_axes"],
            "meshes": [],
            "children": [],
        }
        for m in body_meshes.get(body, []):
            v = np.asarray(m["vertices"])
            v = (cj_inv[:3, :3] @ v.T).T + cj_inv[:3, 3]
            node["meshes"].append(
                {**m, "vertices": v.tolist()}
            )
        for child_j in by_parent.get(body, []):
            node["children"].append(emit(child_j))
        return node

    template = [emit(j) for j in roots]
    base_frame = str(roots[0]["parent"]) if roots else ""
    out = {
        "base": base_frame,
        "base_frame_quat_wxyz": mat_to_quat(
            body_frame(base_frame)[:3, :3]
        ).tolist()
        if base_frame in world
        else [1.0, 0.0, 0.0, 0.0],
        "base_meshes": body_meshes.get(base_frame, []),
        "arms": template,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out), encoding="utf-8")
    n_j = len(joints)
    n_m = sum(len(v) for v in body_meshes.values())
    print(f"joints={n_j} bodies={len(bodies)} meshes={n_m} -> {OUT}")
    for j in joints:
        print(" ", j["name"], j["type"], "child=", j["child"].rsplit("/", 1)[-1], "lim=", j["limits"])


if __name__ == "__main__":
    extract()
