#!/usr/bin/env python3
"""Compose RoboLab EFE task worlds into whole-world MJCF packs.

Unlike RoboDojo (layout composition), a robolab ``instance.json`` carries the
ENTIRE frozen scene state (``initial_state``): the DROID Franka+Robotiq
robot's 13 joint positions + every rigid object's root pose/velocity — the
world is a STATE RESTORE, not a layout bake. This exporter writes, per task:

* ``<task>.xml`` — table (static box from the instance bounds) + the
  Franka+Robotiq robot (``tools/robolab_robot.py`` template, 13 movable
  joints with the 8 actuated ones getting ``<position>`` actuators) + task
  objects (free bodies at their frozen root poses, meshes from the mirrored
  RoboLab object USDs via ``tools/robodojo_usd.py``);
* ``<task>.qpos.npy`` / ``.qvel.npy`` — the frozen world DOF vector
  (13 robot joints, then each free body's 7 pose entries);
* ``<task>.meta.json`` — qpos_names, per-object free-body table, robot joint
  table (for the judge's gripper/joint reads), catalog mass/friction.

Run inside ``.usdvenv`` (usd-core + numpy + trimesh + fast_simplification).

Usage::

    .usdvenv/Scripts/python.exe tools/robolab_worlds.py --task robolab-banana-in-bowl-i00
    .usdvenv/Scripts/python.exe tools/robolab_worlds.py --all
"""

from __future__ import annotations

from efe_import.paths import discover_repo_root

import argparse
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

ROOT = discover_repo_root()
sys.path.insert(0, str(ROOT / "tools"))

from robodojo_usd import load_object_geometry  # noqa: E402
from robolab_robot import load_robot_template  # noqa: E402

UPSTREAM = ROOT / "data/efe/upstream/tasks/robolab"
ASSETS = ROOT / "assets/robolab"
OBJECTS_CATALOG = ASSETS / "assets/objects/object_catalog.json"
ASSET_MAP = ROOT / "data/efe/compile/robolab.assets.json"
OUT = ROOT / "assets/robolab/worlds"
MESHDIR = ROOT / "assets/robolab/assets_gen"

#: The 8 actuated robot joints (7 arm + the Robotiq drive pair) with the
#: upstream ImplicitActuator gains (robolab/robots/droid.py): shoulder
#: kp=1000/kd=200, forearm kp=400/kd=80, gripper kp=2000/kd=100.
_ARM_GAINS = {
    "panda_joint1": (1000.0, 200.0),
    "panda_joint2": (1000.0, 200.0),
    "panda_joint3": (1000.0, 200.0),
    "panda_joint4": (1000.0, 200.0),
    "panda_joint5": (400.0, 80.0),
    "panda_joint6": (400.0, 80.0),
    "panda_joint7": (400.0, 80.0),
}
_GRIPPER_JOINTS = ("finger_joint", "right_outer_knuckle_joint")
_GRIPPER_GAIN = (2000.0, 100.0)

#: Movable-joint order of the frozen 13-dim state (template tree order:
#: 7 arm, then the Robotiq linkage depth-first).
_ROBOT_JOINT_ORDER = [
    "panda_joint1",
    "panda_joint2",
    "panda_joint3",
    "panda_joint4",
    "panda_joint5",
    "panda_joint6",
    "panda_joint7",
    "finger_joint",
    "right_outer_knuckle_joint",
    "right_inner_finger_joint",
    "right_inner_finger_knuckle_joint",
    "left_inner_finger_joint",
    "left_inner_finger_knuckle_joint",
]


class RobolabWorldError(RuntimeError):
    """A task world cannot be composed yet."""


def _sub(parent, tag, **attrs):
    el = ET.SubElement(parent, tag)
    for key, value in attrs.items():
        if isinstance(value, (list, tuple)):
            el.set(key, " ".join(f"{v:.8g}" if isinstance(v, float) else str(v) for v in value))
        else:
            el.set(key, str(value))
    return el


def _write_stl(name: str, vertices, triangles) -> str:
    """Write one binary STL under MESHDIR; return the MJCF-relative path."""
    import numpy as np
    import trimesh

    MESHDIR.mkdir(parents=True, exist_ok=True)
    path = MESHDIR / f"{name}.stl"
    if not path.is_file():
        mesh = trimesh.Trimesh(
            vertices=np.asarray(vertices, dtype=np.float64),
            faces=np.asarray(triangles, dtype=np.int64),
            process=False,
        )
        mesh.export(path)
    return f"../assets_gen/{name}.stl"


def _convex_stl(name: str, vertices, triangles, max_tris: int = 20000) -> str:
    """Collision mesh: convex-hull the part when it is large (like robodojo)."""
    import numpy as np
    import trimesh

    vertices = np.asarray(vertices, dtype=np.float64)
    triangles = np.asarray(triangles, dtype=np.int64)
    if len(triangles) > max_tris:
        mesh = trimesh.Trimesh(vertices=vertices, faces=triangles, process=False)
        hull = mesh.convex_hull
        vertices, triangles = hull.vertices, hull.faces
    return _write_stl(name, vertices, triangles)


def _box_inertia(mass: float, extents) -> list[float]:
    ex, ey, ez = (float(v) for v in extents)
    return [
        mass * (ey * ey + ez * ez) / 12.0,
        mass * (ex * ex + ez * ez) / 12.0,
        mass * (ex * ex + ey * ey) / 12.0,
    ]


def _load_instance(task_name: str) -> dict:
    path = UPSTREAM / f"{task_name}-standard/environment/sim/instance.json"
    if not path.is_file():
        raise RobolabWorldError(f"instance.json 缺失：{path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _emit_robot(worldbody, asset, actuator, template, root_pose, joint_pos, meta):
    """Bake the Franka+Robotiq at its frozen root pose + 13-joint state."""
    pos = root_pose[:3]
    quat = root_pose[3:]
    base = _sub(worldbody, "body", name="robot", pos=pos, quat=quat)
    links = template["links"]
    joint_meta: dict[str, dict] = {}
    state_idx = {name: i for i, name in enumerate(_ROBOT_JOINT_ORDER)}

    def emit_node(node, parent_el):
        info = links.get(node["child"], {})
        body = _sub(
            parent_el,
            "body",
            name=node["child"],
            pos=node["pos"],
            quat=node["quat_wxyz"],
            gravcomp="1",
        )
        if node["type"] != "fixed":
            jtype = "hinge" if node["type"] == "revolute" else "slide"
            mj = _sub(
                body,
                "joint",
                name=node["name"],
                type=jtype,
                axis=node["axis"],
                armature="0.01",
            )
            if node.get("limits") and node["limits"][0] < node["limits"][1]:
                mj.set("range", f"{node['limits'][0]:.8g} {node['limits'][1]:.8g}")
            if node["name"] in _ARM_GAINS:
                kp, kv = _ARM_GAINS[node["name"]]
            else:
                kp, kv = _GRIPPER_GAIN
            _sub(actuator, "position", joint=node["name"], kp=f"{kp:.8g}", kv=f"{kv:.8g}")
            idx = state_idx[node["name"]]
            joint_meta[node["name"]] = {"qpos_index": None, "state_index": idx}
        iner = info.get("inertial") or {}
        if iner.get("mass", 0.0) > 1e-6:
            inertial = _sub(body, "inertial", mass=f"{iner['mass']:.8g}", pos=iner["com"])
            if any(v > 1e-12 for v in iner.get("diag_inertia", [])):
                inertial.set(
                    "diaginertia",
                    " ".join(f"{v:.8g}" for v in iner["diag_inertia"]),
                )
        for i, mesh in enumerate(info.get("meshes", [])):
            mesh_name = f"robot_{node['child']}_{i}"
            rel = _convex_stl(mesh_name, mesh["vertices"], mesh["triangles"])
            _sub(asset, "mesh", name=mesh_name, file=rel)
            _sub(body, "geom", type="mesh", mesh=mesh_name, rgba=[0.75, 0.75, 0.8, 1])
        for child in node["children"]:
            emit_node(child, body)

    for node in template["tree"]:
        emit_node(node, base)
    meta["robot_joints"] = joint_meta


def _bake_hull(geom, label: str) -> dict:
    """Convex hull of an object's meshes in its local frame (for the judge).

    Mirrors ``hull_check.build_local_hull``: vertices + centroid + full /
    open-top plane sets, serialized so the runtime judge does point-in-hull
    with live poses and never needs the mesh. Falls back to the bbox corners
    when the mesh is degenerate (coplanar / <4 points).
    """
    import numpy as np
    from scipy.spatial import ConvexHull

    all_v = [m.vertices for p in geom.parts for m in p.meshes]
    if not all_v:
        return {}
    pts = np.concatenate(all_v).astype(np.float64)
    try:
        hull = ConvexHull(pts)
        verts = pts[hull.vertices]
        planes = hull.equations  # (F, 4) outward (nx,ny,nz,d)
    except Exception:  # noqa: BLE001 -- degenerate mesh: bbox corner hull
        mins, maxs = pts.min(axis=0), pts.max(axis=0)
        verts = np.array(
            [[x, y, z] for x in (mins[0], maxs[0]) for y in (mins[1], maxs[1]) for z in (mins[2], maxs[2])]
        )
        hull = ConvexHull(verts)
        verts = verts[hull.vertices]
        planes = hull.equations
    centroid = verts.mean(axis=0)
    # open-top: drop faces whose outward normal projects >= 0.7 onto local +z.
    keep = planes[:, 2] < 0.7
    return {
        "vertices": [[float(v) for v in row] for row in verts],
        "centroid": [float(v) for v in centroid],
        "planes_full": [[float(v) for v in row] for row in planes],
        "planes_open_top": [[float(v) for v in row] for row in planes[keep]],
    }


def _emit_object(worldbody, asset, task_name, label, obj_cfg, root_pose, catalog_entry, meta):
    """One task object as a free body at its frozen root pose."""
    import numpy as np

    usd_rel = obj_cfg["usd"]
    if usd_rel is None:
        # bbox fallback (3 unmatched variants): a box from the instance bounds.
        size = obj_cfg.get("size") or [0.05, 0.05, 0.05]
        body = _sub(
            worldbody,
            "body",
            name=f"obj_{label}",
            pos=root_pose[:3],
            quat=root_pose[3:],
        )
        _sub(body, "freejoint", name=f"obj_{label}_freej")
        mass = 0.1
        _sub(body, "inertial", mass=mass, pos=[0, 0, 0])
        body.find("inertial").set(
            "diaginertia", " ".join(f"{v:.8g}" for v in _box_inertia(mass, size))
        )
        _sub(
            body,
            "geom",
            type="box",
            size=[size[0] / 2, size[1] / 2, size[2] / 2],
            rgba=[0.7, 0.7, 0.75, 1],
        )
        import numpy as np
        from scipy.spatial import ConvexHull

        half = [s / 2 for s in size]
        corners = np.array(
            [[x, y, z] for x in (-half[0], half[0]) for y in (-half[1], half[1]) for z in (-half[2], half[2])]
        )
        hull = ConvexHull(corners)
        planes = hull.equations
        keep = planes[:, 2] < 0.7
        meta["objects"][label] = {
            "body": f"obj_{label}",
            "free": True,
            "usd": None,
            "hull": {
                "vertices": [[float(v) for v in row] for row in corners],
                "centroid": [0.0, 0.0, 0.0],
                "planes_full": [[float(v) for v in row] for row in planes],
                "planes_open_top": [[float(v) for v in row] for row in planes[keep]],
            },
        }
        return

    usd_path = ASSETS / usd_rel
    if not usd_path.is_file():
        raise RobolabWorldError(f"物体资产缺失：{usd_rel}（先跑资产镜像）")
    geom = load_object_geometry(usd_path)
    mass = float((catalog_entry or {}).get("mass") or 0.2)
    friction = float((catalog_entry or {}).get("friction") or 0.6)
    body = _sub(worldbody, "body", name=f"obj_{label}", pos=root_pose[:3], quat=root_pose[3:])
    _sub(body, "freejoint", name=f"obj_{label}_freej")
    all_v = [m.vertices for p in geom.parts for m in p.meshes]
    if all_v:
        v = np.concatenate(all_v)
        extents = np.maximum(v.max(axis=0) - v.min(axis=0), 1e-4)
        centre = (v.max(axis=0) + v.min(axis=0)) / 2.0
    else:
        extents, centre = np.full(3, 0.02), np.zeros(3)
    inertial = _sub(body, "inertial", mass=f"{mass:.8g}", pos=centre.tolist())
    inertial.set("diaginertia", " ".join(f"{x:.8g}" for x in _box_inertia(mass, extents)))
    for part in geom.parts:
        for i, m in enumerate(part.meshes):
            mesh_name = f"{task_name}_{label}_{part.name}_{i}"
            rel = _convex_stl(mesh_name, m.vertices, m.triangles)
            _sub(asset, "mesh", name=mesh_name, file=rel)
            _sub(
                body,
                "geom",
                type="mesh",
                mesh=mesh_name,
                friction=f"{friction:.6g} 0.005 0.0001",
                rgba=[0.7, 0.7, 0.75, 1],
            )
    meta["objects"][label] = {
        "body": f"obj_{label}",
        "free": True,
        "usd": usd_rel,
        "hull": _bake_hull(geom, label),
    }


def export_one(task_name: str) -> str:
    """Compose one task's whole-world pack (xml + qpos/qvel + meta)."""
    instance = _load_instance(task_name)
    state = instance["initial_state"]
    objects_cfg = instance.get("objects") or {}
    asset_map = json.loads(ASSET_MAP.read_text(encoding="utf-8"))
    catalog = {}
    if OBJECTS_CATALOG.is_file():
        catalog = {
            e["name"]: e
            for e in json.loads(OBJECTS_CATALOG.read_text(encoding="utf-8"))
        }
    template = load_robot_template()

    mujoco = ET.Element("mujoco", model=task_name)
    _sub(mujoco, "compiler", angle="radian", balanceinertia="true")
    ET.SubElement(mujoco, "option").set("timestep", "0.008333333333333333")  # sim_dt
    asset = ET.SubElement(mujoco, "asset")
    worldbody = ET.SubElement(mujoco, "worldbody")
    actuator = ET.SubElement(mujoco, "actuator")

    meta: dict[str, Any] = {
        "benchmark": "robolab",
        "task": instance.get("task"),
        "robolab_task": instance.get("robolab_task"),
        "step_lim": instance.get("step_lim"),
        "control_hz": instance.get("control_hz"),
        "action_dim": instance.get("action_dim"),
        "state_sha": instance.get("state_sha"),
        "objects": {},
    }

    # Table: static body from the instance bounds (the DROID workspace table).
    # A named body (not a worldbody geom) so contact link filtering can
    # resolve "table" by link name.
    table_cfg = objects_cfg.get("table")
    if table_cfg:
        bmin, bmax = table_cfg["bounds"]
        centre = [(a + b) / 2 for a, b in zip(bmin, bmax)]
        half = [max((b - a) / 2, 1e-3) for a, b in zip(bmin, bmax)]
        table_body = _sub(worldbody, "body", name="table", pos=centre)
        _sub(
            table_body,
            "geom",
            name="table",
            type="box",
            size=half,
            friction="0.8 0.005 0.0001",
            rgba=[0.55, 0.45, 0.35, 1],
        )
        meta["objects"]["table"] = {
            "body": "table",
            "free": False,
            "usd": None,
            "bbox": {"min": list(bmin), "max": list(bmax)},
        }

    robot_state = state["articulation"]["robot"]
    _emit_robot(
        worldbody,
        asset,
        actuator,
        template,
        robot_state["root_pose"],
        robot_state["joint_position"],
        meta,
    )

    qpos_parts: list[float] = list(robot_state["joint_position"])
    qpos_names: list[str] = list(_ROBOT_JOINT_ORDER)
    for label, obj_state in (state.get("rigid_object") or {}).items():
        if label == "table":
            continue  # the table is a static box, not a free body
        obj_cfg = {
            "usd": asset_map.get(label),
            "size": (objects_cfg.get(label) or {}).get("size"),
        }
        _emit_object(
            worldbody,
            asset,
            task_name,
            label,
            obj_cfg,
            obj_state["root_pose"],
            catalog.get(label) or catalog.get(label.rstrip("_0123456789")),
            meta,
        )
        pose = obj_state["root_pose"]
        qpos_parts.extend([*pose[:3], *pose[3:]])
        qpos_names.extend(
            [f"{label}.pos.{a}" for a in "xyz"] + [f"{label}.quat.{a}" for a in "wxyz"]
        )

    # Robot joint qpos indices (first 13 entries).
    for name, entry in meta["robot_joints"].items():
        entry["qpos_index"] = qpos_names.index(name)

    OUT.mkdir(parents=True, exist_ok=True)
    header = (
        f"<!-- RoboLab {task_name}: composed from the frozen instance state by "
        f"tools/robolab_worlds.py (Franka+Robotiq + table + task objects; "
        f"success = robolab_verdict conditionals transcription). -->\n"
    )
    (OUT / f"{task_name}.xml").write_text(
        header + ET.tostring(mujoco, encoding="unicode"), encoding="utf-8"
    )
    import numpy as np

    world_qpos = np.asarray(qpos_parts, dtype=np.float64)
    np.save(OUT / f"{task_name}.qpos.npy", world_qpos)
    np.save(OUT / f"{task_name}.qvel.npy", np.zeros(len(world_qpos)))
    meta["qpos_names"] = qpos_names
    meta["nq_world"] = int(len(world_qpos))
    (OUT / f"{task_name}.meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return f"{task_name}: nq={len(world_qpos)} geoms_ok"


def _inventory() -> list[str]:
    return sorted(
        p.name.removesuffix("-standard")
        for p in UPSTREAM.glob("*-standard")
        if (p / "environment/sim/instance.json").is_file()
    )


def main() -> int:
    """Export world packs for --all/--task."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--task")
    args = ap.parse_args()
    tasks = _inventory() if args.all else [args.task]
    failures = 0
    for name in tasks:
        try:
            print(f"[export] {export_one(name)}", flush=True)
        except Exception as exc:  # noqa: BLE001 -- per-task summary
            failures += 1
            print(f"[FAIL] {name}: {type(exc).__name__}: {exc}", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
