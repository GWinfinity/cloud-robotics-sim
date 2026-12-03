#!/usr/bin/env python3
"""Export the YAMLab EFE suite (10 tasks) to whole-world packs.

Worlds are COMPOSED from public assets (no simulator image needed):
* YAM dual-arm template  — tools/yamlab_arm.py from yamlab/robot/yam/arm/yam.usd
  (MIT, ARISE-Initiative/yamlab @ ec0455d; exact PhysX masses/inertias)
* workstation table      — yamlab/robot/yam/workstation/workstation.usd (+ Props/
  instanceable_meshes.usd + gate bars), static geoms
* task objects           — HF yamlab/yamlab_datasets (MIT), convex collider
  pieces × Isaac default density 1000 kg/m3 for mass (validated: mug 0.143 kg)
* placement              — the EFE instance.json initial_state (root poses +
  joint positions; the frozen instance is geometry, not simulation output)

Both arms and both objects are one world entity (pandadyn architecture); the
frozen qpos vector carries 2×8 arm joints + 2×7 free-body poses, with names
in the meta.  Success is ``yamlab_verdict`` (nop-safe; the staged pick/
handover/hang (resp. pick/place) predicates with the instance's own
success_params are bridged in Phase 2 — see rcb_yamlab.py docstring).

Usage::

    .usdvenv/Scripts/python.exe tools/yamlab_worlds.py --all
    .usdvenv/Scripts/python.exe tools/yamlab_worlds.py --check-assets
"""

from __future__ import annotations

from efe_import.paths import discover_repo_root

import argparse
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = discover_repo_root()
sys.path.insert(0, str(ROOT / "tools"))

from yamlab_usd import load_usd_geometry  # noqa: E402

UPSTREAM = ROOT / "data/efe/upstream/tasks/yamlab"
OBJECTS = ROOT / "assets/yamlab/objects"
TEMPLATE = ROOT / "assets/yamlab/arm_template.json"
WORKSTATION = ROOT / ".efe_stage/yamlab_repo/yamlab/robot/yam/workstation/workstation.usd"
YAM_ROBOT_CFG = ROOT / ".efe_stage/yamlab-ec0455d/yamlab/configs/robot/yam.yaml"
OUT = ROOT / "assets/yamlab/worlds"
MESHDIR = ROOT / "assets/yamlab/assets"
TASK_TYPE = {"hang_mug_on_tree": "HangMugOnTree", "put_pot_on_cooktop": "PutPotOnCooktop"}


def _table_spec() -> dict:
    """The YAM workstation table block (top-surface pose + corner extents).

    The workstation USD carries only the gantry/walls — the tabletop the task
    objects rest on is spawned by the Isaac env from ``configs/robot/yam.yaml``
    (``table:`` block), so the exporter re-emits it here as a static box.
    Parsed with a line scanner (the export venv has no pyyaml).
    """
    import re

    table: dict[str, list[float]] = {}
    in_table = False
    for line in YAM_ROBOT_CFG.read_text(encoding="utf-8").splitlines():
        if re.match(r"^table:\s*$", line):
            in_table = True
            continue
        if in_table:
            m = re.match(r"^\s+(position|bottom_left|top_right):\s*\[([^\]]+)\]", line)
            if m:
                table[m.group(1)] = [float(v) for v in m.group(2).split(",")]
            elif line and not line.startswith((" ", "#")):
                break
    if not all(k in table for k in ("position", "bottom_left", "top_right")):
        raise ValueError(f"{YAM_ROBOT_CFG}: incomplete table block")
    return table


def _sub(parent, tag, **attrs):
    el = ET.SubElement(parent, tag)
    for key, value in attrs.items():
        if value is None:
            continue
        if isinstance(value, float):
            value = f"{value:.8g}"
        elif isinstance(value, (list, tuple)):
            value = " ".join(f"{v:.8g}" if isinstance(v, float) else str(v) for v in value)
        el.set(key, str(value))
    return el


def _write_stl(name, vertices, triangles) -> str:
    import numpy as np

    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
    path = MESHDIR / f"{name}.stl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        handle.write(b"\x00" * 80)
        handle.write(len(tris).to_bytes(4, "little"))
        for tri in tris:
            pts = verts[tri]
            normal = np.cross(pts[1] - pts[0], pts[2] - pts[0])
            norm = np.linalg.norm(normal)
            normal = normal / norm if norm > 1e-12 else np.array([0.0, 0.0, 1.0])
            handle.write(normal.astype("<f4").tobytes())
            for pt in pts:
                handle.write(pt.astype("<f4").tobytes())
            handle.write((0).to_bytes(2, "little"))
    return f"../assets/{name}.stl"


def _quat_wxyz_to_xyzw(q):
    return [q[1], q[2], q[3], q[0]]


def _meshes_to_geom(parent, asset_el, meshes, prefix, rgba):
    for i, m in enumerate(meshes):
        name = f"{prefix}_{i}"
        rel = _write_stl(name, m["vertices"], m["triangles"])
        _sub(asset_el, "mesh", name=name, file=rel)
        _sub(parent, "geom", type="mesh", mesh=name, rgba=rgba)


def _emit_arm(parent, asset_el, template, prefix, root_pose, joint_values, qpos_parts, qpos_names):
    """Instantiate one arm: base body at root_pose, then the joint tree."""
    pos, quat = root_pose[:3], root_pose[3:7]
    base = _sub(parent, "body", name=f"{prefix}_arm", pos=pos, quat=_quat_wxyz_to_xyzw(quat))
    qvals = list(joint_values)

    def emit_node(node, parent_el, parent_prefix):
        body = _sub(
            parent_el,
            "body",
            name=f"{parent_prefix}_{node['name']}",
            pos=node["pos"],
            quat=_quat_wxyz_to_xyzw(node["quat_wxyz"]),
        )
        mj = _sub(body, "joint", name=f"{parent_prefix}_{node['name']}", type=node["joint_type"], axis="1 0 0")
        if node.get("limits") and node["limits"][0] < node["limits"][1]:
            mj.set("range", f"{node['limits'][0]:.8g} {node['limits'][1]:.8g}")
        if node["mass"] > 1e-6:
            inertial = _sub(body, "inertial", mass=node["mass"], pos=node["com"])
            if any(v > 1e-12 for v in node["diag_inertia"]):
                inertial.set("diaginertia", " ".join(f"{v:.8g}" for v in node["diag_inertia"]))
        _meshes_to_geom(
            body, asset_el,
            [m for m in node["meshes"] if m.get("collider")]
            or node["meshes"],
            f"{parent_prefix}_{node['name']}", [0.75, 0.75, 0.8, 1],
        )
        if qvals:
            qpos_parts.append(float(qvals.pop(0)))
            qpos_names.append(f"{parent_prefix}/{node['name']}")
        for child in node["children"]:
            emit_node(child, body, parent_prefix)

    for arm in template["arms"]:
        emit_node(arm, base, prefix)


def export_one(task_name: str) -> str:
    inst = json.loads((UPSTREAM / f"{task_name}-standard" / "environment/sim/instance.json").read_text(encoding="utf-8"))
    template = json.loads(TEMPLATE.read_text(encoding="utf-8"))
    mujoco = ET.Element("mujoco", model=task_name)
    _sub(mujoco, "compiler", angle="radian", balanceinertia="true")
    ET.SubElement(mujoco, "option").set("timestep", "0.0025")
    asset = ET.SubElement(mujoco, "asset")
    worldbody = ET.SubElement(mujoco, "worldbody")
    _sub(worldbody, "geom", name="ground_plane", type="plane", size=[10, 10, 0.1], rgba=[0.9, 0.9, 0.9, 1])

    import numpy as np

    qpos_parts: list[float] = []
    qpos_names: list[str] = []

    # workstation: static geoms at stage world poses — use the collider
    # pieces (proper convex parts); the raw visual meshes contain flat
    # panels Genesis cannot convex-hull.
    ws = load_usd_geometry(str(WORKSTATION))
    static_body = _sub(worldbody, "body", name="workstation", pos=[0, 0, 0])
    for i, m in enumerate(ws.colliders[:400]):
        name = f"{task_name}_ws_{i}"
        rel = _write_stl(name, m.vertices, m.triangles)
        _sub(asset, "mesh", name=name, file=rel)
        _sub(static_body, "geom", type="mesh", mesh=name, rgba=[0.72, 0.72, 0.75, 1])

    # Tabletop: the Isaac env spawns it from the robot config's table block
    # (the workstation USD has no tabletop mesh) — emit it as a static box
    # with its top at the configured surface height.
    table = _table_spec()
    bl, tr = table["bottom_left"], table["top_right"]
    top_z = float(table["position"][2])
    thickness = 0.04
    _sub(
        static_body,
        "geom",
        name="table",
        type="box",
        pos=[(bl[0] + tr[0]) / 2.0, (bl[1] + tr[1]) / 2.0, top_z - thickness / 2.0],
        size=[abs(tr[0] - bl[0]) / 2.0, abs(tr[1] - bl[1]) / 2.0, thickness / 2.0],
        friction="0.8 0.005 0.0001",
        rgba=[0.72, 0.72, 0.75, 1],
    )

    # arms (both in the one world entity)
    art = inst["initial_state"]["articulation"]
    for side in ("left_arm", "right_arm"):
        arm = art[side]
        _emit_arm(
            worldbody, asset, template, side.removesuffix("_arm"),
            arm["root_pose"], arm["joint_position"], qpos_parts, qpos_names,
        )

    # task objects: free bodies
    for obj_name, obj in inst["initial_state"]["rigid_object"].items():
        ref = inst["assets"][obj_name]
        tt = TASK_TYPE[inst["task"]]
        g = load_usd_geometry(str(OBJECTS / tt / ref / "base.usd"))
        body = _sub(
            worldbody, "body", name=obj_name,
            pos=obj["root_pose"][:3], quat=_quat_wxyz_to_xyzw(obj["root_pose"][3:7]),
        )
        _sub(body, "freejoint", name=f"{obj_name}_freej")
        if g.mass > 1e-6:
            inertial = _sub(body, "inertial", mass=g.mass, pos=g.com.tolist())
            if any(v > 1e-12 for v in g.inertia_diag):
                inertial.set("diaginertia", " ".join(f"{v:.8g}" for v in g.inertia_diag))
        for i, m in enumerate(g.colliders):
            name = f"{task_name}_{obj_name}_{i}"
            rel = _write_stl(name, m.vertices, m.triangles)
            _sub(asset, "mesh", name=name, file=rel)
            _sub(body, "geom", type="mesh", mesh=name, rgba=[0.7, 0.7, 0.75, 1])
        qpos_parts.extend([*obj["root_pose"][:3], *_quat_wxyz_to_xyzw(obj["root_pose"][3:7])])
        qpos_names.extend([f"{obj_name}.pos.{a}" for a in "xyz"] + [f"{obj_name}.quat.{a}" for a in "xyzw"])

    OUT.mkdir(parents=True, exist_ok=True)
    header = (
        f"<!-- YAMLab {task_name}: composed from public assets by "
        f"tools/yamlab_worlds.py (YAM arms + workstation + task objects per "
        f"the EFE frozen instance; success = staged yamlab verdict). -->\n"
    )
    (OUT / f"{task_name}.xml").write_text(header + ET.tostring(mujoco, encoding="unicode"), encoding="utf-8")
    world_qpos = np.asarray(qpos_parts, dtype=np.float64)
    np.save(OUT / f"{task_name}.qpos.npy", world_qpos)
    np.save(OUT / f"{task_name}.qvel.npy", np.zeros(len(world_qpos)))
    meta = {
        "benchmark": "yamlab",
        "task": inst.get("task"),
        "yamlab_env": inst.get("yamlab_env"),
        "assets": inst.get("assets"),
        "stages": inst.get("stages"),
        "success_params": inst.get("success_params"),
        "expected_state_sha": inst.get("state_sha"),
        "table_top_z": inst.get("table_top_z"),
        "action_dim": inst.get("action_dim"),
        "control_hz": inst.get("control_hz"),
        "qpos_names": qpos_names,
        "nq_world": int(len(world_qpos)),
        "fidelity": (
            "structural: world composed from public USD assets (exact PhysX "
            "link masses/inertias; object mass from convex pieces at Isaac "
            "default density 1000 kg/m3); placement = the EFE frozen "
            "instance geometry; arm PD drives not ported"
        ),
    }
    (OUT / f"{task_name}.meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return f"{task_name}: nq={len(world_qpos)} geoms_ok"


def _inventory() -> list[str]:
    return sorted(p.name.removesuffix("-standard") for p in UPSTREAM.glob("*-standard"))


def check_assets() -> int:
    import numpy as np

    problems = []
    for name in _inventory():
        for suffix in (".xml", ".qpos.npy", ".qvel.npy", ".meta.json"):
            if not (OUT / f"{name}{suffix}").is_file():
                problems.append(f"missing: {name}{suffix}")
        q = OUT / f"{name}.qpos.npy"
        m = OUT / f"{name}.meta.json"
        if q.is_file() and m.is_file():
            meta = json.loads(m.read_text(encoding="utf-8"))
            n = int(np.load(q).shape[0])
            if meta["nq_world"] != n or len(meta["qpos_names"]) != n:
                problems.append(f"shape mismatch: {name}")
    for p in problems:
        print("ERROR", p)
    if not problems:
        print(f"OK {len(_inventory())} yamlab world packs present")
    return 1 if problems else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--task")
    ap.add_argument("--check-assets", action="store_true")
    args = ap.parse_args()
    if args.check_assets:
        return check_assets()
    names = _inventory() if args.all else [args.task]
    failures = 0
    for name in names:
        try:
            print(f"[export] {export_one(name)}", flush=True)
        except Exception as error:  # noqa: BLE001
            print(f"[export] {name}: FATAL {type(error).__name__}: {error}")
            failures += 1
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
