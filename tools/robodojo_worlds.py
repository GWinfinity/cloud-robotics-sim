#!/usr/bin/env python3
"""Export the RoboDojo EFE suite to whole-world packs.

Worlds are composed from the mirrored assets (no simulator image needed):

* dual ARX X5 arms   — ``tools/robodojo_arm.py`` template from the in-library
  X5A URDF (byte-equivalent to RoboDojo's ``Assets/Robots/x5/X5A.urdf``),
  bases per RoboDojo ``env_cfg/robot/dual_x5.yml`` (+-0.3, -0.45, 0.765),
  yaw +90 deg, facing +y
* table / ground     — static boxes per the frozen layout (table slab
  ``scale`` at ``default_pos``, top z=0.765; ground top z=0)
* scene geometry     — camera_stand & friends from
  ``assets/robodojo/objects/Geometry/...`` (static bodies)
* rigid objects      — free bodies from ``object.usdz`` parts, mass/friction
  from the layout ``physics`` block (RoboDojo caps mass at 0.5 kg and floors
  mass<=0 to 0.05 kg, ``env/scene_manager/objects/rigid.py``), inertia as the
  collider bbox at that mass (noted in meta fidelity)
* clutter distractors — ``type: cluttered`` entries resolve to
  ``objects/Clutter/...`` (upstream layout_manager.py) and are split into a
  separate ``<task>-clutter.xml`` entity so the runtime can collide them via
  xuvdb-baked SDF grids instead of CoACD; their oversized collision meshes
  are voxel-remeshed + decimated to <=20k tris at export (the USD
  ``physics:approximation`` is honored: convexHull parts are hulled)
* placement          — the EFE instance.json ``default_pos``/``default_ori``
  (wxyz) — the frozen instance is geometry, not simulation output

Phase 1 covers Rigid + Geometry; Articulation / Garment / Fluid / Dynamic
tasks raise :class:`RobodojoWorldError` and stay pending in the resolver.
Success is ``robodojo_verdict`` (RoboDojo's reward-manager check list;
Phase 2a bridges it at runtime — see ``tools/robodojo_checks.py`` and
``runtime/robodojo_judge/``).

Run inside ``.usdvenv`` (usd-core + numpy + scipy + trimesh +
fast_simplification + scikit-image; no project deps).

Usage::

    .usdvenv/Scripts/python.exe tools/robodojo_worlds.py --all
    .usdvenv/Scripts/python.exe tools/robodojo_worlds.py --task robodojo-align-blocks-i00
    .usdvenv/Scripts/python.exe tools/robodojo_worlds.py --check-assets
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from robodojo_arm import load_arm_template  # noqa: E402
from robodojo_usd import load_object_geometry  # noqa: E402

UPSTREAM = ROOT / "data/efe/upstream/tasks/robodojo"
OBJECTS = ROOT / "assets/robodojo/objects"
OUT = ROOT / "assets/robodojo/worlds"
MESHDIR = ROOT / "assets/robodojo/assets"

#: Robot bases per env_cfg/robot/dual_x5.yml (wxyz root rot: yaw +90 deg).
ARM_BASES = (
    ("left", [-0.3, -0.45, 0.765], [0.707, 0.0, 0.0, 0.707]),
    ("right", [0.3, -0.45, 0.765], [0.707, 0.0, 0.0, 0.707]),
)

#: Layout physics defaults (env/scene_manager/objects/rigid.py).
MASS_CAP = 0.5
DEFAULT_FRICTION = 0.6

#: Layout sections Phase 1 cannot bake yet.
_PENDING_KINDS = ("Articulation", "Garment", "Fluid", "Dynamic")


class RobodojoWorldError(Exception):
    """A task world cannot be composed yet (unsupported layout content)."""


def _sub(parent, tag, **attrs):
    el = ET.SubElement(parent, tag)
    for key, value in attrs.items():
        if value is None:
            continue
        if isinstance(value, float):
            value = f"{value:.8g}"
        elif isinstance(value, (list, tuple)):
            value = " ".join(
                f"{v:.8g}" if isinstance(v, float) else str(v) for v in value
            )
        el.set(key, str(value))
    return el


def _write_stl(name: str, vertices, triangles) -> str:
    """Write one mesh piece as binary STL under MESHDIR; return the relpath."""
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


#: Collision meshes above this triangle count are simplified. The upstream USD
#: already designates per-mesh ``physics:approximation``: ``convexHull`` parts
#: are collided as hulls by Isaac anyway, while ``convexDecomposition`` clutter
#: (piano, game_machine, ...) runs to millions of triangles — hours in Genesis
#: CoACD for zero nop-gate value. Oversized decomposition parts are decimated
#: (quadric, shape-preserving) so the runtime xuvdb SDF bake stays cheap; the
#: hull is the fallback when decimation is unavailable or fails.
COLLISION_TRI_BUDGET = 20_000

#: Parts hulled / decimated during the current export_one() call (fidelity).
_hulled_parts: list[str] = []
_decimated_parts: list[str] = []


def _box_mesh(pts, min_thickness: float = 0.001):
    """Axis-aligned box mesh over the point cloud, flat axes clamped.

    Used for degenerate (coplanar/point) collision parts — MuJoCo/Genesis
    cannot hull a zero-thickness mesh, and a zero-size box is not a valid
    contact geom, so the flat axis is clamped to ``min_thickness``.
    """
    import numpy as np

    lo, hi = pts.min(axis=0), pts.max(axis=0)
    centre = (hi + lo) / 2.0
    half = np.maximum((hi - lo) / 2.0, min_thickness / 2.0)
    lo, hi = centre - half, centre + half
    box = np.array(
        [
            [x, y, z]
            for x in (lo[0], hi[0])
            for y in (lo[1], hi[1])
            for z in (lo[2], hi[2])
        ]
    )
    box_tris = np.array(
        [
            [0, 1, 3],
            [0, 3, 2],
            [4, 6, 7],
            [4, 7, 5],
            [0, 4, 5],
            [0, 5, 1],
            [2, 3, 7],
            [2, 7, 6],
            [0, 2, 6],
            [0, 6, 4],
            [1, 5, 7],
            [1, 7, 3],
        ]
    )
    return box, box_tris


def _hull_mesh(pts):
    """Convex hull of a point cloud; clamped bbox box when Qhull degenerates."""
    import numpy as np

    try:
        from scipy.spatial import ConvexHull

        hull = ConvexHull(pts)
        keep = np.unique(hull.simplices)
        remap = np.full(len(pts), -1, dtype=np.int64)
        remap[keep] = np.arange(len(keep))
        return pts[keep], remap[hull.simplices]
    except Exception:  # noqa: BLE001 - degenerate (coplanar/point) meshes
        return _box_mesh(pts)


def _voxel_remesh(pts, tris):
    """Clean manifold remesh of a pathological triangle soup.

    Voxelize at an extent-adaptive pitch, fill, extract the marching-cubes
    surface (watertight by construction), transform back to the part frame,
    then quadric-decimate to the budget. Unlike raw quadric decimation this
    reaches the target on CAD-export soups (millions of sliver triangles),
    and the watertight result is exactly what the runtime xuvdb SDF bake
    wants.
    """
    import fast_simplification
    import numpy as np
    import trimesh

    tm = trimesh.Trimesh(vertices=pts, faces=tris, process=False)
    extent = float((tm.bounds[1] - tm.bounds[0]).max())
    pitch = min(max(extent / 150.0, 0.001), 0.01)
    grid = tm.voxelized(pitch).fill()
    mc = grid.marching_cubes
    mc.apply_transform(grid.transform)
    return fast_simplification.simplify(
        np.asarray(mc.vertices, dtype=np.float64),
        np.asarray(mc.faces, dtype=np.int64),
        target_count=COLLISION_TRI_BUDGET,
        agg=7,
    )


def _collision_mesh(mesh) -> tuple:
    """Collision (vertices, triangles) honoring the USD approximation.

    ``convexHull`` parts become their convex hull (upstream collides them as
    hulls); ``convexDecomposition`` parts above ``COLLISION_TRI_BUDGET`` are
    voxel-remeshed + decimated to the budget (hull fallback); small parts
    pass through unchanged.
    """
    import numpy as np

    tris = np.asarray(mesh.triangles).reshape(-1, 3)
    pts = np.asarray(mesh.vertices, dtype=np.float64)
    extents = pts.max(axis=0) - pts.min(axis=0)
    if extents.min() < 1e-6:
        # Coplanar/point part (flat socket plates, decals): no hull exists,
        # so collide a clamped thin box (Genesis raises on coplanar hulls).
        _hulled_parts.append(f"{mesh.name}({len(tris)}tris,flat)")
        return _box_mesh(pts)
    if mesh.approximation == "convexHull":
        _hulled_parts.append(f"{mesh.name}({len(tris)}tris)")
        return _hull_mesh(pts)
    if len(tris) <= COLLISION_TRI_BUDGET:
        return mesh.vertices, mesh.triangles
    try:
        out_pts, out_tris = _voxel_remesh(pts, tris)
        _decimated_parts.append(f"{mesh.name}({len(tris)}->{len(out_tris)}tris)")
        return out_pts, out_tris
    except Exception:  # noqa: BLE001 - remesh unavailable/failed
        _hulled_parts.append(f"{mesh.name}({len(tris)}tris)")
        return _hull_mesh(pts)


def _box_inertia(mass: float, extents) -> list[float]:
    """Diagonal box inertia about the centre for the given full extents."""
    ex = [max(float(v), 1e-6) for v in extents]
    return [
        mass * (ex[1] ** 2 + ex[2] ** 2) / 12.0,
        mass * (ex[0] ** 2 + ex[2] ** 2) / 12.0,
        mass * (ex[0] ** 2 + ex[1] ** 2) / 12.0,
    ]


def _emit_arm(
    worldbody, asset, template, prefix, base_pos, base_quat_wxyz, qpos_parts, qpos_names
):
    """Instantiate one X5 arm: base body at the dual_x5 root pose + joint tree."""
    base = _sub(
        worldbody, "body", name=f"{prefix}_arm", pos=base_pos, quat=base_quat_wxyz
    )
    links = template["links"]

    def emit_node(node, parent_el):
        info = links.get(node["child"], {})
        # visual-only mount links (camera_base/camera) contribute neither mass
        # nor usable meshes (.glb) — fold them away entirely.
        if info.get("visual_only"):
            return
        body = _sub(
            parent_el,
            "body",
            name=f"{prefix}_{node['child']}",
            pos=node["pos"],
            quat=node["quat_wxyz"],
        )
        jtype = "hinge" if node["type"] == "revolute" else "slide"
        mj = _sub(
            body,
            "joint",
            name=f"{prefix}_{node['name']}",
            type=jtype,
            axis=node["axis"],
        )
        if node.get("limits") and node["limits"][0] < node["limits"][1]:
            mj.set("range", f"{node['limits'][0]:.8g} {node['limits'][1]:.8g}")
        iner = info.get("inertial") or {}
        if iner.get("mass", 0.0) > 1e-6:
            inertial = _sub(body, "inertial", mass=iner["mass"], pos=iner["com"])
            if any(v > 1e-12 for v in iner.get("diag_inertia", [])):
                inertial.set(
                    "diaginertia", " ".join(f"{v:.8g}" for v in iner["diag_inertia"])
                )
        # visual-only mount links (camera_base/camera) carry .glb visuals that
        # MJCF cannot decode and physics does not need — skip their meshes.
        meshes = [] if info.get("visual_only") else info.get("meshes", [])
        for i, mesh in enumerate(meshes):
            name = f"{prefix}_{node['child']}_{i}"
            dst = MESHDIR / f"{name}.stl"
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.is_file():
                shutil.copyfile(mesh["file"], dst)
            _sub(asset, "mesh", name=name, file=f"../assets/{name}.stl")
            _sub(
                body,
                "geom",
                type="mesh",
                mesh=name,
                pos=mesh["pos"],
                quat=mesh["quat_wxyz"],
                rgba=[0.75, 0.75, 0.8, 1],
            )
        if node["type"] in ("revolute", "prismatic"):
            qpos_parts.append(0.0)
            qpos_names.append(f"{prefix}/{node['name']}")
        for child in node["children"]:
            emit_node(child, body)

    for node in template["tree"]:
        emit_node(node, base)


def _object_usd_path(kind: str, cat: str, idx: int) -> Path:
    """Locate an object asset's USD file (``object.usdz`` or ``object.usd``)."""
    base = OBJECTS / kind / cat / f"{idx:05d}"
    for name in ("object.usdz", "object.usd"):
        path = base / name
        if path.is_file():
            return path
    raise RobodojoWorldError(
        f"资产缺失：{kind}/{cat}/{idx:05d}（先跑 tools/fetch_robodojo_assets.py）"
    )


def _emit_static_object(
    worldbody, asset, task_name, label, kind, cat, idx, pos, quat_wxyz
):
    """Static scene geometry (camera_stand, slots, shelves): welded body."""
    geom = load_object_geometry(_object_usd_path(kind, cat, idx))
    body = _sub(worldbody, "body", name=f"static_{label}", pos=pos, quat=quat_wxyz)
    for part in geom.parts:
        for i, m in enumerate(part.meshes):
            name = f"{task_name}_{label}_{part.name}_{i}"
            rel = _write_stl(name, *_collision_mesh(m))
            _sub(asset, "mesh", name=name, file=rel)
            _sub(body, "geom", type="mesh", mesh=name, rgba=[0.6, 0.65, 0.7, 1])


def _emit_rigid_object(
    worldbody,
    asset,
    task_name,
    label,
    cat,
    idx,
    pos,
    quat_wxyz,
    physics,
    qpos_parts,
    qpos_names,
    asset_kind="Rigid",
):
    """One rigid layout object as a free body (mass/friction from the layout).

    ``asset_kind`` is ``Clutter`` for entries the upstream scene manager
    resolves from ``Assets/Object/RoboDojo/Clutter/`` (``type: cluttered``),
    else the layout section name (``Rigid``).
    """
    geom = load_object_geometry(_object_usd_path(asset_kind, cat, idx))
    mass = min(float((physics or {}).get("mass", 0.5)), MASS_CAP)
    if mass <= 0:
        mass = 0.05  # upstream rigid.py: mass<=0 falls back to 0.05 kg
    friction = float((physics or {}).get("friction", DEFAULT_FRICTION))
    lo, hi = geom.bbox
    extents = hi - lo
    centre = (hi + lo) / 2.0
    body = _sub(worldbody, "body", name=f"obj_{label}", pos=pos, quat=quat_wxyz)
    _sub(body, "freejoint", name=f"obj_{label}_freej")
    inertial = _sub(body, "inertial", mass=mass, pos=centre.tolist())
    inertial.set(
        "diaginertia", " ".join(f"{v:.8g}" for v in _box_inertia(mass, extents))
    )
    for part in geom.parts:
        for i, m in enumerate(part.meshes):
            name = f"{task_name}_{label}_{part.name}_{i}"
            rel = _write_stl(name, *_collision_mesh(m))
            _sub(asset, "mesh", name=name, file=rel)
            _sub(
                body,
                "geom",
                type="mesh",
                mesh=name,
                friction=f"{friction:.6g} 0.005 0.0001",
                rgba=[0.7, 0.7, 0.75, 1],
            )
    qpos_parts.extend([*pos, *quat_wxyz])
    qpos_names.extend(
        [f"{label}.pos.{a}" for a in "xyz"] + [f"{label}.quat.{a}" for a in "wxyz"]
    )


def export_one(task_name: str) -> str:
    """Compose one task's whole-world pack (xml + qpos/qvel + meta)."""
    _hulled_parts.clear()
    inst = json.loads(
        (
            UPSTREAM / f"{task_name}-standard" / "environment/sim/instance.json"
        ).read_text(encoding="utf-8")
    )
    layout = inst["layout"]
    for kind in _PENDING_KINDS:
        if layout.get(kind):
            raise RobodojoWorldError(
                f"Phase 1 暂不支持 {kind} 布局（{sorted(layout[kind])}）——待关节/柔体/流体管线"
            )

    template = load_arm_template()
    mujoco = ET.Element("mujoco", model=task_name)
    _sub(mujoco, "compiler", angle="radian", balanceinertia="true")
    ET.SubElement(mujoco, "option").set("timestep", "0.004")  # RoboDojo physics dt
    asset = ET.SubElement(mujoco, "asset")
    worldbody = ET.SubElement(mujoco, "worldbody")

    ground = layout.get("Ground", {})
    thickness = float(ground.get("thickness", 0.1))
    gpos = ground.get("default_pos", [0.0, 0.0, 0.0])
    _sub(
        worldbody,
        "geom",
        name="ground",
        type="box",
        pos=[gpos[0], gpos[1], gpos[2] - thickness / 2],
        size=[5.0, 5.0, thickness / 2],
        friction="1.0 0.005 0.0001",
        rgba=[0.9, 0.9, 0.9, 1],
    )

    table = layout.get("Table")
    if table:
        scale = table["scale"]
        tbl = _sub(
            worldbody,
            "body",
            name="table",
            pos=table["default_pos"],
            quat=table.get("default_ori", [1, 0, 0, 0]),
        )
        _sub(
            tbl,
            "geom",
            name="table_top",
            type="box",
            size=[scale[0] / 2, scale[1] / 2, scale[2] / 2],
            friction="0.8 0.005 0.0001",
            rgba=[0.55, 0.45, 0.35, 1],
        )

    qpos_parts: list[float] = []
    qpos_names: list[str] = []
    used_labels: set[str] = set()

    for label, objs in (layout.get("Geometry") or {}).items():
        for obj in objs:
            obj_label = obj.get("label", label)
            while obj_label in used_labels:
                obj_label = f"{obj_label}_x"
            used_labels.add(obj_label)
            _emit_static_object(
                worldbody,
                asset,
                task_name,
                obj_label,
                "Geometry",
                obj["category"],
                int(obj.get("category_idx", 0)),
                obj["default_pos"],
                obj["default_ori"],
            )

    for side, base_pos, base_quat in ARM_BASES:
        _emit_arm(
            worldbody,
            asset,
            template,
            side,
            base_pos,
            base_quat,
            qpos_parts,
            qpos_names,
        )

    # Task-irrelevant clutter distractors go to a separate MJCF entity so the
    # runtime can load it with the xuvdb SDF collision path (no CoACD) while
    # task-relevant objects keep the default convexify pipeline.
    clutter_mujoco = None
    clutter_asset = None
    clutter_worldbody = None
    clutter_qpos_parts: list[float] = []
    clutter_qpos_names: list[str] = []

    for cat, objs in (layout.get("Rigid") or {}).items():
        for i, obj in enumerate(objs):
            # Clutter entries carry no ``label``; synthesize a unique one.
            label = obj.get("label") or f"{cat}_{int(obj.get('category_idx', 0))}_{i}"
            while label in used_labels:
                label = f"{label}_x"
            used_labels.add(label)
            if obj.get("type") == "cluttered":
                if clutter_mujoco is None:
                    clutter_mujoco = ET.Element("mujoco", model=f"{task_name}-clutter")
                    _sub(
                        clutter_mujoco,
                        "compiler",
                        angle="radian",
                        balanceinertia="true",
                    )
                    ET.SubElement(clutter_mujoco, "option").set("timestep", "0.004")
                    clutter_asset = ET.SubElement(clutter_mujoco, "asset")
                    clutter_worldbody = ET.SubElement(clutter_mujoco, "worldbody")
                _emit_rigid_object(
                    clutter_worldbody,
                    clutter_asset,
                    task_name,
                    label,
                    obj.get("category", cat),
                    int(obj.get("category_idx", 0)),
                    obj["default_pos"],
                    obj["default_ori"],
                    obj.get("physics"),
                    clutter_qpos_parts,
                    clutter_qpos_names,
                    asset_kind="Clutter",
                )
            else:
                _emit_rigid_object(
                    worldbody,
                    asset,
                    task_name,
                    label,
                    obj.get("category", cat),
                    int(obj.get("category_idx", 0)),
                    obj["default_pos"],
                    obj["default_ori"],
                    obj.get("physics"),
                    qpos_parts,
                    qpos_names,
                    asset_kind="Rigid",
                )

    OUT.mkdir(parents=True, exist_ok=True)
    header = (
        f"<!-- RoboDojo {task_name}: composed from mirrored assets by "
        f"tools/robodojo_worlds.py (dual X5 arms + table + frozen layout; "
        f"success = robodojo_verdict reward-manager transcription). -->\n"
    )
    (OUT / f"{task_name}.xml").write_text(
        header + ET.tostring(mujoco, encoding="unicode"), encoding="utf-8"
    )
    import numpy as np

    world_qpos = np.asarray(qpos_parts, dtype=np.float64)
    np.save(OUT / f"{task_name}.qpos.npy", world_qpos)
    np.save(OUT / f"{task_name}.qvel.npy", np.zeros(len(world_qpos)))
    clutter_meta = None
    if clutter_mujoco is not None:
        (OUT / f"{task_name}-clutter.xml").write_text(
            header + ET.tostring(clutter_mujoco, encoding="unicode"),
            encoding="utf-8",
        )
        clutter_qpos = np.asarray(clutter_qpos_parts, dtype=np.float64)
        np.save(OUT / f"{task_name}-clutter.qpos.npy", clutter_qpos)
        np.save(OUT / f"{task_name}-clutter.qvel.npy", np.zeros(len(clutter_qpos)))
        clutter_meta = {
            "mjcf": f"{task_name}-clutter.xml",
            "qpos": f"{task_name}-clutter.qpos.npy",
            "qvel": f"{task_name}-clutter.qvel.npy",
            "nq": int(len(clutter_qpos)),
            "qpos_names": clutter_qpos_names,
        }
    meta = {
        "benchmark": "robodojo",
        "task": inst.get("task"),
        "labels": inst.get("labels"),
        "step_lim": inst.get("step_lim"),
        "control_hz": inst.get("control_hz"),
        "action_dim": inst.get("action_dim"),
        "start_action": inst.get("start_action"),
        "layout_sha256": inst.get("layout_sha256"),
        "expected_state_sha": inst.get("state_sha"),
        "qpos_names": qpos_names,
        "nq_world": int(len(world_qpos)),
        "clutter": clutter_meta,
        "fidelity": (
            "structural: world composed from mirrored assets (X5A URDF "
            "byte-equivalent to RoboDojo's; object mass/friction from the "
            "frozen layout, mass capped at 0.5 kg per RoboDojo rigid.py with "
            "mass<=0 floored to 0.05 kg; inertia = collider-bbox box at that "
            "mass); placement = the EFE frozen instance geometry (wxyz); arm "
            "PD drives not ported; Room/Background visuals skipped; collision "
            "meshes per the USD physics:approximation (convexHull parts "
            "hulled"
            + (f": {len(_hulled_parts)}" if _hulled_parts else "")
            + "; convexDecomposition parts >20k tris decimated"
            + (f": {len(_decimated_parts)}" if _decimated_parts else "")
            + "); task-irrelevant clutter split into a separate MJCF entity "
            "for the runtime xuvdb SDF collision path"
            + (f" ({clutter_meta['nq']} dof)" if clutter_meta else "")
        ),
    }
    (OUT / f"{task_name}.meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return f"{task_name}: nq={len(world_qpos)} geoms_ok"


def _inventory() -> list[str]:
    return sorted(p.name.removesuffix("-standard") for p in UPSTREAM.glob("*-standard"))


def check_assets() -> int:
    """Verify every inventory task has a complete, shape-consistent pack."""
    import numpy as np

    problems = []
    for name in _inventory():
        meta_path = OUT / f"{name}.meta.json"
        if not meta_path.is_file():
            continue  # pending tasks have no pack yet
        for suffix in (".xml", ".qpos.npy", ".qvel.npy"):
            if not (OUT / f"{name}{suffix}").is_file():
                problems.append(f"missing: {name}{suffix}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        clutter = meta.get("clutter")
        if clutter:
            for key in ("mjcf", "qpos", "qvel"):
                if not (OUT / clutter[key]).is_file():
                    problems.append(f"missing: {clutter[key]}")
        q = OUT / f"{name}.qpos.npy"
        if q.is_file():
            n = int(np.load(q).shape[0])
            if meta["nq_world"] != n or len(meta["qpos_names"]) != n:
                problems.append(f"shape mismatch: {name}")
            if clutter:
                cq = OUT / clutter["qpos"]
                if cq.is_file():
                    cn = int(np.load(cq).shape[0])
                    if clutter["nq"] != cn or len(clutter["qpos_names"]) != cn:
                        problems.append(f"clutter shape mismatch: {name}")
    for p in problems:
        print("ERROR", p)
    if not problems:
        print("OK robodojo world packs consistent")
    return 1 if problems else 0


def main() -> int:
    """Export world packs for --all/--task, or verify them with --check-assets."""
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
        except RobodojoWorldError as error:
            print(f"[export] {name}: PENDING {error}")
        except Exception as error:  # noqa: BLE001
            print(f"[export] {name}: FATAL {type(error).__name__}: {error}")
            failures += 1
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
