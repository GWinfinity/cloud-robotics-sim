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

from efe_import.paths import discover_repo_root

import argparse
import json
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = discover_repo_root()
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
_PENDING_KINDS: tuple[str, ...] = ()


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
    worldbody,
    asset,
    actuator,
    template,
    prefix,
    base_pos,
    base_quat_wxyz,
    qpos_parts,
    qpos_names,
    actuator_meta,
    arm_cfg=None,
):
    """Instantiate one arm: base body at the given root pose + joint tree.

    Upstream holds the arm with ImplicitActuator PD (X5: arm kp=4400/kd=40,
    gripper kp=2300/kd=100, armature 0.01; Franka: shoulder kp=1000/kd=200,
    forearm kp=400/kd=80, hand kp=2000/kd=100) and ``disable_gravity=True``
    on the arm links: every link body gets ``gravcomp="1"`` and every joint a
    ``<position>`` actuator whose ctrl the runtime pins to the frozen pose at
    reset (X5 grippers frozen OPEN at 0.044 — the upstream init_state and the
    instance start_action's 1.0). ``arm_cfg`` overrides gripper joint names,
    per-joint frozen qpos and per-joint actuator gains (Franka support arm).
    """
    cfg = arm_cfg or {}
    gripper_names = cfg.get("gripper_names", ("joint7", "joint8"))
    frozen_map = cfg.get("frozen", {})
    gains_map = cfg.get("gains", {})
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
            gravcomp="1",
        )
        jtype = "hinge" if node["type"] == "revolute" else "slide"
        is_fixed = node["type"] == "fixed"
        if not is_fixed:
            mj = _sub(
                body,
                "joint",
                name=f"{prefix}_{node['name']}",
                type=jtype,
                axis=node["axis"],
            )
            if node.get("limits") and node["limits"][0] < node["limits"][1]:
                mj.set("range", f"{node['limits'][0]:.8g} {node['limits'][1]:.8g}")
            is_gripper = node["name"] in gripper_names
            mj.set("armature", "0.01")
            frozen = float(frozen_map.get(node["name"], 0.044 if is_gripper else 0.0))
            kp, kv = gains_map.get(
                node["name"], (2300.0, 100.0) if is_gripper else (4400.0, 40.0)
            )
            _sub(
                actuator,
                "position",
                joint=f"{prefix}_{node['name']}",
                kp=f"{kp:.8g}",
                kv=f"{kv:.8g}",
            )
            actuator_meta.append(
                {"qpos_name": f"{prefix}/{node['name']}", "ctrl": frozen}
            )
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
            qpos_parts.append(frozen)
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


def _export_fluid(task_name: str, label: str, cat: str, idx: int, obj: dict) -> dict:
    """One Fluid layout entry -> volume STL + meta block (PBD particle liquid).

    The liquid is NOT baked into the world MJCF: Genesis PBD entities are
    separate scene entities (the runtime spawns them from the task config's
    deformable asset entry). The exporter freezes the volume mesh (the same
    mesh upstream's FluidObject samples its particle system from) and the
    instance's spawn pose + particle physics parameters.
    """
    geom = load_object_geometry(_object_usd_path("Fluid", cat, idx))
    meshes = [m for part in geom.parts for m in part.meshes]
    if not meshes:
        raise RobodojoWorldError(f"流体资产无网格：Fluid/{cat}/{idx:05d}")
    import numpy as np

    vertices = np.concatenate([np.asarray(m.vertices) for m in meshes])
    tris = []
    offset = 0
    for m in meshes:
        tris.extend((np.asarray(m.triangles) + offset).tolist())
        offset += len(m.vertices)
    stl_rel = _write_stl(f"{task_name}_fluid_{label}", vertices, tris)
    physics = obj.get("physics") or {}
    return {
        "label": label,
        "inst_name": label,
        "category": cat,
        "category_idx": idx,
        # Repo-relative path for the task config's deformable asset entry
        # (the MJCF-relative "../assets/..." form is for XML consumers).
        "stl": f"assets/robodojo/assets/{Path(stl_rel).name}",
        "default_pos": [float(v) for v in obj["default_pos"]],
        "default_ori": [float(v) for v in obj["default_ori"]],
        # The container the liquid spawns in (layout relative_plane) — the
        # runtime pins it kinematically (Genesis legacy PBD<->dynamic-thin-
        # shell coupling is unstable, see the P3 notes in the plan doc).
        "container": obj.get("relative_plane"),
        "particle_system": physics.get("particle_system") or {},
        "particle_material": physics.get("particle_material") or {},
    }


def _export_garment(task_name: str, label: str, cat: str, idx: int, obj: dict) -> dict:
    """One Garment layout entry -> indexed OBJ + meta block (PBD cloth).

    The cloth is a separate Genesis PBD entity (never baked into the MJCF).
    The OBJ preserves the source mesh's vertex ORDER — the judge's garment
    keypoints index into that array, and the runtime maps them onto the live
    particle set by nearest-neighbour at the frozen spawn pose.
    """
    geom = load_object_geometry(_object_usd_path("Garment", cat, idx))
    meshes = [m for part in geom.parts for m in part.meshes]
    if not meshes:
        raise RobodojoWorldError(f"布料资产无网格：Garment/{cat}/{idx:05d}")
    import numpy as np

    vertices = np.concatenate([np.asarray(m.vertices) for m in meshes])
    tris = []
    offset = 0
    for m in meshes:
        tris.extend((np.asarray(m.triangles) + offset).tolist())
        offset += len(m.vertices)
    MESHDIR.mkdir(parents=True, exist_ok=True)
    obj_path = MESHDIR / f"{task_name}_garment_{label}.obj"
    with obj_path.open("w", encoding="utf-8") as fh:
        for p in vertices:
            fh.write(f"v {p[0]:.8f} {p[1]:.8f} {p[2]:.8f}\n")
        for t in tris:
            fh.write(f"f {int(t[0]) + 1} {int(t[1]) + 1} {int(t[2]) + 1}\n")
    physics = obj.get("physics") or {}
    return {
        "label": label,
        "inst_name": label,
        "category": cat,
        "category_idx": idx,
        "obj": f"assets/robodojo/assets/{obj_path.name}",
        "n_vertices": int(len(vertices)),
        "default_pos": [float(v) for v in obj["default_pos"]],
        "default_ori": [float(v) for v in obj["default_ori"]],
        "cloth_physics": physics,
    }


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
    physics = physics or {}
    mass = min(float(physics.get("mass", 0.5)), MASS_CAP)
    if mass <= 0:
        mass = 0.05  # upstream rigid.py: mass<=0 falls back to 0.05 kg
    friction = float(physics.get("friction", DEFAULT_FRICTION))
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


#: Interact tasks (dual_x5_and_franka_competition in upstream _task.yml):
#: a Franka Panda support arm demonstrates behind the table.
SUPPORT_ARM_TASKS = ("imitate_sorting_sequence", "make_kong", "play_tic_tac_toe")
SUPPORT_BASE_POS = [0.0, 0.6, 0.765]
SUPPORT_BASE_QUAT = [0.707, 0.0, 0.0, -0.707]
FRANKA_URDF = ROOT / "assets_genesis" / "embodiments" / "franka-panda" / "panda.urdf"
#: env/robot_manager/robot_config/franka.py init_state + ImplicitActuatorCfg.
FRANKA_ARM_CFG = {
    "gripper_names": ("panda_finger_joint1", "panda_finger_joint2"),
    "frozen": {
        "panda_joint1": 0.0,
        "panda_joint2": 0.19634954084936207,
        "panda_joint3": 0.0,
        "panda_joint4": -2.617993877991494,
        "panda_joint5": 0.0,
        "panda_joint6": 2.941592653589793,
        "panda_joint7": 0.7853981633974483,
        "panda_finger_joint1": 0.04,
        "panda_finger_joint2": 0.04,
    },
    "gains": {
        "panda_joint1": (1000.0, 200.0),
        "panda_joint2": (1000.0, 200.0),
        "panda_joint3": (1000.0, 200.0),
        "panda_joint4": (1000.0, 200.0),
        "panda_joint5": (400.0, 80.0),
        "panda_joint6": (400.0, 80.0),
        "panda_joint7": (400.0, 80.0),
        "panda_finger_joint1": (2000.0, 100.0),
        "panda_finger_joint2": (2000.0, 100.0),
    },
}


def _quat_mul_wxyz(q1, q2):
    w1, x1, y1, z1 = (float(v) for v in q1)
    w2, x2, y2, z2 = (float(v) for v in q2)
    return [
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ]


def _quat_conj(q):
    return [float(q[0]), -float(q[1]), -float(q[2]), -float(q[3])]


def _quat_rot_vec(q, v):
    """Rotate vector v by wxyz quaternion q."""
    import numpy as np

    w, x, y, z = (float(c) for c in q)
    qv = np.array([x, y, z])
    vv = np.asarray(v, dtype=np.float64)
    t = 2.0 * np.cross(qv, vv)
    return vv + w * t + np.cross(qv, t)


def _part_mass_volume(part) -> float:
    """Mesh volume of one part (convex-hull proxy for open shells)."""
    import trimesh

    vol = 0.0
    for m in part.meshes:
        mesh = trimesh.Trimesh(vertices=m.vertices, faces=m.triangles, process=False)
        try:
            v = float(mesh.volume)
        except Exception:  # noqa: BLE001 -- open/degenerate shells
            v = 0.0
        if v <= 0:
            v = float(mesh.convex_hull.volume) if len(mesh.vertices) >= 4 else 0.0
        vol += abs(v)
    return vol


def _emit_articulation(
    worldbody,
    asset,
    actuator,
    task_name,
    label,
    cat,
    idx,
    pos,
    quat_wxyz,
    physics,
    qpos_parts,
    qpos_names,
    articulations_meta,
    actuator_meta,
):
    """One articulated layout object (laptop/toaster/button/egg_holder).

    USD part/joint structure -> nested MJCF bodies: the root part sits at the
    frozen pose (welded when the USD anchors it to the world, free otherwise
    — laptop), each non-fixed joint becomes a child body at the joint frame
    with a hinge/slide joint (revolute limits converted deg->rad), DriveAPI
    joints get a ``<position>`` actuator (kp/kv = DriveAPI stiffness/damping,
    the identical force law; the runtime pins ctrl to the drive target at
    reset so spring buttons rest against their range limit exactly like
    upstream's ``reset_drive``) or plain joint damping when kp == 0 (laptop
    lid). Joint DOFs append to the world qpos at
    their drive-rest position (clamp(target, lower, upper)); per-label joint
    /link tables land in the pack meta for the judge spec.
    """
    import numpy as np

    geom = load_object_geometry(_object_usd_path("Articulation", cat, idx))
    parts = {p.name: p for p in geom.parts}
    children = {j.body1: j for j in geom.joints if j.joint_type != "fixed"}
    roots = [name for name in parts if name not in children]
    if len(roots) != 1:
        raise RobodojoWorldError(
            f"{label}: 关节资产 {cat}/{idx:05d} 根部件数={len(roots)}（期望 1）"
        )
    root_name = roots[0]

    total_mass = float((physics or {}).get("mass") or 0.1)
    volumes = {name: _part_mass_volume(p) for name, p in parts.items()}
    vol_sum = sum(volumes.values()) or 1.0

    def _mass(name: str) -> float:
        return max(0.01, total_mass * volumes[name] / vol_sum)

    body_names: dict[str, str] = {}
    joint_meta: dict[str, dict] = {}
    frozen: list[tuple[str, float]] = []  # (qpos_name, value) in tree order

    def _emit_part(name: str, parent_body, body_pos, body_quat, joint=None):
        body_name = f"obj_{label}" if joint is None else f"obj_{label}__{name}"
        body_names[name] = body_name
        body = _sub(parent_body, "body", name=body_name, pos=body_pos, quat=body_quat)
        if joint is None and not geom.anchored:
            _sub(body, "freejoint", name=f"obj_{label}_freej")
            qpos_parts.extend([*pos, *quat_wxyz])
            qpos_names.extend(
                [f"{label}.pos.{a}" for a in "xyz"]
                + [f"{label}.quat.{a}" for a in "wxyz"]
            )
        part = parts[name]
        mass = _mass(name)
        inertial = _sub(body, "inertial", mass=f"{mass:.8g}", pos=[0.0, 0.0, 0.0])
        mins, maxs = _part_bbox(part)
        extents = np.maximum(maxs - mins, 1e-4)
        inertial.set(
            "diaginertia", " ".join(f"{v:.8g}" for v in _box_inertia(mass, extents))
        )
        for i, m in enumerate(part.meshes):
            mesh_name = f"{task_name}_{label}_{name}_{i}"
            rel = _write_stl(mesh_name, *_collision_mesh(m))
            _sub(asset, "mesh", name=mesh_name, file=rel)
            _sub(
                body,
                "geom",
                type="mesh",
                mesh=mesh_name,
                friction=f"{float((physics or {}).get('friction') or 0.6):.6g} 0.005 0.0001",
                rgba=[0.7, 0.72, 0.78, 1],
            )
        if joint is not None:
            axis_child = _quat_rot_vec(_quat_conj(joint.local_rot1), joint.axis)
            axis_child = axis_child / (np.linalg.norm(axis_child) or 1.0)
            jtype = "hinge" if joint.joint_type == "revolute" else "slide"
            lower, upper = float(joint.lower), float(joint.upper)
            if jtype == "hinge":
                lower, upper = np.deg2rad(lower), np.deg2rad(upper)
            jname = f"obj_{label}__{joint.name}"
            attrs = {
                "name": jname,
                "type": jtype,
                "axis": " ".join(f"{v:.8g}" for v in axis_child),
                "damping": f"{max(joint.drive_kd, 0.0):.8g}",
                "armature": "0.001",
            }
            if np.isfinite(lower) and np.isfinite(upper):
                attrs["range"] = f"{lower:.8g} {upper:.8g}"
            if joint.drive_kp > 0.0:
                # UsdPhysics.DriveAPI force = kp*(target-pos) - kd*vel: a
                # <position> actuator with kv=kd is the identical law (Genesis
                # joint stiffness proved ~100x too weak on the engine). The
                # runtime pins ctrl to the drive target at reset; ctrlrange
                # must include the target so spring buttons rest against
                # their range limit exactly like upstream's reset_drive.
                attrs["damping"] = "0"
                target = float(joint.drive_target)
                lo = min(lower, target) if np.isfinite(lower) else target
                hi = max(upper, target) if np.isfinite(upper) else target
                _sub(
                    actuator,
                    "position",
                    joint=jname,
                    kp=f"{joint.drive_kp:.8g}",
                    kv=f"{max(joint.drive_kd, 0.0):.8g}",
                    ctrlrange=f"{lo:.8g} {hi:.8g}",
                )
                actuator_meta.append(
                    {"qpos_name": f"{label}.{joint.name}", "ctrl": target}
                )
            _sub(body, "joint", **attrs)
            rest = 0.0
            if joint.drive_kp > 0.0:
                target = float(joint.drive_target)
                rest = min(max(target, lower), upper) if np.isfinite(lower) else target
            qpos_name = f"{label}.{joint.name}"
            qpos_parts.append(float(rest))
            qpos_names.append(qpos_name)
            frozen.append((qpos_name, float(rest)))
            joint_meta[joint.name] = {
                "qpos_name": qpos_name,
                "type": joint.joint_type,
                "lower": float(lower) if np.isfinite(lower) else None,
                "upper": float(upper) if np.isfinite(upper) else None,
                "rest": float(rest),
                # Static-FK data for the judge's offline articulation poses:
                # the child body frame in the parent part frame plus the
                # joint axis in the child frame (MJCF joint semantics).
                "parent": joint.body0,
                "part": joint.body1,
                "body": body_name,
                "body_pos": [float(v) for v in body_pos],
                "body_quat": [float(v) for v in body_quat],
                "axis": [float(v) for v in axis_child],
            }
        for child_joint in geom.joints:
            if child_joint.body0 != name or child_joint.joint_type == "fixed":
                continue
            child_pos = np.asarray(child_joint.local_pos0, dtype=np.float64)
            child_quat = _quat_mul_wxyz(child_joint.local_rot0, _quat_conj(child_joint.local_rot1))
            # body pos must also account for the child-frame offset pos1.
            offset = _quat_rot_vec(child_quat, child_joint.local_pos1)
            _emit_part(
                child_joint.body1,
                body,
                (child_pos - offset).tolist(),
                child_quat,
                joint=child_joint,
            )

    _emit_part(root_name, worldbody, list(pos), list(quat_wxyz))
    articulations_meta[label] = {
        "root_body": body_names[root_name],
        "root_part": root_name,
        "anchored": bool(geom.anchored),
        "joints": joint_meta,
        "links": {name: body_names[name] for name in parts},
    }


def _part_bbox(part):
    import numpy as np

    all_v = [m.vertices for m in part.meshes]
    if not all_v:
        return np.zeros(3), np.ones(3) * 1e-3
    v = np.concatenate(all_v)
    return v.min(axis=0), v.max(axis=0)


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
    actuator = ET.SubElement(mujoco, "actuator")
    actuator_meta: list[dict] = []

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

    # Dynamic entries (the conveyor) are mass-0 kinematic props upstream
    # (dynamic.py only ever applies the saved pose) — bake the physics.size
    # box as a welded static body, like the table.
    for label, objs in (layout.get("Dynamic") or {}).items():
        for obj in objs:
            obj_label = obj.get("label", label)
            while obj_label in used_labels:
                obj_label = f"{obj_label}_x"
            used_labels.add(obj_label)
            size = (obj.get("physics") or {}).get("size")
            if not size:
                raise RobodojoWorldError(
                    f"Dynamic 条目 {obj_label} 缺 physics.size（无法烘焙静态盒）"
                )
            dyn = _sub(
                worldbody,
                "body",
                name=f"static_{obj_label}",
                pos=obj["default_pos"],
                quat=obj.get("default_ori", [1, 0, 0, 0]),
            )
            _sub(
                dyn,
                "geom",
                name=f"static_{obj_label}_box",
                type="box",
                size=[size[0] / 2, size[1] / 2, size[2] / 2],
                friction="0.8 0.005 0.0001",
                rgba=[0.35, 0.37, 0.4, 1],
            )

    for side, base_pos, base_quat in ARM_BASES:
        _emit_arm(
            worldbody,
            asset,
            actuator,
            template,
            side,
            base_pos,
            base_quat,
            qpos_parts,
            qpos_names,
            actuator_meta,
        )

    support_arm_meta = None
    if inst.get("task") in SUPPORT_ARM_TASKS:
        # Interact tasks: bake the Franka demonstration arm behind the table
        # (dual_x5_and_franka_competition); the runtime replays its recorded
        # trajectory open-loop through the position actuators.
        franka_template = load_arm_template(FRANKA_URDF)
        _emit_arm(
            worldbody,
            asset,
            actuator,
            franka_template,
            "support",
            SUPPORT_BASE_POS,
            SUPPORT_BASE_QUAT,
            qpos_parts,
            qpos_names,
            actuator_meta,
            arm_cfg=FRANKA_ARM_CFG,
        )
        support_arm_meta = {
            "arm_name": "support_arm0",
            "ee_link": "support_panda_hand",
            "gripper_joints": ["panda_finger_joint1", "panda_finger_joint2"],
            "gripper_scale": [-0.01, 0.04],
            "base_pos": SUPPORT_BASE_POS,
            "base_quat": SUPPORT_BASE_QUAT,
        }

    # Task-irrelevant clutter distractors go to a separate MJCF entity so the
    # runtime can load it with the xuvdb SDF collision path (no CoACD) while
    # task-relevant objects keep the default convexify pipeline.
    clutter_mujoco = None
    clutter_asset = None
    clutter_worldbody = None
    clutter_qpos_parts: list[float] = []
    clutter_qpos_names: list[str] = []

    # Fluid containers are kinematically pinned by the runtime (Genesis
    # legacy PBD<->dynamic-thin-shell coupling cannot hold liquid in a free
    # light bottle); with pinning active the mass is never exercised, so a
    # heavy bottle keeps the composer's unpinned reset stabilisation stable.
    fluid_containers = {
        obj.get("relative_plane")
        for objs in (layout.get("Fluid") or {}).values()
        for obj in objs
        if obj.get("relative_plane")
    }

    for cat, objs in (layout.get("Rigid") or {}).items():
        for i, obj in enumerate(objs):
            # Clutter entries carry no ``label``; synthesize a unique one.
            label = obj.get("label") or f"{cat}_{int(obj.get('category_idx', 0))}_{i}"
            while label in used_labels:
                label = f"{label}_x"
            used_labels.add(label)
            if label in fluid_containers:
                obj = {
                    **obj,
                    "physics": {
                        **(obj.get("physics") or {}),
                        "_kinematic_container": True,
                    },
                }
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

    articulations_meta: dict[str, dict] = {}
    for cat, objs in (layout.get("Articulation") or {}).items():
        for obj in objs:
            label = obj.get("label") or cat
            while label in used_labels:
                label = f"{label}_x"
            used_labels.add(label)
            _emit_articulation(
                worldbody,
                asset,
                actuator,
                task_name,
                label,
                obj.get("category", cat),
                int(obj.get("category_idx", 0)),
                obj["default_pos"],
                obj["default_ori"],
                obj.get("physics"),
                qpos_parts,
                qpos_names,
                articulations_meta,
                actuator_meta,
            )

    fluids_meta: list[dict] = []
    for cat, objs in (layout.get("Fluid") or {}).items():
        for i, obj in enumerate(objs):
            label = obj.get("label") or f"{cat}_{i}"
            while label in used_labels:
                label = f"{label}_x"
            used_labels.add(label)
            fluids_meta.append(
                _export_fluid(
                    task_name, label, cat, int(obj.get("category_idx", 0)), obj
                )
            )

    garments_meta: list[dict] = []
    for cat, objs in (layout.get("Garment") or {}).items():
        for i, obj in enumerate(objs):
            label = obj.get("label") or f"{cat}_{i}"
            while label in used_labels:
                label = f"{label}_x"
            used_labels.add(label)
            garments_meta.append(
                _export_garment(
                    task_name, label, cat, int(obj.get("category_idx", 0)), obj
                )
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
        "articulations": articulations_meta,
        "actuators": actuator_meta,
        "support_arm": support_arm_meta,
        "fluids": fluids_meta,
        "garments": garments_meta,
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
