#!/usr/bin/env python3
"""Build the EmbodiedSWE EFE MJCF worlds from the robobench scene cfgs.

Runs in .usdvenv (usd-core + trimesh; no Genesis, no isaaclab). Per task:

* the scene cfg comes from the ENVS **binding** for the task's preset
  (``robobench.suites.<suite>.configs.envs`` imported offline; the binding
  carries the frozen frame — e.g. the Franka bindings pin ``surface_z=0.0``
  and per-scene layouts, so the cfg defaults' table cannot be trusted);
* the frozen instance (``environment/sim/instance.json``) provides every
  dynamic body's root pose (the ``esw-instance/1`` start_state) — it is
  authoritative; cfg layout fields only place static furniture the instance
  does not list (foam stands, knife rests, procedural colliders);
* each asset USD contributes authored collision (``CollisionAPI`` meshes ->
  convex hull; SDF approximation -> hull + an ``unknowns`` note, MuJoCo has
  no SDF contact), primitive geoms (Cylinder/Cube -> MJCF cylinder/box) and
  visual meshes; mass/COM/inertia come from ``MassAPI`` (authored) or are
  recomputed from the collision hulls when the binding overrides mass/scale;
* articulated assets (the tool_packing chest) are extracted per link and
  emitted with real MJCF slide joints; kinematic Isaac bodies (cases, pan,
  plate, board, cm_* shells) become fixed bodies; thin meshes that fail
  MuJoCo's volume check get a thin-box stand-in on the VISUAL path only —
  collision keeps the convex hull (the bulb socket's threaded nut is thin
  but its hull is a valid chunky collider).

Output: ``assets/embodiedswe/worlds/<task>.xml`` + ``.meta.json`` + meshes
under ``assets/embodiedswe/assets/<task>/``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import labutopia_usd as lu  # noqa: E402  (shared USD/mesh machinery)

ROOT = lu.ROOT
KB_PATH = ROOT / "data/efe/compile/embodiedswe.yaml"
TASKS = ROOT / ".efe_stage/efe-git/tasks/embodiedswe"
OUT_WORLDS = ROOT / "assets/embodiedswe/worlds"
OUT_ASSETS = ROOT / "assets/embodiedswe/assets"
RB_PKG = ROOT / ".efe_stage/rb_pkg"

#: SDF-approximated collision has no MuJoCo counterpart; the hull of the same
#: mesh is the stand-in (threaded contacts are a recorded fidelity gap).
_SDF_NOTE = "sdf approximation -> convex hull (no SDF contact in MuJoCo)"


# --------------------------------------------------------------------------- cfg import
_TEXT_LAYERS_DONE = False


def _ensure_text_layers() -> None:
    """Mirror the text USD layers (.usda/.json/...) into the asset root.

    ``robobench.core.assets.ensure_assets`` copies Git-tracked text layers
    into the COSIGEN_ASSET_DIR mirror at env build; the .usda part wrappers
    (coffee machine cover/button, cup/tray/pod visuals) only exist there.
    """
    global _TEXT_LAYERS_DONE
    if _TEXT_LAYERS_DONE:
        return
    os.environ.setdefault(
        "COSIGEN_ASSET_DIR", str(ROOT / ".efe_stage/embodiedswe_assets")
    )
    root = Path(os.environ["COSIGEN_ASSET_DIR"]).resolve()
    for suite in ("assembly", "packing", "puzzle", "cutting"):
        src_root = RB_PKG / f"robobench/suites/{suite}/assets"
        if not src_root.is_dir():
            continue
        for src in src_root.rglob("*"):
            if src.suffix.lower() not in {".usda", ".mdl", ".urdf", ".xml", ".json"}:
                continue
            if not src.is_file():
                continue
            dst = root / src.relative_to(RB_PKG)
            if not dst.exists() or src.read_bytes() != dst.read_bytes():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dst)
    _TEXT_LAYERS_DONE = True


def _import_cfg(scene_module: str, scene_class: str):
    """Instantiate ``<SceneClass>Cfg`` from the mirrored robobench package."""
    os.environ.setdefault(
        "COSIGEN_ASSET_DIR", str(ROOT / ".efe_stage/embodiedswe_assets")
    )
    if str(RB_PKG) not in sys.path:
        sys.path.insert(0, str(RB_PKG))
    import importlib

    mod = importlib.import_module(scene_module)
    return getattr(mod, f"{scene_class}Cfg")()


def _binding_cfg(preset: str, scene_module: str, scene_class: str):
    """The ENVS binding's scene_cfg for `preset` (the frozen frame's cfg).

    Falls back to the scene-class default cfg when the preset is not
    registered (should not happen for the 13 OSC tasks).
    """
    os.environ.setdefault(
        "COSIGEN_ASSET_DIR", str(ROOT / ".efe_stage/embodiedswe_assets")
    )
    if str(RB_PKG) not in sys.path:
        sys.path.insert(0, str(RB_PKG))
    import importlib

    suite = preset.split(".")[0]
    try:
        importlib.import_module(f"robobench.suites.{suite}.configs.envs")
        from robobench.core.registries import ENVS

        cfg = ENVS.get(preset)().scene_cfg
        if cfg is not None:
            return cfg
    except KeyError:
        pass
    return _import_cfg(scene_module, scene_class)


# --------------------------------------------------------------------------- instance
def _instance(task_dir: Path) -> dict:
    return json.loads(
        (task_dir / "environment/sim/instance.json").read_text(encoding="utf-8")
    )


def _instance_poses(task_dir: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Frozen root poses from the start_state vector: name -> (pos, quat_wxyz)."""
    ss = _instance(task_dir)["start_state"]
    vec = np.asarray(ss["vector"], dtype=np.float64)
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    off = 0
    for entry, shape in ss["layout"]:
        n = int(np.prod(shape))
        if entry.endswith("/root_pose"):
            name = entry.split("/")[2]
            v = vec[off : off + n]
            out[name] = (v[:3].copy(), v[3:7].copy())  # wxyz
        off += n
    return out


def _instance_joint_pos(task_dir: Path, name: str) -> np.ndarray:
    """Frozen joint_position vector of one articulation (() when absent)."""
    ss = _instance(task_dir)["start_state"]
    vec = np.asarray(ss["vector"], dtype=np.float64)
    off = 0
    for entry, shape in ss["layout"]:
        n = int(np.prod(shape))
        if entry == f"/articulation/{name}/joint_position":
            return vec[off : off + n].copy()
        off += n
    return np.zeros(0)


# --------------------------------------------------------------------------- asset extraction
def _primitive_piece(prim, xf: np.ndarray) -> dict:
    """Cube/Cylinder collider prim -> primitive dict with the xform scale baked in.

    USD primitives carry a unit `size` and the real dimensions in the
    transform's per-axis scale (the Isaac authoring pattern); the emitted
    xform is rotation-only and `size` holds world-frame extents (cube: 3
    full edge lengths; cylinder: [radius, height]).
    """
    from pxr import UsdGeom

    t = xf[:3, 3]
    M = xf[:3, :3]
    S = np.linalg.norm(M, axis=0)
    S = np.where(S < 1e-12, 1.0, S)
    out_xf = np.eye(4)
    out_xf[:3, :3] = M / S
    out_xf[:3, 3] = t
    if prim.GetTypeName() == "Cube":
        e = float(UsdGeom.Cube(prim).GetSizeAttr().Get())
        return {
            "type": "cube",
            "xform": out_xf,
            "size": [e * float(S[0]), e * float(S[1]), e * float(S[2])],
            "axis": None,
        }
    cyl = UsdGeom.Cylinder(prim)
    r = float(cyl.GetRadiusAttr().Get())
    h = float(cyl.GetHeightAttr().Get())
    axis = str(cyl.GetAxisAttr().Get() or "Z")
    ai = {"X": 0, "Y": 1, "Z": 2}[axis]
    radial = [i for i in range(3) if i != ai]
    return {
        "type": "cylinder",
        "xform": out_xf,
        "size": [r * float((S[radial[0]] + S[radial[1]]) / 2.0), h * float(S[ai])],
        "axis": axis,
    }


def _collect_asset(usd_path: Path) -> dict:
    """One asset USD -> {visuals, colliders, primitives, mass} in asset frame."""
    from pxr import Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.Open(str(usd_path))
    it = Usd.TraverseInstanceProxies()
    visuals: list[dict] = []
    colliders: list[dict] = []
    primitives: list[dict] = []
    mass = com = inertia = None
    for prim in stage.Traverse(it):
        if prim.HasAPI(UsdPhysics.MassAPI) and prim.HasAPI(UsdPhysics.RigidBodyAPI):
            m = UsdPhysics.MassAPI(prim)
            mass = m.GetMassAttr().Get()
            c = m.GetCenterOfMassAttr().Get()
            if c is not None and all(math.isfinite(float(x)) for x in c):
                com = [float(x) for x in c]
            i = m.GetDiagonalInertiaAttr().Get()
            if i is not None and any(float(x) > 0 for x in i):
                inertia = [float(x) for x in i]
        t = prim.GetTypeName()
        if t == "Mesh":
            mesh = UsdGeom.Mesh(prim)
            pts = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
            if pts.size == 0:
                continue
            xf = lu._local_to_world(prim)
            pts = np.c_[pts, np.ones(len(pts))] @ xf.T
            piece = {
                "name": prim.GetName(),
                "vertices": pts[:, :3],
                "triangles": lu._mesh_faces(mesh),
            }
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                approx = ""
                if prim.HasAPI(UsdPhysics.MeshCollisionAPI):
                    approx = (
                        UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get()
                        or "convexHull"
                    )
                piece["approx"] = str(approx)
                colliders.append(piece)
            else:
                visuals.append(piece)
        elif t in ("Cylinder", "Cube") and prim.HasAPI(UsdPhysics.CollisionAPI):
            primitives.append(_primitive_piece(prim, lu._local_to_world(prim)))
    return {
        "visuals": visuals,
        "colliders": colliders,
        "primitives": primitives,
        "mass": float(mass) if mass else None,
        "com": com,
        "inertia": inertia,
    }


def _collect_links(usd_path: Path) -> dict:
    """Articulation USD -> {links: {name: asset-dict}, joints: [...]}.

    Each rigid-body link's meshes/primitives are re-expressed in the LINK
    frame; joints carry (type, axis, limits, body0, body1, pos0).
    """
    from pxr import Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.Open(str(usd_path))
    it = Usd.TraverseInstanceProxies()
    prims = list(stage.Traverse(it))
    link_prims = [p for p in prims if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    links: dict[str, dict] = {}
    for lp in link_prims:
        inv = np.linalg.inv(lu._local_to_world(lp))
        visuals: list[dict] = []
        colliders: list[dict] = []
        primitives: list[dict] = []
        mass = com = inertia = None
        for prim in prims:
            if prim == lp or not prim.GetPath().HasPrefix(lp.GetPath()):
                continue
            # a mesh belongs to its CLOSEST rigid-body ancestor
            if any(
                other != lp
                and other.GetPath().HasPrefix(lp.GetPath())
                and prim.GetPath().HasPrefix(other.GetPath())
                for other in link_prims
            ):
                continue
            if prim.HasAPI(UsdPhysics.MassAPI) and prim.HasAPI(UsdPhysics.RigidBodyAPI):
                m = UsdPhysics.MassAPI(prim)
                mass = m.GetMassAttr().Get()
                c = m.GetCenterOfMassAttr().Get()
                if c is not None and all(math.isfinite(float(x)) for x in c):
                    com = [float(x) for x in c]
                i = m.GetDiagonalInertiaAttr().Get()
                if i is not None and any(float(x) > 0 for x in i):
                    inertia = [float(x) for x in i]
            t = prim.GetTypeName()
            if t == "Mesh":
                mesh = UsdGeom.Mesh(prim)
                pts = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
                if pts.size == 0:
                    continue
                xf = inv @ lu._local_to_world(prim)
                pts = np.c_[pts, np.ones(len(pts))] @ xf.T
                piece = {
                    "name": prim.GetName(),
                    "vertices": pts[:, :3],
                    "triangles": lu._mesh_faces(mesh),
                }
                if prim.HasAPI(UsdPhysics.CollisionAPI):
                    approx = ""
                    if prim.HasAPI(UsdPhysics.MeshCollisionAPI):
                        approx = (
                            UsdPhysics.MeshCollisionAPI(prim)
                            .GetApproximationAttr()
                            .Get()
                            or "convexHull"
                        )
                    piece["approx"] = str(approx)
                    colliders.append(piece)
                else:
                    visuals.append(piece)
            elif t in ("Cylinder", "Cube") and prim.HasAPI(UsdPhysics.CollisionAPI):
                primitives.append(
                    _primitive_piece(prim, inv @ lu._local_to_world(prim))
                )
        links[lp.GetName()] = {
            "visuals": visuals,
            "colliders": colliders,
            "primitives": primitives,
            "mass": float(mass) if mass else None,
            "com": com,
            "inertia": inertia,
        }
    joints: list[dict] = []
    for prim in prims:
        t = prim.GetTypeName()
        if t not in ("PhysicsPrismaticJoint", "PhysicsRevoluteJoint"):
            continue
        j = UsdPhysics.Joint(prim)
        b0 = j.GetBody0Rel().GetTargets()
        b1 = j.GetBody1Rel().GetTargets()
        axis = "Z"
        lo = hi = None
        if t == "PhysicsPrismaticJoint":
            pj = UsdPhysics.PrismaticJoint(prim)
            axis = str(pj.GetAxisAttr().Get() or "Z")
            lo = pj.GetLowerLimitAttr().Get()
            hi = pj.GetUpperLimitAttr().Get()
        joints.append(
            {
                "name": prim.GetName(),
                "type": "slide" if t == "PhysicsPrismaticJoint" else "hinge",
                "axis": axis,
                "lo": float(lo) if lo is not None else None,
                "hi": float(hi) if hi is not None else None,
                "body0": str(b0[0].name) if b0 else "",
                "body1": str(b1[0].name) if b1 else "",
                "pos0": [float(v) for v in (j.GetLocalPos0Attr().Get() or (0, 0, 0))],
            }
        )
    return {"links": links, "joints": joints}


def _hull_stl(piece: dict, out: Path, unknowns: list[str], tag: str) -> str:
    """Convex hull of a collider mesh -> STL file name (SDF note recorded)."""
    import trimesh

    if piece.get("approx") == "sdf":
        unknowns.append(f"{tag}: {_SDF_NOTE}")
    mesh = trimesh.Trimesh(
        vertices=piece["vertices"], faces=piece["triangles"], process=True
    )
    hull = mesh.convex_hull
    fn = f"{tag}.stl"
    trimesh.Trimesh(
        vertices=np.asarray(hull.vertices), faces=np.asarray(hull.faces), process=False
    ).export(str(out / fn))
    return fn


def _decimate(
    v: np.ndarray, f: np.ndarray, target: int = 190_000
) -> tuple[np.ndarray, np.ndarray]:
    """Vertex-clustering decimation (no external backend) for visual meshes.

    MuJoCo rejects STL meshes over 200k faces; scanned visuals (the green
    mug: 600k) exceed it. Clusters vertices on a shrinking voxel grid and
    drops degenerate faces until under `target`.
    """
    if len(f) <= target:
        return v, f
    cell = float(np.max(v.max(axis=0) - v.min(axis=0))) / 200.0
    while True:
        key = np.floor(v / cell).astype(np.int64)
        _, idx = np.unique(key, axis=0, return_inverse=True)
        f2 = idx[f]
        keep = (f2[:, 0] != f2[:, 1]) & (f2[:, 1] != f2[:, 2]) & (f2[:, 2] != f2[:, 0])
        f2 = f2[keep]
        if len(f2) <= target or cell > 1.0:
            break
        cell *= 1.6
    n = int(idx.max()) + 1
    v2 = np.zeros((n, 3))
    np.add.at(v2, idx, v)
    counts = np.bincount(idx, minlength=n).clip(min=1)
    v2 /= counts[:, None]
    return v2, f2


def _write_visual(piece: dict, out: Path, tag: str) -> str:
    fn = f"{tag}.stl"
    v, f = _decimate(piece["vertices"], piece["triangles"])
    lu._write_stl(out / fn, v, f)
    return fn


# --------------------------------------------------------------------------- MJCF emit
def _quat_attr(q_wxyz) -> str:
    return " ".join(f"{float(v):.8g}" for v in q_wxyz)


def _flat_box(v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(centre, half) of the thin-box stand-in for a degenerate mesh."""
    lo, hi = v.min(axis=0), v.max(axis=0)
    ext = hi - lo
    return (lo + hi) / 2.0, np.maximum(ext, 2e-3) / 2.0


def _visual_flat_guard(
    v: np.ndarray, f: np.ndarray
) -> tuple[np.ndarray, np.ndarray] | None:
    """Thin-box stand-in for VISUAL meshes with no usable volume.

    MuJoCo validates every referenced mesh's volume at compile; thin PCB
    boards / sliver visuals are degenerate. trimesh's watertight volume is
    the same test MuJoCo effectively applies. Collision meshes never take
    this path (their hull is tested instead — a thin threaded nut keeps its
    chunky hull, only a genuinely flat hull falls back to the box).
    """
    import trimesh

    lo, hi = v.min(axis=0), v.max(axis=0)
    ext = hi - lo
    degenerate = float(ext.min()) < 1e-3
    if not degenerate:
        try:
            mesh = trimesh.Trimesh(vertices=v, faces=f, process=True)
            degenerate = (not mesh.is_watertight) or abs(float(mesh.volume)) < 1e-9
        except Exception:  # noqa: BLE001
            degenerate = True
    if not degenerate:
        return None
    return _flat_box(v)


def _hull_degenerate(piece: dict) -> tuple[np.ndarray, np.ndarray] | None:
    """(centre, half) when even the collider's convex hull has no volume."""
    import trimesh

    try:
        mesh = trimesh.Trimesh(
            vertices=piece["vertices"], faces=piece["triangles"], process=True
        )
        hull = mesh.convex_hull
        v = np.asarray(hull.vertices)
        if len(v) < 4:
            return _flat_box(piece["vertices"])
        lo, hi = v.min(axis=0), v.max(axis=0)
        if float((hi - lo).min()) < 1e-3 or abs(float(hull.volume)) < 1e-9:
            return _flat_box(v)
    except Exception:  # noqa: BLE001
        return _flat_box(piece["vertices"])
    return None


def _emit_asset_geoms(
    parent: ET.Element,
    asset: dict,
    asset_dir: Path,
    mesh_files: dict[str, str],
    prefix: str,
    unknowns: list[str],
    collide: bool = True,
) -> None:
    """Visual + collision geoms of one extracted asset under `parent`."""
    for i, piece in enumerate(asset["visuals"]):
        flat = _visual_flat_guard(piece["vertices"], piece["triangles"])
        if flat is not None:
            centre, half = flat
            g = ET.SubElement(parent, "geom")
            g.set("name", f"{prefix}_vis{i}")
            g.set("type", "box")
            g.set("pos", " ".join(f"{x:.8g}" for x in centre))
            g.set("size", " ".join(f"{x:.8g}" for x in half))
            g.set("contype", "0")
            g.set("conaffinity", "0")
            g.set("rgba", "0.75 0.75 0.78 1")
            continue
        fn = _write_visual(piece, asset_dir, f"{prefix}__vis{i}")
        mesh_files[fn] = fn
        g = ET.SubElement(parent, "geom")
        g.set("name", f"{prefix}_vis{i}")
        g.set("type", "mesh")
        g.set("mesh", fn)
        g.set("contype", "0")
        g.set("conaffinity", "0")
        g.set("rgba", "0.75 0.75 0.78 1")
    if not collide:
        return
    for i, piece in enumerate(asset["colliders"]):
        flat = _hull_degenerate(piece)
        if flat is not None:
            centre, half = flat
            g = ET.SubElement(parent, "geom")
            g.set("name", f"{prefix}_col{i}")
            g.set("type", "box")
            g.set("pos", " ".join(f"{x:.8g}" for x in centre))
            g.set("size", " ".join(f"{x:.8g}" for x in half))
            if piece.get("approx") == "sdf":
                unknowns.append(f"{prefix}_col{i}: {_SDF_NOTE}")
            continue
        fn = _hull_stl(piece, asset_dir, unknowns, f"{prefix}__col{i}")
        mesh_files[fn] = fn
        g = ET.SubElement(parent, "geom")
        g.set("name", f"{prefix}_col{i}")
        g.set("type", "mesh")
        g.set("mesh", fn)
    for i, prim in enumerate(asset["primitives"]):
        g = ET.SubElement(parent, "geom")
        g.set("name", f"{prefix}_prim{i}")
        t = prim["xform"][:3, 3]
        R = prim["xform"][:3, :3]
        g.set("pos", " ".join(f"{v:.8g}" for v in t))
        g.set("quat", _quat_attr(lu._mat_to_quat_wxyz(R)))
        if prim["type"] == "cylinder":
            radius, height = prim["size"]
            # USD cylinder axis (default Z) -> MuJoCo cylinder is z-axis too;
            # rotate if the authored axis differs.
            if prim.get("axis") == "X":
                g.set("quat", _quat_attr(lu._mat_to_quat_wxyz(R @ _rot_y90())))
            elif prim.get("axis") == "Y":
                g.set("quat", _quat_attr(lu._mat_to_quat_wxyz(R @ _rot_x90())))
            g.set("type", "cylinder")
            g.set("size", f"{radius:.8g} {height / 2.0:.8g}")
        else:
            g.set("type", "box")
            g.set("size", " ".join(f"{float(v) / 2.0:.8g}" for v in prim["size"]))


def _rot_x90() -> np.ndarray:
    return np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float64)


def _rot_y90() -> np.ndarray:
    return np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], dtype=np.float64)


def _scale_asset(asset: dict, s: float | tuple) -> dict:
    """Per-axis scale of an extracted asset (vertices + primitive frames)."""
    sv = np.asarray(s if isinstance(s, tuple) else (s, s, s), dtype=np.float64)
    if np.allclose(sv, 1.0):
        return asset
    uniform = bool(np.allclose(sv, sv[0]))
    out = dict(asset)
    out["visuals"] = [{**p, "vertices": p["vertices"] * sv} for p in asset["visuals"]]
    out["colliders"] = [
        {**p, "vertices": p["vertices"] * sv} for p in asset["colliders"]
    ]
    prims = []
    for prim in asset["primitives"]:
        xf = prim["xform"].copy()
        xf[:3, 3] *= sv
        if prim["type"] == "cube":
            size = [float(v) * float(sv[i]) for i, v in enumerate(prim["size"])]
        elif uniform:
            size = [float(v) * sv[0] for v in prim["size"]]
        else:  # non-uniformly scaled cylinder: mean radial, z axial
            r, h = prim["size"]
            size = [float(r) * float((sv[0] + sv[1]) / 2), float(h) * float(sv[2])]
        prims.append({**prim, "xform": xf, "size": size})
    out["primitives"] = prims
    return out


def _pieces_for_inertia(asset: dict) -> list[dict]:
    """Collider meshes + primitives as mesh pieces for mass-property maths."""
    pieces = list(asset["colliders"])
    for prim in asset["primitives"]:
        xf = prim["xform"]
        t = xf[:3, 3]
        R = xf[:3, :3]
        if prim["type"] == "cylinder":
            r, h = prim["size"]
            size = (2 * r, 2 * r, h)
        elif len(prim["size"]) == 3:
            size = tuple(float(v) for v in prim["size"])
        else:
            size = (prim["size"][0],) * 3
        hx, hy, hz = (v / 2.0 for v in size)
        corners = np.array(
            [
                [sx * hx, sy * hy, sz * hz]
                for sx in (-1, 1)
                for sy in (-1, 1)
                for sz in (-1, 1)
            ]
        )
        piece = _box_piece(size, (0, 0, 0))
        piece["vertices"] = corners @ R.T + t
        pieces.append(piece)
    return pieces


def _inertial_xml(
    parent: ET.Element,
    asset: dict,
    tag: str,
    unknowns: list[str],
    mass: float | None = None,
    recompute: bool = False,
) -> None:
    """Inertial from authored MassAPI, or recomputed from collision hulls.

    `recompute` (mass/scale overrides) derives COM + inertia from the
    collider hulls at the target mass — PhysX does the same from the
    collision geometry when a scene overrides mass only.
    """
    if mass is None:
        mass = asset["mass"] if asset["mass"] else 0.05
    com = asset["com"]
    inertia = asset["inertia"]
    if recompute or com is None or inertia is None:
        volume, c, i_unit = lu._mass_properties(_pieces_for_inertia(asset))
        if volume > 0:
            com = [float(v) for v in c]
            i = i_unit * (mass / volume)
            inertia = [float(i[k, k]) for k in range(3)]
            if recompute:
                unknowns.append(f"{tag}: inertia recomputed from collision hulls")
        else:
            com = com or [0.0, 0.0, 0.0]
            i0 = max(1e-6, mass * 1e-3)
            inertia = [i0, i0, i0]
            unknowns.append(f"{tag}: no authored inertia; isotropic {i0:.1e} used")
    el = ET.SubElement(parent, "inertial")
    el.set("pos", " ".join(f"{v:.8g}" for v in com))
    el.set("mass", f"{mass:.8g}")
    el.set("diaginertia", " ".join(f"{v:.8g}" for v in inertia))


def _box_piece(size: tuple, pos: tuple, rot_z_deg: float = 0.0) -> dict:
    """A box as a mesh piece (8 corners + 12 triangles) in body frame."""
    hx, hy, hz = (float(v) / 2.0 for v in size)
    v = np.array(
        [
            [sx * hx, sy * hy, sz * hz]
            for sx in (-1, 1)
            for sy in (-1, 1)
            for sz in (-1, 1)
        ]
    )
    if rot_z_deg:
        a = math.radians(rot_z_deg)
        R = np.array(
            [[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]]
        )
        v = v @ R.T
    v = v + np.asarray(pos, dtype=np.float64)
    f = np.array(
        [
            [0, 1, 3],
            [0, 3, 2],
            [4, 6, 7],
            [4, 7, 5],
            [0, 2, 6],
            [0, 6, 4],
            [1, 5, 7],
            [1, 7, 3],
            [0, 4, 5],
            [0, 5, 1],
            [2, 3, 7],
            [2, 7, 6],
        ]
    )
    return {"name": "box", "vertices": v, "triangles": f}


def _asset_from_boxes(boxes: list[dict], mass: float | None = None) -> dict:
    """Procedural box colliders as an asset dict.

    The boxes ride along as ``box_geoms`` (emitted as exact MJCF box geoms);
    mesh pieces of them feed the inertia computation only.
    """
    colliders = [
        _box_piece(b["size"], b["pos"], float(b.get("rot_z", 0.0))) for b in boxes
    ]
    asset = {
        "visuals": [],
        "colliders": colliders,
        "primitives": [],
        "mass": mass,
        "com": None,
        "inertia": None,
        "box_geoms": list(boxes),
    }
    if mass:
        volume, com, i_unit = lu._mass_properties(colliders)
        if volume > 0:
            asset["com"] = [float(v) for v in com]
            i = i_unit * (mass / volume)
            asset["inertia"] = [float(i[k, k]) for k in range(3)]
    return asset


_AXIS_VEC = {"X": (1, 0, 0), "Y": (0, 1, 0), "Z": (0, 0, 1)}


# --------------------------------------------------------------------------- build emit
def _emit_static(
    worldbody: ET.Element,
    st: dict,
    asset_dir: Path,
    mesh_files: dict,
    unknowns: list[str],
) -> None:
    body = ET.SubElement(worldbody, "body")
    body.set("name", st["name"])
    body.set("pos", " ".join(f"{v:.8g}" for v in st.get("pos", (0, 0, 0))))
    body.set("quat", _quat_attr(st.get("quat", (1, 0, 0, 0))))
    if "boxes" in st:
        for i, b in enumerate(st["boxes"]):
            g = ET.SubElement(body, "geom")
            g.set("name", f"{st['name']}_box{i}")
            g.set("type", "box")
            g.set("pos", " ".join(f"{v:.8g}" for v in b["pos"]))
            if b.get("quat"):
                g.set("quat", _quat_attr(b["quat"]))
            g.set("size", " ".join(f"{v / 2.0:.8g}" for v in b["size"]))
            g.set("rgba", b.get("rgba", "0.17 0.17 0.2 1"))
        return
    asset = _collect_asset(st["usd"])
    asset = _scale_asset(asset, st.get("scale", 1.0))
    _emit_asset_geoms(
        body,
        asset,
        asset_dir,
        mesh_files,
        st["name"],
        unknowns,
        collide=st.get("collide", True),
    )
    if st.get("backing"):
        # pen_holder's lab_table workaround: the vendored table's collision
        # box sits ~180 deg off its visual (measured in Isaac), so back the
        # WHOLE visual footprint with an invisible slab whose top sits
        # 0.5 mm below the authored collision top.
        R = lu._quat_wxyz_to_mat(st.get("quat", (1, 0, 0, 0)))
        t = np.asarray(st.get("pos", (0, 0, 0)), dtype=np.float64)
        vis = np.vstack([p["vertices"] for p in asset["visuals"]])
        vis_w = vis @ R.T + t
        col = np.vstack([p["vertices"] for p in asset["colliders"]])
        col_w = col @ R.T + t
        top = float(col_w[:, 2].max()) - 0.0005
        lo, hi = vis_w.min(axis=0), vis_w.max(axis=0)
        g = ET.SubElement(worldbody, "geom")
        g.set("name", f"{st['name']}_backing")
        g.set("type", "box")
        centre = [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, top - 0.025]
        g.set("pos", " ".join(f"{v:.8g}" for v in centre))
        g.set("size", f"{(hi[0] - lo[0]) / 2:.8g} {(hi[1] - lo[1]) / 2:.8g} 0.025")
        g.set("rgba", _INVISIBLE)
        unknowns.append(
            f"{st['name']}: collision box sits ~180 deg off the visual (Isaac "
            "quirk) — full-footprint backing slab added 0.5 mm below the "
            "authored collision top (the pen_holder scene's own workaround)"
        )


def _emit_body(
    worldbody: ET.Element,
    b: dict,
    asset_dir: Path,
    mesh_files: dict,
    unknowns: list[str],
) -> dict:
    pos, quat = b["pose"] if b["pose"] else (np.zeros(3), np.array([1, 0, 0, 0]))
    body = ET.SubElement(worldbody, "body")
    body.set("name", b["name"])
    body.set("pos", " ".join(f"{v:.8g}" for v in pos))
    body.set("quat", _quat_attr(quat))
    joint = b.get("joint")
    if joint:
        j = ET.SubElement(body, "joint")
        j.set("name", f"{b['name']}_joint")
        j.set("type", joint.get("type", "slide"))
        j.set("axis", " ".join(f"{v:.8g}" for v in joint["axis"]))
        if joint.get("range") is not None:
            j.set("range", " ".join(f"{v:.8g}" for v in joint["range"]))
        for attr in ("stiffness", "damping", "frictionloss", "springref"):
            if joint.get(attr) is not None:
                j.set(attr, f"{joint[attr]:.8g}")
    elif not b["fixed"]:
        ET.SubElement(body, "freejoint")
    asset = b.get("asset")
    if asset is None:
        asset = _collect_asset(b["usd"])
        asset = _scale_asset(asset, b.get("scale", 1.0))
    mass_override = b.get("mass")
    if not b["fixed"] or joint:
        _inertial_xml(
            body,
            asset,
            b["name"],
            unknowns,
            mass=mass_override,
            recompute=mass_override is not None or b.get("scale", 1.0) != 1.0,
        )
    box_geoms = asset.get("box_geoms") or b.get("box_geoms")
    _emit_asset_geoms(
        body,
        asset,
        asset_dir,
        mesh_files,
        b["name"],
        unknowns,
        collide=box_geoms is None,
    )
    for i, bx in enumerate(box_geoms or []):
        g = ET.SubElement(body, "geom")
        g.set("name", f"{b['name']}_box{i}")
        g.set("type", "box")
        g.set("pos", " ".join(f"{v:.8g}" for v in bx["pos"]))
        if bx.get("rot_z"):
            a = math.radians(bx["rot_z"])
            g.set("quat", _quat_attr([math.cos(a / 2), 0.0, 0.0, math.sin(a / 2)]))
        g.set("size", " ".join(f"{v / 2.0:.8g}" for v in bx["size"]))
        g.set("rgba", bx.get("rgba", _INVISIBLE))
    return {
        "usd": str(b.get("usd", "")),
        "fixed": b["fixed"],
        "joint": joint.get("type") if joint else None,
        "mass": mass_override if mass_override is not None else asset["mass"],
    }


# --------------------------------------------------------------------------- scene helpers
def _table_static(cfg, depth_scale: float = 1.0) -> tuple[dict | None, float]:
    """The workbench static + ground z from the (binding) cfg's table preset."""
    tables = getattr(cfg, "TABLES", None)
    table_key = getattr(cfg, "table", None)
    preset = tables[table_key] if tables and table_key else None
    wx, wy = getattr(cfg, "workbench_pos", (0.0, 0.0)) or (0.0, 0.0)
    surface_z = float(getattr(cfg, "surface_z", 0.0) or 0.0)
    if preset:
        table_z = surface_z - preset["top_offset"]
        ground_z = surface_z - preset["height"]
        quat = list(preset["orient"])
        s = float(preset["scale"])
    else:
        table_z, ground_z, quat, s = surface_z, surface_z - 1.0, [1, 0, 0, 0], 1.0
    statics = None
    if getattr(cfg, "workbench_usd", ""):
        statics = {
            "name": "table",
            "usd": Path(cfg.workbench_usd),
            "pos": [wx, wy, table_z],
            "quat": quat,
            "scale": (s, s * depth_scale, s),
            "backing": "lab_table" in str(cfg.workbench_usd),
        }
    return statics, ground_z


def _stand_boxes(specs: list[tuple[str, tuple, tuple]], rgba: str) -> list[dict]:
    """(name, size, pos) box specs -> static entries (one body per box)."""
    return [
        {
            "name": name,
            "boxes": [{"size": size, "pos": (0, 0, 0), "rgba": rgba}],
            "pos": pos,
        }
        for name, size, pos in specs
    ]


_FOAM = "0.17 0.17 0.2 1"
_STEEL = "0.72 0.73 0.75 1"
_INVISIBLE = "0.6 0.6 0.6 0"


# --------------------------------------------------------------------------- scene adapters
def _assembly_bulb(cfg, poses, task_dir) -> dict:
    """Bulb scene: ground + lab table + fixed socket + free bulb."""
    table, ground_z = _table_static(cfg)
    return {
        "ground_z": ground_z,
        "statics": [table] if table else [],
        "bodies": [
            {
                "name": "socket_0",
                "usd": Path(cfg.socket_usd),
                "pose": poses.get("socket_0"),
                "fixed": True,
            },
            {
                "name": "bulb_0",
                "usd": Path(cfg.bulb_usd),
                "pose": poses.get("bulb_0"),
                "fixed": False,
            },
        ],
    }


def _generic(
    cfg,
    poses,
    task_dir,
    kinematic: tuple = (),
    scale_map: dict | None = None,
    mass_map: dict | None = None,
    extra_statics: list | None = None,
    depth_scale: float = 1.0,
) -> dict:
    """Instance-driven fallback: ground + table + one body per frozen object.

    Each ``/rigid_object/<name>`` becomes a free body (or fixed when listed
    in `kinematic` — Isaac kinematic bodies), each zero-DOF
    ``/articulation/<name>`` a static body; the asset USD is the cfg's
    ``<base>_usd`` field. `scale_map`/`mass_map` carry the binding's spawn
    overrides (bread sizes, tool masses).
    """
    table, ground_z = _table_static(cfg, depth_scale)
    statics = ([table] if table else []) + list(extra_statics or [])
    bodies = []
    layout = _instance(task_dir)["start_state"]["layout"]
    n_joints = {
        entry.split("/")[2]: int(shape[1])
        for entry, shape in layout
        if entry.startswith("/articulation/") and entry.endswith("/joint_position")
    }
    item_usds = getattr(cfg, "item_usds", None) or {}
    for entry, shape in layout:
        kind, name = entry.split("/")[1], entry.split("/")[2]
        if not entry.endswith("/root_pose") or name == "robot":
            continue
        base = name.rstrip("_0123456789")
        # bread_l/bread_m/bread_s -> bread（仅剥单个字母后缀）
        stem = (
            base[:-2]
            if len(base) > 2 and base[-2] == "_" and base[-1].islower()
            else base
        )
        usd = (
            getattr(cfg, f"{name}_usd", "")
            or getattr(cfg, f"{base}_usd", "")
            or getattr(cfg, f"{stem}_usd", "")
            or item_usds.get(name)
            or item_usds.get(base)
            or item_usds.get(stem)
        )
        if not usd:
            raise SystemExit(f"generic adapter: no cfg field for {name} ({base}_usd)")
        if kind == "articulation" and n_joints.get(name, 0) != 0:
            raise SystemExit(
                f"generic adapter: {name} is an articulation with "
                f"{n_joints[name]} joints (hand adapter needed)"
            )
        fixed = kind == "articulation" or name in kinematic
        bodies.append(
            {
                "name": name,
                "usd": Path(usd),
                "pose": poses.get(name),
                "fixed": fixed,
                "scale": (scale_map or {}).get(name, 1.0),
                "mass": (mass_map or {}).get(name),
            }
        )
    return {"ground_z": ground_z, "statics": statics, "bodies": bodies}


# ----- pc assembly stands (foam holders the frozen instance does not list) -------
def _pc_gpu_stand(cfg) -> list[dict]:
    """pc_gpu card_stand: floor pad + two rails flanking the body slab."""
    wx, wy = cfg.workbench_pos
    cx, cy = cfg.card_init_xy
    y0, y1 = (-0.002, 0.0328)  # CARD_BODY_Y (pc_gpu_assembly.py)
    half_gap = 0.5 * (y1 - y0) + cfg.card_stand_gap
    rail_h, rail_t = 0.055, 0.008
    mid_y = wy + cy + 0.5 * (y0 + y1)
    z = cfg.surface_z
    return _stand_boxes(
        [
            (
                "card_stand_floor",
                (0.11, 0.09, cfg.card_init_z),
                (wx + cx, mid_y, z + 0.5 * cfg.card_init_z),
            ),
            (
                "card_stand_rail_pcb",
                (0.11, rail_t, rail_h),
                (
                    wx + cx,
                    mid_y - half_gap - 0.5 * rail_t,
                    z + cfg.card_init_z + 0.5 * rail_h,
                ),
            ),
            (
                "card_stand_rail_fan",
                (0.11, rail_t, rail_h),
                (
                    wx + cx,
                    mid_y + half_gap + 0.5 * rail_t,
                    z + cfg.card_init_z + 0.5 * rail_h,
                ),
            ),
        ],
        _FOAM,
    )


def _pc_ram_stands(cfg, stand_l: float = 0.145) -> list[dict]:
    """pc_ram ram_stand: per stick, floor pad + two rails (seated heading)."""
    wx, wy = cfg.workbench_pos
    x0, x1 = (-0.0037, 0.0036)  # STICK_BODY_X (pc_ram_assembly.py)
    half_gap = 0.5 * (x1 - x0) + cfg.ram_stand_gap
    rail_h, rail_t = 0.018, 0.008
    z = cfg.surface_z
    specs = []
    for k, (ix, iy) in enumerate(cfg.ram_init_xy):
        mid_x = wx + ix + 0.5 * (x0 + x1)
        specs += [
            (
                f"ram_stand_{k}_floor",
                (0.022, stand_l, cfg.ram_init_z),
                (mid_x, wy + iy, z + 0.5 * cfg.ram_init_z),
            ),
            (
                f"ram_stand_{k}_rail_a",
                (rail_t, stand_l, rail_h),
                (
                    mid_x - half_gap - 0.5 * rail_t,
                    wy + iy,
                    z + cfg.ram_init_z + 0.5 * rail_h,
                ),
            ),
            (
                f"ram_stand_{k}_rail_b",
                (rail_t, stand_l, rail_h),
                (
                    mid_x + half_gap + 0.5 * rail_t,
                    wy + iy,
                    z + cfg.ram_init_z + 0.5 * rail_h,
                ),
            ),
        ]
    return _stand_boxes(specs, _FOAM)


def _pc_gpu(cfg, poses, task_dir) -> dict:
    scene = _generic(
        cfg,
        poses,
        task_dir,
        kinematic=("case",),
        mass_map={"card": cfg.card_mass},
        extra_statics=_pc_gpu_stand(cfg) if cfg.card_stand else [],
    )
    return scene


def _pc_ram(cfg, poses, task_dir) -> dict:
    mass = getattr(cfg, "ram_mass", None)
    return _generic(
        cfg,
        poses,
        task_dir,
        kinematic=("case",),
        mass_map={f"ram_{k}": mass for k in range(len(cfg.ram_init_xy))},
        extra_statics=_pc_ram_stands(cfg) if cfg.ram_stand else [],
    )


def _pc_gpu_ram(cfg, poses, task_dir) -> dict:
    """pc_gpu_ram: card stand yawed 90 (lengthwise), ram stands seated heading."""
    wx, wy = cfg.workbench_pos
    cx, cy = cfg.card_init_xy
    y0, y1 = (-0.002, 0.0328)
    half_gap = 0.5 * (y1 - y0) + cfg.card_stand_gap
    rail_h, rail_t = 0.055, 0.008
    z = cfg.surface_z
    specs = []
    if cfg.card_stand:
        mid_x = wx + cx - 0.5 * (y0 + y1)  # card_init_quat yaw 90 branch
        specs += [
            (
                "card_stand_floor",
                (0.062, 0.11, cfg.card_init_z),
                (mid_x, wy + cy, z + 0.5 * cfg.card_init_z),
            ),
            (
                "card_stand_rail_pcb",
                (rail_t, 0.11, rail_h),
                (
                    mid_x - half_gap - 0.5 * rail_t,
                    wy + cy,
                    z + cfg.card_init_z + 0.5 * rail_h,
                ),
            ),
            (
                "card_stand_rail_fan",
                (rail_t, 0.11, rail_h),
                (
                    mid_x + half_gap + 0.5 * rail_t,
                    wy + cy,
                    z + cfg.card_init_z + 0.5 * rail_h,
                ),
            ),
        ]
    statics = _stand_boxes(specs, _FOAM)
    if cfg.ram_stand:
        statics += _pc_ram_stands(cfg, stand_l=0.130)  # pc_gpu_ram's shorter pads
    mass = getattr(cfg, "ram_mass", None)
    mass_map = {f"ram_{k}": mass for k in range(len(cfg.ram_init_xy))}
    mass_map["card"] = cfg.card_mass
    return _generic(
        cfg,
        poses,
        task_dir,
        kinematic=("case",),
        mass_map=mass_map,
        extra_statics=statics,
    )


def _pc_motherboard(cfg, poses, task_dir) -> dict:
    """pc_motherboard: case + staged bolts fixed (screw mechanic owns them)."""
    statics = []
    unknowns_note = []
    if cfg.key_stand:
        kx, ky = cfg.key_init_xy
        wx, wy = cfg.workbench_pos
        inner = 0.0072 + 2 * cfg.key_stand_gap
        wall_h, wall_t = 0.045, 0.006
        off = (inner + wall_t) / 2
        specs = [
            (
                "key_stand_n",
                (inner + 2 * wall_t, wall_t, wall_h),
                (wx + kx, wy + ky + off, cfg.surface_z + 0.5 * wall_h),
            ),
            (
                "key_stand_s",
                (inner + 2 * wall_t, wall_t, wall_h),
                (wx + kx, wy + ky - off, cfg.surface_z + 0.5 * wall_h),
            ),
            (
                "key_stand_e",
                (wall_t, inner, wall_h),
                (wx + kx + off, wy + ky, cfg.surface_z + 0.5 * wall_h),
            ),
            (
                "key_stand_w",
                (wall_t, inner, wall_h),
                (wx + kx - off, wy + ky, cfg.surface_z + 0.5 * wall_h),
            ),
        ]
        statics = _stand_boxes(specs, _FOAM)
    kinematic = ["case"]
    if cfg.screw_mechanic:
        kinematic += [f"bolt_{i}" for i in range(cfg.num_holes)]
        unknowns_note.append(
            "screw_mechanic: bolts are kinematic in Isaac (staged in holes); "
            "emitted fixed — the threading drive is controller-layer (P2)"
        )
    scene = _generic(
        cfg,
        poses,
        task_dir,
        kinematic=tuple(kinematic),
        mass_map={"key": cfg.key_mass},
        extra_statics=statics,
    )
    scene["unknowns"] = unknowns_note
    return scene


# ----- spatula: the pan/plate are concave scans — procedural bowl colliders -------
def _ring_boxes(
    r_in: float, r_out: float, z0: float, z1: float, n: int = 16
) -> list[dict]:
    """N box segments forming a ring wall (concave rim stand-in)."""
    r_mid = (r_in + r_out) / 2.0
    radial = r_out - r_in
    tangential = 2.0 * r_mid * math.tan(math.pi / n) + 0.001
    boxes = []
    for k in range(n):
        ang = 2.0 * math.pi * k / n
        boxes.append(
            {
                "size": (radial, tangential, z1 - z0),
                "pos": (r_mid * math.cos(ang), r_mid * math.sin(ang), (z0 + z1) / 2.0),
                "rot_z": math.degrees(ang),
                "rgba": _INVISIBLE,
            }
        )
    return boxes


def _disc_boxes(radius: float, height: float) -> list[dict]:
    """An octagonal disc as two rotated boxes (the microwave-port construction)."""
    return [
        {
            "size": (2 * radius, 2 * radius * math.tan(math.pi / 8), height),
            "pos": (0.0, 0.0, height / 2.0),
            "rot_z": rot,
            "rgba": _INVISIBLE,
        }
        for rot in (0.0, 45.0)
    ]


def _visual_only_asset(usd: Path) -> dict:
    """Asset with the authored colliders stripped (procedural ones replace them)."""
    asset = _collect_asset(usd)
    asset["colliders"] = []
    asset["primitives"] = []
    return asset


def _spatula(cfg, poses, task_dir) -> dict:
    """Spatula scene: fixed pan/plate with procedural bowl colliders.

    The pan/plate colliders in Isaac are EXACT concave trimeshes; a convex
    hull would fill the bowl and eject the bread frozen inside it. The cfg's
    measured constants rebuild floor + rim as primitives (recorded unknown).
    """
    table, ground_z = _table_static(cfg)
    statics = [table] if table else []
    bodies = []
    scale_map = {name: s for name, s in cfg.families}
    # pan: floor disc to the rim's inner radius + 16 rim segments
    pan_asset = _visual_only_asset(Path(cfg.pan_usd))
    pan_asset["box_geoms"] = _disc_boxes(
        cfg.pan_r_rim_in, cfg.pan_floor_top
    ) + _ring_boxes(cfg.pan_r_rim_in, cfg.pan_r_out, 0.0, cfg.pan_rim_top)
    bodies.append(
        {"name": "pan", "asset": pan_asset, "pose": poses.get("pan"), "fixed": True}
    )
    # plate: recess floor disc (the served zone) + rim segments
    plate_floor_r = cfg.served_xy_frac * cfg.plate_r
    plate_asset = _visual_only_asset(Path(cfg.plate_usd))
    plate_asset["box_geoms"] = _disc_boxes(
        plate_floor_r, cfg.plate_floor_top
    ) + _ring_boxes(plate_floor_r, cfg.plate_r, 0.0, cfg.plate_rim_top)
    bodies.append(
        {
            "name": "plate",
            "asset": plate_asset,
            "pose": poses.get("plate"),
            "fixed": True,
        }
    )
    for name, _s in cfg.families:
        bodies.append(
            {
                "name": name,
                "usd": Path(cfg.bread_usd),
                "pose": poses.get(name),
                "fixed": False,
                "scale": scale_map[name],
                "mass": cfg.bread_mass,
            }
        )
    bodies.append(
        {
            "name": "spatula",
            "usd": Path(cfg.spatula_usd),
            "pose": poses.get("spatula"),
            "fixed": False,
            "mass": cfg.spatula_mass,
        }
    )
    return {
        "ground_z": ground_z,
        "statics": statics,
        "bodies": bodies,
        "unknowns": [
            "pan/plate colliders: concave scan -> floor disc + 16-segment "
            "rim boxes from the cfg's measured constants (no concave mesh "
            "contact in MuJoCo)"
        ],
    }


# ----- tool_packing: the chest articulation (base + 4 prismatic drawers) ----------
def _tool_packing(cfg, poses, task_dir) -> dict:
    table, ground_z = _table_static(cfg, cfg.table_depth_scale)
    statics = [table] if table else []
    art = _collect_links(Path(cfg.toolbox_usd))
    base_name = cfg.box_body  # "chest_base"
    chest_pose = poses.get("toolbox")
    qpos = _instance_joint_pos(task_dir, "toolbox")
    joint_by_body1 = {j["body1"]: j for j in art["joints"]}
    base_pos, base_quat = (
        chest_pose if chest_pose else (np.zeros(3), np.array([1, 0, 0, 0]))
    )
    R = lu._quat_wxyz_to_mat(base_quat)
    bodies = [
        {
            "name": "toolbox",
            "asset": art["links"][base_name],
            "pose": (base_pos, base_quat),
            "fixed": True,
        }
    ]
    k = 0
    for link_name, link_asset in art["links"].items():
        if link_name == base_name:
            continue
        j = joint_by_body1.get(link_name)
        if j is None:
            raise SystemExit(f"tool_packing: link {link_name} has no joint")
        q = float(qpos[k]) if k < len(qpos) else 0.0
        k += 1
        axis = np.asarray(_AXIS_VEC[j["axis"]], dtype=np.float64)
        off = np.asarray(j["pos0"], dtype=np.float64) + axis * q
        bodies.append(
            {
                "name": link_name,
                "asset": link_asset,
                "pose": (base_pos + R @ off, base_quat),
                "fixed": False,
                "joint": {
                    "type": j["type"],
                    "axis": axis,
                    "range": (j["lo"], j["hi"]),
                    "damping": 2.0,  # Isaac ImplicitActuator drawers: damping 2
                    "frictionloss": 0.3,  # ... friction 0.3 (stay-where-put)
                },
            }
        )
    for name, _drawer, mass, scale, _zlift in cfg.manifest:
        bodies.append(
            {
                "name": name,
                "usd": Path(cfg.item_usds[name]),
                "pose": poses.get(name),
                "fixed": False,
                "scale": scale,
                "mass": mass,
            }
        )
    return {
        "ground_z": ground_z,
        "statics": statics,
        "bodies": bodies,
        "unknowns": [
            "chest drawers: slide joints with Isaac actuator damping/friction; "
            "self-collision pairs (carcass<->tray) rely on authored 1-2 mm gaps"
        ],
    }


# ----- coffee: 15 shell boxes + jointed cover/button + vessel cup + pod ------------
def _coffee(cfg, poses, task_dir) -> dict:
    c = cfg
    table, ground_z = _table_static(c, c.table_depth_scale)
    statics = [table] if table else []
    cx, cy = c.cm_pos
    z0 = c.surface_z
    x0, x1 = c.body_x
    chx, chy = c.chest_x, c.chest_y
    pkx, pky = c.pocket_off
    ph = c.pocket_half
    pw = 0.006
    pfz, pwz = c.pocket_floor_z, c.pocket_wall_top_z
    # the scene's `parts` dict verbatim (coffee_service.py assets()): the 15
    # invisible kinematic shell colliders around the measured machine geometry
    parts = {
        "tank": (
            (x1 - x0, 0.319 - 0.020, 0.342),
            (cx + (x0 + x1) / 2, cy + (0.020 + 0.319) / 2, z0 + 0.342 / 2),
        ),
        "spine": (
            (x1 - x0, 0.020 - chy[1], 0.386),
            (cx + (x0 + x1) / 2, cy + (chy[1] + 0.020) / 2, z0 + 0.386 / 2),
        ),
        "rail_w": (
            (chx[0] - x0, chy[1] - (-0.178), 0.386),
            (cx + (x0 + chx[0]) / 2, cy + (-0.178 + chy[1]) / 2, z0 + 0.386 / 2),
        ),
        "rail_e": (
            (x1 - chx[1], chy[1] - (-0.178), 0.386),
            (cx + (chx[1] + x1) / 2, cy + (-0.178 + chy[1]) / 2, z0 + 0.386 / 2),
        ),
        "nook_w": (
            (-0.068 - (-0.089), c.platform_y[1] - (-0.206), 0.30),
            (
                cx + (-0.089 + -0.068) / 2,
                cy + (-0.206 + c.platform_y[1]) / 2,
                z0 + 0.30 / 2,
            ),
        ),
        "nook_e": (
            (0.080 - 0.059, c.platform_y[1] - (-0.206), 0.30),
            (
                cx + (0.059 + 0.080) / 2,
                cy + (-0.206 + c.platform_y[1]) / 2,
                z0 + 0.30 / 2,
            ),
        ),
        "head": (
            (chx[1] - chx[0], c.head_y[1] - c.head_y[0], 0.386 - c.head_bot_z),
            (
                cx + (chx[0] + chx[1]) / 2,
                cy + (c.head_y[0] + c.head_y[1]) / 2,
                z0 + (c.head_bot_z + 0.386) / 2,
            ),
        ),
        "chest_floor": (
            (chx[1] - chx[0], chy[1] - (-0.178), c.pocket_floor_z - 0.010),
            (
                cx + (chx[0] + chx[1]) / 2,
                cy + (-0.178 + chy[1]) / 2,
                z0 + (c.pocket_floor_z - 0.010) / 2,
            ),
        ),
        "platform": (
            (
                c.platform_x[1] - c.platform_x[0],
                c.platform_y[1] - c.platform_y[0],
                c.platform_top_z,
            ),
            (
                cx + (c.platform_x[0] + c.platform_x[1]) / 2,
                cy + (c.platform_y[0] + c.platform_y[1]) / 2,
                z0 + c.platform_top_z / 2,
            ),
        ),
        "pocket_floor": (
            (2 * ph + 2 * pw, 2 * ph + 2 * pw, 0.006),
            (cx + pkx, cy + pky, z0 + pfz - 0.003),
        ),
        "pocket_n": (
            (2 * ph + 2 * pw, pw, pwz - pfz),
            (cx + pkx, cy + pky + ph + pw / 2, z0 + (pfz + pwz) / 2),
        ),
        "pocket_s": (
            (2 * ph + 2 * pw, pw, pwz - pfz),
            (cx + pkx, cy + pky - ph - pw / 2, z0 + (pfz + pwz) / 2),
        ),
        "pocket_w": (
            (pw, 2 * ph, pwz - pfz),
            (cx + pkx - ph - pw / 2, cy + pky, z0 + (pfz + pwz) / 2),
        ),
        "pocket_e": (
            (pw, 2 * ph, pwz - pfz),
            (cx + pkx + ph + pw / 2, cy + pky, z0 + (pfz + pwz) / 2),
        ),
    }
    # the frozen instance lists the cm_* bodies; their poses are authoritative
    # (cross-checked == the parts dict), the boxes carry the sizes
    bodies = []
    for name, (size, pos) in parts.items():
        frozen = poses.get(f"cm_{name}")
        bodies.append(
            {
                "name": f"cm_{name}",
                "asset": _asset_from_boxes(
                    [{"size": size, "pos": (0, 0, 0), "rgba": _INVISIBLE}]
                ),
                "pose": frozen if frozen else (np.asarray(pos), np.array([1, 0, 0, 0])),
                "fixed": True,
            }
        )
    # machine body visual (physics-stripped wrapper), static
    statics.append(
        {
            "name": "cm_visual",
            "usd": Path(c.cm_body_usd),
            "pos": (cx, cy, z0),
            "quat": (1, 0, 0, 0),
            "collide": False,
        }
    )
    # bay cover: prismatic slide along Y (south to open) + plate + grip ridge
    rc, rs = c.ridge_center, c.ridge_size
    cover_asset = _collect_asset(Path(c.cm_cover_usd))
    cover_boxes = _asset_from_boxes(
        [
            {
                "size": (
                    0.083,
                    c.cover_y[1] - c.cover_y[0],
                    c.cover_z[1] - c.cover_z[0],
                ),
                "pos": (
                    -0.0065,
                    (c.cover_y[0] + c.cover_y[1]) / 2,
                    (c.cover_z[0] + c.cover_z[1]) / 2,
                ),
                "rgba": _INVISIBLE,
            },
            {"size": rs, "pos": rc, "rgba": "0.18 0.18 0.2 1"},
        ],
        mass=0.30,
    )
    cover_asset["colliders"] = cover_boxes["colliders"]
    cover_asset["mass"] = 0.30
    cover_asset["com"] = cover_boxes["com"]
    cover_asset["inertia"] = cover_boxes["inertia"]
    bodies.append(
        {
            "name": "cover",
            "asset": cover_asset,
            "pose": poses.get("cover"),
            "fixed": False,
            "joint": {
                "type": "slide",
                "axis": (0, 1, 0),
                "range": (-c.cover_travel, 0.0),
                "damping": 0.05,
            },
        }
    )
    # START key: prismatic Z, presses DOWN, spring return (Isaac post_step
    # feeds gravity forward — the MJCF springref anchors the spring so the
    # rest pose is the top stop, same equilibrium)
    b = c.btn_off
    btn_asset = _collect_asset(Path(c.cm_btn_usd))
    btn_boxes = _asset_from_boxes(
        [
            {
                "size": (c.btn_size[0], c.btn_size[1], 0.005),
                "pos": (b[0], b[1], 0.3965),
                "rgba": _INVISIBLE,
            }
        ],
        mass=c.btn_mass,
    )
    btn_asset["colliders"] = btn_boxes["colliders"]
    btn_asset["mass"] = c.btn_mass
    btn_asset["com"] = btn_boxes["com"]
    btn_asset["inertia"] = btn_boxes["inertia"]
    bodies.append(
        {
            "name": "btn_start",
            "asset": btn_asset,
            "pose": poses.get("btn_start"),
            "fixed": False,
            "joint": {
                "type": "slide",
                "axis": (0, 0, 1),
                "range": (-c.btn_travel, c.btn_travel),
                "stiffness": c.btn_k,
                "damping": c.btn_c,
                "springref": c.btn_mass * 9.81 / c.btn_k,
            },
        }
    )
    # serving tray: kinematic dish (two rotated octagon boxes) + scan visual
    tray_asset = _collect_asset(Path(c.tray_usd))
    tray_boxes = _asset_from_boxes(
        [
            {
                "size": (
                    2 * c.tray_dish_r * math.cos(math.pi / 8),
                    2 * c.tray_dish_r * math.tan(math.pi / 8),
                    c.tray_h,
                ),
                "pos": (0.0, 0.0, c.tray_h / 2),
                "rot_z": 0.0,
                "rgba": _INVISIBLE,
            },
            {
                "size": (
                    2 * c.tray_dish_r * math.cos(math.pi / 8),
                    2 * c.tray_dish_r * math.tan(math.pi / 8),
                    c.tray_h,
                ),
                "pos": (0.0, 0.0, c.tray_h / 2),
                "rot_z": 45.0,
                "rgba": _INVISIBLE,
            },
        ]
    )
    tray_asset["colliders"] = tray_boxes["colliders"]
    bodies.append(
        {
            "name": "tray",
            "asset": tray_asset,
            "pose": poses.get("tray"),
            "fixed": True,
        }
    )
    # cup: octagonal vessel (bottom + 8 walls) + mug scan visual + liquid disc
    outer_r = c.cup_inner_r + c.cup_wall_t
    side = 2 * outer_r * math.cos(math.pi / 8)
    cup_boxes = [
        {
            "size": (side, 2 * outer_r * math.tan(math.pi / 8), c.cup_bot_t),
            "pos": (0.0, 0.0, -c.cup_h / 2 + c.cup_bot_t / 2),
            "rot_z": 0.0,
            "rgba": _INVISIBLE,
        },
        {
            "size": (side, 2 * outer_r * math.tan(math.pi / 8), c.cup_bot_t),
            "pos": (0.0, 0.0, -c.cup_h / 2 + c.cup_bot_t / 2),
            "rot_z": 45.0,
            "rgba": _INVISIBLE,
        },
    ]
    r_mid = c.cup_inner_r + c.cup_wall_t / 2
    seg_len = 2 * (c.cup_inner_r + c.cup_wall_t) * math.tan(math.pi / 8) + 0.002
    for k in range(c.n_segments):
        ang = 2 * math.pi * k / c.n_segments
        cup_boxes.append(
            {
                "size": (c.cup_wall_t, seg_len, c.cup_h),
                "pos": (r_mid * math.cos(ang), r_mid * math.sin(ang), 0.0),
                "rot_z": math.degrees(ang),
                "rgba": _INVISIBLE,
            }
        )
    cup_asset = _collect_asset(Path(c.cup_usd))
    for p in cup_asset["visuals"]:
        p["vertices"] = p["vertices"] + np.array([0.0, 0.0, -c.cup_h / 2])
    cup_boxes_asset = _asset_from_boxes(cup_boxes, mass=c.cup_mass)
    cup_asset["colliders"] = cup_boxes_asset["colliders"]
    cup_asset["mass"] = c.cup_mass
    cup_asset["com"] = cup_boxes_asset["com"]
    cup_asset["inertia"] = cup_boxes_asset["inertia"]
    # liquid disc (visual only, the scene flips its colour when filled)
    import trimesh

    liq_mesh = trimesh.creation.cylinder(radius=c.liquid_r, height=0.010, sections=16)
    liq = {
        "name": "liquid",
        "vertices": np.asarray(liq_mesh.vertices)
        + np.array([0.0, 0.0, -c.cup_h / 2 + c.liquid_z]),
        "triangles": np.asarray(liq_mesh.faces),
    }
    cup_asset["visuals"].append(liq)
    bodies.append(
        {
            "name": "cup",
            "asset": cup_asset,
            "pose": poses.get("cup"),
            "fixed": False,
        }
    )
    # pod: solid octagonal core + capsule visual
    core_w = 2 * c.pod_body_r * math.cos(math.pi / 8)
    pod_boxes = [
        {
            "size": (core_w, 2 * c.pod_body_r * math.tan(math.pi / 8), c.pod_h),
            "pos": (0, 0, 0),
            "rot_z": 0.0,
            "rgba": _INVISIBLE,
        },
        {
            "size": (core_w, 2 * c.pod_body_r * math.tan(math.pi / 8), c.pod_h),
            "pos": (0, 0, 0),
            "rot_z": 45.0,
            "rgba": _INVISIBLE,
        },
    ]
    pod_asset = _collect_asset(Path(c.pod_usd))
    for p in pod_asset["visuals"]:
        p["vertices"] = p["vertices"] + np.array([0.0, 0.0, -c.pod_h / 2])
    pod_boxes_asset = _asset_from_boxes(pod_boxes, mass=c.pod_mass)
    pod_asset["colliders"] = pod_boxes_asset["colliders"]
    pod_asset["mass"] = c.pod_mass
    pod_asset["com"] = pod_boxes_asset["com"]
    pod_asset["inertia"] = pod_boxes_asset["inertia"]
    bodies.append(
        {
            "name": "pod",
            "asset": pod_asset,
            "pose": poses.get("pod"),
            "fixed": False,
        }
    )
    return {
        "ground_z": ground_z,
        "statics": statics,
        "bodies": bodies,
        "unknowns": [
            "cover/btn_start: prismatic joints to the static tank emitted as "
            "worldbody slide joints (equivalent while the tank is fixed); "
            "btn spring via stiffness+springref (Isaac feeds gravity forward)",
            "cup/pod colliders: procedural octagonal vessel/core per the "
            "scene's spawner (scan meshes are visual-only)",
        ],
    }


# ----- cutting: island + board + knife rest + welded piece chain -------------------
def _cutting(cfg, poses, task_dir) -> dict:
    c = cfg
    # SliceFoodScene.ASSETS = the cutting suite assets dir (mirror root)
    suite_assets = (
        Path(os.environ["COSIGEN_ASSET_DIR"]).resolve()
        / "robobench/suites/cutting/assets"
    )
    food_dir = suite_assets / c.food
    knife_usd = suite_assets / "knife22r" / "piece_0.usd"
    island_z = 0.429  # kitchen_island.usd origin height (scene assets())
    statics = [
        {
            "name": "island",
            "usd": suite_assets / "kitchen_island.usd",
            "pos": (0.0, 0.0, island_z),
            "quat": (1, 0, 0, 0),
        },
        {
            "name": "board_visual",
            "usd": suite_assets / "chopping_board.usd",
            "pos": (-0.12, 0.13, c.island_top),
            "quat": (1, 0, 0, 0),
            "scale": 0.01,
        },
    ]
    if c.arm_stand is not None:
        statics.append(
            {
                "name": "arm_stand",
                "usd": suite_assets / "kitchen_island.usd",
                "pos": (c.arm_stand[0], c.arm_stand[1], island_z),
                "quat": (1, 0, 0, 0),
                "scale": (c.arm_stand_size[0] / 1.15, c.arm_stand_size[1] / 0.761, 1.0),
            }
        )
    # knife rest: two notch blocks (floor pad + two rails), from the levelled
    # edge layout (slice_food.py _rest_layout, anchored on the frozen knife)
    knife_pose = poses.get("knife")
    edge = _knife_edge_samples(knife_usd)
    R = lu._quat_wxyz_to_mat(c.knife_rot)
    offs = []
    for x in c.rest_notch_x:
        p = min(edge, key=lambda q: abs(q[0] - x))
        offs.append(R @ np.asarray(p))
    floor_z = c.island_top + c.rest_floor_h
    root_xy = (
        np.asarray(knife_pose[0][:2])
        if knife_pose
        else np.asarray(
            [c.knife_present[0] - offs[0][0], c.knife_present[1] - offs[0][1]]
        )
    )
    half_gap = 0.0021 + c.rest_gap
    bx, by = c.rest_block
    rail_w = (bx - 2 * half_gap) / 2
    specs = []
    for i, o in enumerate(offs):
        nx, ny = root_xy[0] + o[0], root_xy[1] + o[1]
        specs.append(
            (
                f"rest_floor_{i}",
                (bx, by, c.rest_floor_h),
                (nx, ny, c.island_top + c.rest_floor_h / 2),
            )
        )
        for side, sgn in (("L", -1.0), ("R", 1.0)):
            specs.append(
                (
                    f"rest_rail_{i}{side}",
                    (rail_w, by, c.rest_rail_h),
                    (
                        nx + sgn * (half_gap + rail_w / 2),
                        ny,
                        floor_z + c.rest_rail_h / 2,
                    ),
                )
            )
    statics += _stand_boxes(specs, _STEEL)
    bodies = [
        {
            "name": "board",
            "asset": _asset_from_boxes(
                [{"size": c.board_size, "pos": (0, 0, 0), "rgba": _INVISIBLE}]
            ),
            "pose": poses.get("board"),
            "fixed": True,
        },
        {
            "name": "knife",
            "usd": knife_usd,
            "pose": knife_pose,
            "fixed": False,
            "mass": c.knife_mass,
        },
    ]
    manifest = json.loads((food_dir / "manifest.json").read_text(encoding="utf-8"))
    for k, meta in enumerate(manifest["pieces"]):
        if meta is None:
            continue
        name = f"piece_{k}"
        if name not in poses:
            continue
        asset = _collect_asset(food_dir / f"piece_{k}.usd")
        volume = sum(lu._hull_volume(p["vertices"]) for p in asset["colliders"])
        bodies.append(
            {
                "name": name,
                "asset": asset,
                "pose": poses.get(name),
                "fixed": False,
                "mass": c.piece_density * volume,
            }
        )
    return {
        "ground_z": 0.0,
        "statics": statics,
        "bodies": bodies,
        "unknowns": [
            "piece welds (pre-authored FixedJoints, released by the cut gate) "
            "not emitted — pieces rest as independent bodies; the weld/cut "
            "mechanic is judge-layer (P2)"
        ],
    }


def _knife_edge_samples(knife_usd: Path) -> list[tuple[float, float, float]]:
    """THE REAL CUTTING EDGE in the knife frame (slice_food.py knife_edge)."""
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(knife_usd))
    pts = [
        tuple(p)
        for p in UsdGeom.Mesh(stage.GetPrimAtPath("/Piece/Collision"))
        .GetPointsAttr()
        .Get()
    ]
    samples = []
    for i in range(21):
        x = 0.01 * i
        ys = [p[1] for p in pts if abs(p[0] - x) < 0.008]
        if ys:
            samples.append((x, min(ys), 0.0))
    return samples


_ADAPTERS = {
    "assembly.bulb.franka.osc": _assembly_bulb,
    "assembly.nut_thread.franka.osc": lambda cfg, poses, td: _generic(
        cfg, poses, td, mass_map={"nut_0": cfg.nut_mass}
    ),
    "assembly.pc_gpu.franka.osc": _pc_gpu,
    "assembly.pc_gpu_ram.franka.osc": _pc_gpu_ram,
    "assembly.pc_ram.franka.osc": _pc_ram,
    "assembly.pc_motherboard.franka.osc": _pc_motherboard,
    "packing.pen_holder.franka.osc": lambda cfg, poses, td: _generic(
        cfg, poses, td, depth_scale=cfg.table_depth_scale
    ),
    "packing.tool_packing.franka.osc": _tool_packing,
    "puzzle.spatula.franka.osc": _spatula,
    "puzzle.coffee.franka.osc": _coffee,
    "cutting.slice.franka.osc": _cutting,
    "cutting.dice.franka.osc": _cutting,
}


# --------------------------------------------------------------------------- build
def build_task(name: str, record: dict) -> dict:
    """Build one task's world MJCF + meta from its KB record."""
    task_dir = TASKS / f"{name}-standard"
    es = record["embodiedswe"]
    _ensure_text_layers()
    cfg = _binding_cfg(
        record["family"], es["grader"]["scene_module"], es["grader"]["scene_class"]
    )
    poses = _instance_poses(task_dir)
    adapter = _ADAPTERS.get(record["family"], _generic)
    scene = adapter(cfg, poses, task_dir)

    asset_dir = OUT_ASSETS / name
    if asset_dir.is_dir():
        shutil.rmtree(asset_dir)  # regenerated wholesale; drops stale meshes
    asset_dir.mkdir(parents=True, exist_ok=True)
    OUT_WORLDS.mkdir(parents=True, exist_ok=True)
    mesh_files: dict[str, str] = {}
    unknowns: list[str] = list(scene.get("unknowns", []))

    mj = ET.Element("mujoco", model=name.replace("-", "_"))
    ET.SubElement(
        mj,
        "compiler",
        angle="radian",
        meshdir=f"../assets/{name}/",
        balanceinertia="true",
    )
    ET.SubElement(
        mj,
        "option",
        gravity="0 0 -9.81",
        timestep=f"{es['control']['physics_dt']:.10g}",
    )
    ET.SubElement(mj, "size", njmax="2000", nconmax="4000")
    asset_el = ET.SubElement(mj, "asset")
    worldbody = ET.SubElement(mj, "worldbody")
    g = ET.SubElement(worldbody, "geom")
    g.set("name", "ground")
    g.set("type", "plane")
    g.set("pos", f"0 0 {scene['ground_z']:.8g}")
    g.set("size", "10 10 0.1")
    g.set("rgba", "0.8 0.8 0.8 1")

    for st in scene["statics"]:
        _emit_static(worldbody, st, asset_dir, mesh_files, unknowns)

    body_meta: dict[str, dict] = {}
    for b in scene["bodies"]:
        body_meta[b["name"]] = _emit_body(worldbody, b, asset_dir, mesh_files, unknowns)

    for fn in sorted(mesh_files):
        ET.SubElement(asset_el, "mesh", name=fn, file=fn)

    xml_path = OUT_WORLDS / f"{name}.xml"
    xml_path.write_text(
        '<?xml version="1.0" encoding="utf-8"?>\n'
        + ET.tostring(mj, encoding="unicode")
        + "\n",
        encoding="utf-8",
    )
    meta = {
        "task": name,
        "family": record["family"],
        "bodies": body_meta,
        "unknowns": unknowns,
    }
    meta_path = OUT_WORLDS / f"{name}.meta.json"
    meta_path.write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    return {"xml": str(xml_path), "meta": str(meta_path), "unknowns": unknowns}


def main() -> int:
    """Build all resolved tasks (or one with ``--task``)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", help="build one task (default: all resolved)")
    args = ap.parse_args()
    import yaml

    kb = yaml.safe_load(KB_PATH.read_text(encoding="utf-8"))
    names = [args.task] if args.task else sorted(kb["tasks"])
    for name in names:
        record = kb["tasks"][name]
        try:
            out = build_task(name, record)
        except SystemExit as exc:
            print(f"[skip] {name}: {exc}")
            continue
        print(f"[world] {name}: {len(out['unknowns'])} unknowns")
        for u in out["unknowns"]:
            print(f"    - {u}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
