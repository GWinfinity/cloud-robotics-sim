#!/usr/bin/env python3
"""Build the LabUtopia EFE MJCF worlds from the extracted stage scene.

Input:  ``scene.json`` + ``meshes/`` from ``tools/labutopia_usd.py`` (.usdvenv).
Output: ``assets/labutopia/worlds/labutopia-<stage>.xml`` + ``.meta.json`` +
        collision meshes under ``assets/labutopia/assets/<stage>/``.

Runs in the PROJECT venv (coacd + trimesh + numpy; no usd-core, no Genesis).

Structure (see .efe_stage/labutopia_notes.md):
* statics (table, ground, plats, booth) -> worldbody geoms (convex hulls;
  GroundPlane -> a plane geom)
* free rigid bodies (beakers, bottles, cylinder) -> bodies with a freejoint,
  collision = coacd convex pieces of the visual mesh (PhysX authors
  ``convexDecomposition`` on them; a single hull would seal a beaker's mouth)
* mechanisms (DryingBox doors/buttons, MuffleFurnace door) -> the anchored
  frame part becomes static, each moving part a child body with a hinge/slide
  joint; joint anchor/axis are computed in world metres from the USD joint
  frames (recorded in scene.json), limits shifted so qpos=0 is the authored
  pose (USD limits are relative to the joint's zero, not the authored pose)
* cabinets (Cabinet_01/02) -> the Sektion subtree grafted at the Cabinet
  prim's world pose (2 revolute doors + 2 prismatic drawers)

Masses come from scene.json (authored > density x hull volume > Isaac default
1000 kg/m3); a floor of MIN_MASS keeps near-zero authored densities solvable
(recorded in meta.unknowns).
"""

from __future__ import annotations

from efe_import.paths import discover_repo_root

import argparse
import json
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

ROOT = discover_repo_root()
SCENE_DIR = ROOT / ".efe_stage/labutopia_scene"  # default; --scene overrides
OUT_DIR = ROOT / "assets/labutopia/worlds"
ASSET_DIR = ROOT / "assets/labutopia/assets"
MIN_MASS = 1e-4
MIN_INERTIA = 1e-8
COACD_THRESHOLD = 0.05
COACD_MAX_HULLS = 12
DECIMATE_FACES = 4000


# --------------------------------------------------------------------------- small math
def _quat_wxyz_to_mat(q) -> np.ndarray:
    w, x, y, z = (float(v) for v in q)
    n = math.sqrt(w * w + x * x + y * y + z * z) or 1.0
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def _mat_to_quat_wxyz(R) -> np.ndarray:
    m = np.asarray(R, dtype=np.float64)
    t = np.trace(m)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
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
    return -q if q[0] < 0 else q


def _xf(pos, quat_wxyz) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = _quat_wxyz_to_mat(quat_wxyz)
    T[:3, 3] = pos
    return T


# --------------------------------------------------------------------------- collision
def _load_stl(path: Path) -> tuple[np.ndarray, np.ndarray]:
    import trimesh

    m = trimesh.load(str(path), force="mesh", process=False)
    return np.asarray(m.vertices, dtype=np.float64), np.asarray(m.faces, dtype=np.int64)


def _flat_box(v: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """(centre, half-size) of a thin box for a (near-)coplanar vertex set.

    Flat panels have ~zero mesh volume, which MuJoCo/Genesis rejects when the
    mesh asset is compiled ("mesh volume is too small"); a thin box geom is
    the stand-in (MuJoCo's own suggestion is a shell/box primitive).
    """
    lo, hi = v.min(axis=0), v.max(axis=0)
    ext = hi - lo
    if float(ext.min()) >= 1e-3:
        return None
    return (lo + hi) / 2.0, np.maximum(ext, 2e-3) / 2.0


def _convex_pieces(
    verts: np.ndarray,
    faces: np.ndarray,
    name: str,
    out_dir: Path,
    decompose: bool,
    unknowns: list[str],
) -> list[str]:
    """Collision mesh files for one body: coacd hulls (decompose=True) or one
    convex hull. Returns file names relative to the asset dir. Cached: existing
    output files are reused (coacd is the slow step of the build).
    """
    import trimesh

    out_dir.mkdir(parents=True, exist_ok=True)
    cached = sorted(out_dir.glob(f"{name}__col*.stl"))
    if cached:
        return [p.name for p in cached]
    import time

    t0 = time.time()
    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    if len(mesh.faces) > DECIMATE_FACES:
        try:
            mesh = mesh.simplify_quadric_decimation(face_count=DECIMATE_FACES)
        except Exception as exc:  # noqa: BLE001
            unknowns.append(f"{name}: decimation failed ({exc}); using raw mesh")
    pieces: list[np.ndarray] = []
    if decompose:
        try:
            import coacd

            # STL 逐面存顶点（3408 面 = 10224 重复顶点）且非水密，直接喂
            # coacd 会让凸性分解爆炸；先合并重复顶点。
            clean = trimesh.Trimesh(
                vertices=mesh.vertices, faces=mesh.faces, process=True
            )
            cm = coacd.Mesh(clean.vertices, clean.faces)
            parts = coacd.run_coacd(
                cm,
                threshold=COACD_THRESHOLD,
                max_convex_hull=COACD_MAX_HULLS,
                # 默认 preprocess_resolution=50 会把薄壁玻璃器皿重网格化成
                # 14 万三角形（MCTS 直接跑死）；25 对抓取级碰撞足够。
                preprocess_resolution=25,
            )
            pieces = [np.asarray(p[0], dtype=np.float64) for p in parts]
        except Exception as exc:  # noqa: BLE001
            unknowns.append(f"{name}: coacd failed ({exc}); single hull")
            pieces = []
    if not pieces:
        hull = mesh.convex_hull
        pieces = [np.asarray(hull.vertices, dtype=np.float64)]
    print(
        f"    [convex] {name}: {len(mesh.faces)}f -> {len(pieces)} hull(s) "
        f"in {time.time() - t0:.1f}s",
        flush=True,
    )
    files = []
    for i, pv in enumerate(pieces):
        fn = f"{name}__col{i}.stl"
        lo, hi = pv.min(axis=0), pv.max(axis=0)
        ext = hi - lo
        if float(ext.min()) < 1e-3:
            # 共面顶点（平板件）算不出凸包：用薄盒近似碰撞
            box = trimesh.creation.box(
                extents=np.maximum(ext, 2e-3),
                transform=trimesh.transformations.translation_matrix((lo + hi) / 2.0),
            )
            hull_v, hull_f = np.asarray(box.vertices), np.asarray(box.faces)
        else:
            hull = trimesh.Trimesh(vertices=pv, process=True).convex_hull
            hull_v, hull_f = np.asarray(hull.vertices), np.asarray(hull.faces)
        trimesh.Trimesh(vertices=hull_v, faces=hull_f, process=False).export(
            str(out_dir / fn)
        )
        files.append(fn)
    return files


# --------------------------------------------------------------------------- MJCF emission
#: 视觉专用静态件（环境外壳）：lab_015 是整栋实验楼外壳（698 网格），凸包化
#: 后会把工作区填成实心、挤压机械臂；桌面任务只需要 table/GroundPlane 碰撞。
_VISUAL_ONLY_STATICS = {"/World/lab_015"}


class WorldBuilder:
    """scene.json -> one family's MJCF world + meta (bodies/judge bboxes)."""

    def __init__(self, scene: dict, scene_dir: Path, stage_name: str):
        self.scene = scene
        self.scene_dir = scene_dir
        self.stage_name = stage_name
        self.unknowns: list[str] = []
        self.mesh_files: dict[str, str] = (
            {}
        )  # asset name -> file (relative to asset dir)
        self.bodies_by_path = {b["path"]: b for b in scene["bodies"]}
        self.bboxes: dict[str, dict] = (
            {}
        )  # body path -> body-frame bbox (judge centre/size)
        self.static_bboxes: dict[str, dict] = {}  # static path -> world-frame bbox

    # -- helpers
    def _register_mesh(
        self, fn: str, verts: np.ndarray, faces: np.ndarray, asset_dir: Path
    ) -> str:
        import trimesh

        asset_dir.mkdir(parents=True, exist_ok=True)
        trimesh.Trimesh(vertices=verts, faces=faces, process=False).export(
            str(asset_dir / fn)
        )
        self.mesh_files[fn] = fn
        return fn

    def _visual_meshes(self, body: dict) -> list[tuple[str, np.ndarray, np.ndarray]]:
        out = []
        for fn in body["meshes"]:
            v, f = _load_stl(self.scene_dir / "meshes" / fn)
            out.append((fn, v, f))
        return out

    def _host_meshes(self, body: dict) -> list[tuple[str, np.ndarray, np.ndarray]]:
        """The body's own meshes plus its merged partners' (fixed-joint
        bodies), re-expressed in the body's frame.
        """
        out = [(fn, v, f) for fn, v, f in self._visual_meshes(body)]
        R_h = _quat_wxyz_to_mat(body["world_quat_wxyz"])
        t_h = np.asarray(body["world_pos"])
        for path, host in getattr(self, "_merged", {}).items():
            if host != body["path"]:
                continue
            partner = self.bodies_by_path[path]
            R_m = _quat_wxyz_to_mat(partner["world_quat_wxyz"])
            t_m = np.asarray(partner["world_pos"])
            R = R_h.T @ R_m
            t = R_h.T @ (t_m - t_h)
            for fn, v, f in self._visual_meshes(partner):
                out.append((fn, (R @ v.T).T + t, f))
        return out

    def _inertial(self, body: dict) -> ET.Element:
        mass = max(float(body["mass"]), MIN_MASS)
        if mass != float(body["mass"]):
            self.unknowns.append(
                f"{body['path']}: mass {body['mass']:.2e} kg clamped to {MIN_MASS}"
            )
        i = np.asarray(body["inertia_body"], dtype=np.float64)
        scale = mass / max(float(body["mass"]), 1e-12)
        i = np.maximum(np.diag(i) * scale, MIN_INERTIA)
        # triangle inequality (MuJoCo: A + B >= C for every permutation):
        # clamp the largest axis to the sum of the other two (balanceinertia's fix)
        for _ in range(3):
            order = np.argsort(i)
            if i[order[2]] <= i[order[0]] + i[order[1]]:
                break
            i[order[2]] = (i[order[0]] + i[order[1]]) * (1.0 - 1e-9)
        com = np.asarray(body["com_body"], dtype=np.float64)
        el = ET.Element("inertial")
        el.set("pos", " ".join(f"{v:.8g}" for v in com))
        el.set("mass", f"{mass:.8g}")
        el.set("diaginertia", " ".join(f"{v:.8g}" for v in i))
        return el

    def _geom_meshes(
        self,
        parent: ET.Element,
        body: dict,
        asset_dir: Path,
        prefix: str,
        collision: str,
        rgba: str = "0.7 0.7 0.7 1",
    ) -> None:
        """Visual geoms (the raw meshes, no collision) + collision geoms."""
        visuals = self._host_meshes(body)
        all_v = (
            np.concatenate([v for _, v, _ in visuals]) if visuals else np.zeros((0, 3))
        )
        all_f: list[np.ndarray] = []
        cursor = 0
        for _, v, f in visuals:
            all_f.append(f + cursor)
            cursor += len(v)
        faces = np.concatenate(all_f) if all_f else np.zeros((0, 3), dtype=np.int64)
        if len(all_v):
            lo, hi = all_v.min(axis=0), all_v.max(axis=0)
            self.bboxes[body["path"]] = {
                "centre_local": ((lo + hi) / 2.0).tolist(),
                "size_local": (hi - lo).tolist(),
            }
        for i, (fn, v, f) in enumerate(visuals):
            flat = _flat_box(v)
            if flat is not None:
                centre, half = flat
                g = ET.SubElement(parent, "geom")
                g.set("name", f"{prefix}_vis{i}")
                g.set("type", "box")
                g.set("pos", " ".join(f"{x:.8g}" for x in centre))
                g.set("size", " ".join(f"{x:.8g}" for x in half))
                g.set("contype", "0")
                g.set("conaffinity", "0")
                g.set("rgba", rgba)
                continue
            asset = self._register_mesh(f"{prefix}__vis{i}.stl", v, f, asset_dir)
            g = ET.SubElement(parent, "geom")
            g.set("name", f"{prefix}_vis{i}")
            g.set("type", "mesh")
            g.set("mesh", asset)
            g.set("contype", "0")
            g.set("conaffinity", "0")
            g.set("rgba", rgba)
        if collision == "none" or not len(all_v):
            return
        if body.get("collision_meshes"):
            # authored collision pieces (Sektion's collisions file) — use as-is
            for i, fn in enumerate(body["collision_meshes"]):
                v, f = _load_stl(self.scene_dir / "meshes" / fn)
                flat = _flat_box(v)
                if flat is not None:
                    centre, half = flat
                    g = ET.SubElement(parent, "geom")
                    g.set("name", f"{prefix}_col{i}")
                    g.set("type", "box")
                    g.set("pos", " ".join(f"{x:.8g}" for x in centre))
                    g.set("size", " ".join(f"{x:.8g}" for x in half))
                    g.set("rgba", rgba)
                    continue
                asset = self._register_mesh(
                    f"{prefix}__authcol{i}.stl", v, f, asset_dir
                )
                g = ET.SubElement(parent, "geom")
                g.set("name", f"{prefix}_col{i}")
                g.set("type", "mesh")
                g.set("mesh", asset)
                g.set("rgba", rgba)
            return
        col_files = _convex_pieces(
            all_v,
            faces,
            prefix,
            asset_dir,
            decompose=(collision == "coacd"),
            unknowns=self.unknowns,
        )
        for i, fn in enumerate(col_files):
            self.mesh_files[fn] = fn
            g = ET.SubElement(parent, "geom")
            g.set("name", f"{prefix}_col{i}")
            g.set("type", "mesh")
            g.set("mesh", fn)
            g.set("rgba", rgba)

    # -- structure
    def build(self, mjcf_path: Path, asset_dir: Path) -> dict:
        scene = self.scene
        mj = ET.Element("mujoco", model=f"labutopia_{self.stage_name}")
        import os

        meshdir = os.path.relpath(asset_dir, mjcf_path.parent).replace("\\", "/") + "/"
        ET.SubElement(mj, "compiler", angle="radian", meshdir=meshdir)
        ET.SubElement(
            mj, "option", gravity="0 0 -9.81", timestep="0.016666666666666666"
        )
        size = ET.SubElement(mj, "size")
        size.set("njmax", "2000")
        size.set("nconmax", "4000")
        worldbody = ET.SubElement(mj, "worldbody")

        # joint graph: which bodies are anchored (static) vs moving
        anchored, moving, merged = self._classify()
        self._merged = merged

        # statics
        for st in scene["statics"]:
            self._emit_static(worldbody, st, asset_dir)

        # bodies
        emitted: dict[str, str] = {}  # scene path -> mjcf body name
        for body in scene["bodies"]:
            path = body["path"]
            if path in anchored:
                self._emit_static_body(worldbody, body, asset_dir)
                emitted[path] = f"static::{path}"
            elif path in moving or path in merged:
                continue  # emitted by its joint / host below
            else:
                self._emit_free_body(worldbody, body, asset_dir)
                emitted[path] = body["name"]
        # mechanisms: moving parts with their joints
        for j in scene["joints"]:
            child_path = self._joint_child(j, anchored)
            if child_path is None:
                continue
            body = self.bodies_by_path[child_path]
            self._emit_jointed_body(worldbody, body, j, anchored, asset_dir)
            emitted[child_path] = body["name"]
        # cabinets
        for cab in scene["cabinets"]:
            self._emit_cabinet(worldbody, cab, asset_dir)
        # mesh asset declarations (every geom references its file by name)
        asset_el = ET.Element("asset")
        for fn in sorted(set(self.mesh_files)):
            ET.SubElement(asset_el, "mesh", name=fn, file=fn)
        mj.insert(list(mj).index(worldbody), asset_el)
        # judge reads: per body path, the bbox centre/extent in the HOST body
        # frame (merged bodies' meshes live in the host's MJCF body)
        judge_bboxes: dict[str, dict] = {}
        for path, bb in self.bboxes.items():
            host_path = merged.get(path, path)
            host = self.bodies_by_path.get(host_path)
            centre = np.asarray(bb["centre_local"], dtype=np.float64)
            if host is not None:
                if host_path != path:
                    me = self.bodies_by_path[path]
                    R_h = _quat_wxyz_to_mat(host["world_quat_wxyz"])
                    t_h = np.asarray(host["world_pos"])
                    R_m = _quat_wxyz_to_mat(me["world_quat_wxyz"])
                    t_m = np.asarray(me["world_pos"])
                    centre = R_h.T @ (R_m @ centre + t_m - t_h)
                judge_bboxes[path] = {
                    "host": host["name"],
                    "centre_host": centre.tolist(),
                    "size_local": bb["size_local"],
                }
        # merged bodies have no MJCF body of their own; expose their own-mesh
        # bbox in the host frame so judge paths (…/handle/mesh) still resolve.
        for body in scene["bodies"]:
            path = body["path"]
            if path not in merged or path in judge_bboxes:
                continue
            host = self.bodies_by_path.get(merged[path])
            if host is None:
                continue
            own = self._visual_meshes(body)
            if own:
                all_v = np.concatenate([v for _, v, _ in own])
                lo, hi = all_v.min(axis=0), all_v.max(axis=0)
                centre_m, size = (lo + hi) / 2.0, (hi - lo).tolist()
            else:
                centre_m, size = np.zeros(3), [0.0, 0.0, 0.0]
            R_h = _quat_wxyz_to_mat(host["world_quat_wxyz"])
            t_h = np.asarray(host["world_pos"])
            R_m = _quat_wxyz_to_mat(body["world_quat_wxyz"])
            t_m = np.asarray(body["world_pos"])
            centre = R_h.T @ (R_m @ centre_m + t_m - t_h)
            judge_bboxes[path] = {
                "host": host["name"],
                "centre_host": centre.tolist(),
                "size_local": size,
            }
        # cabinet bodies: the same, in cabinet-frame poses
        cabinet_body_map: dict[str, str] = {}
        for cab in scene["cabinets"]:
            cbodies = {b["path"]: b for b in cab["bodies"]}
            cmerged = _classify_cabinet(cab)[2]
            for b in cab["bodies"]:
                cabinet_body_map[_efe_of(cab, b["path"])] = b["name"]
            for path, bb in self.bboxes.items():
                if not path.startswith(cab["graft_path"].rstrip("/") + "/"):
                    continue
                sektion_path = "/cabinet" + path[len(cab["graft_path"].rstrip("/")) :]
                host_sektion = cmerged.get(sektion_path, sektion_path)
                host = cbodies.get(host_sektion)
                if host is None:
                    continue
                centre = np.asarray(bb["centre_local"], dtype=np.float64)
                if host_sektion != sektion_path:
                    me = cbodies[sektion_path]
                    R_h = _quat_wxyz_to_mat(host["cabinet_quat_wxyz"])
                    t_h = np.asarray(host["cabinet_pos"])
                    R_m = _quat_wxyz_to_mat(me["cabinet_quat_wxyz"])
                    t_m = np.asarray(me["cabinet_pos"])
                    centre = R_h.T @ (R_m @ centre + t_m - t_h)
                judge_bboxes[path] = {
                    "host": host["name"],
                    "centre_host": centre.tolist(),
                    "size_local": bb["size_local"],
                }
            # cabinet links merged into a host (handles, nobs): own-mesh bbox
            # in the host frame, so judge handle paths resolve.
            for b in cab["bodies"]:
                efe_path = _efe_of(cab, b["path"])
                if efe_path in judge_bboxes:
                    continue
                host_sektion = cmerged.get(b["path"], b["path"])
                host = cbodies.get(host_sektion)
                if host is None:
                    continue
                own = [_load_stl(self.scene_dir / "meshes" / fn) for fn in b["meshes"]]
                if own:
                    all_v = np.concatenate([v for v, _ in own])
                    lo, hi = all_v.min(axis=0), all_v.max(axis=0)
                    centre_m, size = (lo + hi) / 2.0, (hi - lo).tolist()
                else:
                    centre_m, size = np.zeros(3), [0.0, 0.0, 0.0]
                R_h = _quat_wxyz_to_mat(host["cabinet_quat_wxyz"])
                t_h = np.asarray(host["cabinet_pos"])
                R_m = _quat_wxyz_to_mat(b["cabinet_quat_wxyz"])
                t_m = np.asarray(b["cabinet_pos"])
                centre = R_h.T @ (R_m @ centre_m + t_m - t_h)
                judge_bboxes[efe_path] = {
                    "host": host["name"],
                    "centre_host": centre.tolist(),
                    "size_local": size,
                }
        meta = {
            "stage": scene["stage"],
            "bodies": {
                **{b["path"]: b["name"] for b in scene["bodies"]},
                **cabinet_body_map,
            },
            "bboxes": self.bboxes,
            "judge_bboxes": judge_bboxes,
            "static_bboxes": self.static_bboxes,
            "anchored_static": sorted(anchored),
            "merged_into": {k: v for k, v in merged.items()},
            "joints": [j["path"] for j in scene["joints"]],
            "cabinets": [c["graft_path"] for c in scene["cabinets"]],
            "unknowns": self.unknowns,
        }
        mjcf_path.parent.mkdir(parents=True, exist_ok=True)
        ET.ElementTree(mj).write(str(mjcf_path), encoding="utf-8", xml_declaration=True)
        return meta

    def _classify(self) -> tuple[set, set, dict]:
        """anchored: body paths fixed to the world (a fixed joint to a non-body
        prim, or a fixed joint chain to an anchored body). moving: bodies held
        by a non-fixed joint. merged: bodies fixed to a moving/anchored body —
        their meshes join the host's MJCF body (MJCF has no fixed joints).
        Returns (anchored, moving, merged_into).
        """
        anchored: set = set()
        moving: set = set()
        merged: dict[str, str] = {}
        rigid = set(self.bodies_by_path)
        fixed_pairs = []  # (a, b) rigid-rigid fixed joints
        changed = True
        while changed:
            changed = False
            for j in self.scene["joints"]:
                b0 = j["body0"][0] if j["body0"] else None
                b1 = j["body1"][0] if j["body1"] else None
                if j["type"] == "PhysicsFixedJoint":
                    if b0 in rigid and b1 in rigid:
                        if (b0, b1) not in fixed_pairs and (b1, b0) not in fixed_pairs:
                            fixed_pairs.append((b0, b1))
                    else:
                        for a, b in ((b0, b1), (b1, b0)):
                            if a in rigid and (
                                b is None or b not in rigid or b in anchored
                            ):
                                if a not in anchored:
                                    anchored.add(a)
                                    changed = True
        for j in self.scene["joints"]:
            if j["type"] == "PhysicsFixedJoint":
                continue
            for b in (
                j["body0"][0] if j["body0"] else None,
                j["body1"][0] if j["body1"] else None,
            ):
                if b in rigid and b not in anchored:
                    moving.add(b)
        # merge fixed partners into their host (moving first, then anchored)
        changed = True
        while changed:
            changed = False
            for a, b in fixed_pairs:
                for x, host in ((a, b), (b, a)):
                    if x in anchored or x in moving or x in merged:
                        continue
                    if host in moving:
                        merged[x] = host
                        changed = True
                    elif host in anchored:
                        merged[x] = host
                        changed = True
        return anchored, moving, merged

    def _joint_child(self, j: dict, anchored: set) -> str | None:
        """The moving body of a non-fixed joint (the side that is not anchored)."""
        if j["type"] == "PhysicsFixedJoint":
            return None
        b0 = j["body0"][0] if j["body0"] else None
        b1 = j["body1"][0] if j["body1"] else None
        if b0 in self.bodies_by_path and b0 not in anchored:
            return b0
        if b1 in self.bodies_by_path and b1 not in anchored:
            return b1
        return None

    # -- emitters
    def _emit_static(self, worldbody: ET.Element, st: dict, asset_dir: Path) -> None:
        offset = np.asarray(st.get("offset") or [0.0, 0.0, 0.0], dtype=np.float64)
        all_v = []
        for i, fn in enumerate(st["meshes"]):
            v, f = _load_stl(self.scene_dir / "meshes" / fn)
            if offset.any():
                v = v + offset
            all_v.append(v)
            name = f"{st['name']}__{i}"
            if "GroundPlane" in st["path"]:
                g = ET.SubElement(worldbody, "geom")
                g.set("name", name)
                g.set("type", "plane")
                g.set("size", "10 10 0.1")
                g.set("rgba", "0.8 0.8 0.8 1")
                continue
            asset = None
            flat = _flat_box(v)
            if flat is not None:
                centre, half = flat
                g = ET.SubElement(worldbody, "geom")
                g.set("name", name)
                g.set("type", "box")
                g.set("pos", " ".join(f"{x:.8g}" for x in centre))
                g.set("size", " ".join(f"{x:.8g}" for x in half))
                g.set("contype", "0")
                g.set("conaffinity", "0")
                g.set("rgba", "0.75 0.75 0.78 1")
            else:
                asset = self._register_mesh(f"{name}.stl", v, f, asset_dir)
                g = ET.SubElement(worldbody, "geom")
                g.set("name", name)
                g.set("type", "mesh")
                g.set("mesh", asset)
                g.set("contype", "0")
                g.set("conaffinity", "0")
                g.set("rgba", "0.75 0.75 0.78 1")
            hull = (
                []
                if st["path"] in _VISUAL_ONLY_STATICS
                or not (st.get("mesh_collides") or [True] * len(st["meshes"]))[i]
                else _convex_pieces(
                    v, f, name, asset_dir, decompose=False, unknowns=self.unknowns
                )
            )
            for k, cf in enumerate(hull):
                self.mesh_files[cf] = cf
                cg = ET.SubElement(worldbody, "geom")
                cg.set("name", f"{name}_col{k}")
                cg.set("type", "mesh")
                cg.set("mesh", cf)
        if all_v:
            v = np.concatenate(all_v)
            lo, hi = v.min(axis=0), v.max(axis=0)
            origin = np.asarray(
                st.get("origin_world") or (lo + hi) / 2.0, dtype=np.float64
            )
            self.static_bboxes[st["path"]] = {
                "centre_world": ((lo + hi) / 2.0).tolist(),
                "size_world": (hi - lo).tolist(),
                "origin_world": (origin + offset).tolist(),
            }

    def _emit_static_body(
        self, worldbody: ET.Element, body: dict, asset_dir: Path
    ) -> None:
        """An anchored rigid body: its meshes become static geoms at the
        authored world pose (body frame = authored world pose).
        """
        pos = body["world_pos"]
        quat = body["world_quat_wxyz"]
        holder = ET.SubElement(worldbody, "body")
        holder.set("name", body["name"])
        holder.set("pos", " ".join(f"{v:.8g}" for v in pos))
        holder.set("quat", " ".join(f"{v:.8g}" for v in quat))
        self._geom_meshes(holder, body, asset_dir, body["name"], collision="hull")

    def _emit_free_body(
        self, worldbody: ET.Element, body: dict, asset_dir: Path
    ) -> None:
        b = ET.SubElement(worldbody, "body")
        b.set("name", body["name"])
        b.set("pos", " ".join(f"{v:.8g}" for v in body["world_pos"]))
        b.set("quat", " ".join(f"{v:.8g}" for v in body["world_quat_wxyz"]))
        ET.SubElement(b, "freejoint")
        b.append(self._inertial(body))
        # 碰撞近似随 USD：Isaac 对可抓取玻璃器皿用 convexDecomposition（烧杯
        # 杯口保持凹形，夹爪能钩住杯沿；单凸包填平杯口会让烧杯在保持阶段沿
        # 斜面滑脱——shake 实测）。coacd 结果按 __col*.stl 缓存，一次性成本。
        self._geom_meshes(
            b, body, asset_dir, body["name"], collision=body.get("collision", "hull")
        )

    def _emit_jointed_body(
        self, worldbody: ET.Element, body: dict, j: dict, anchored: set, asset_dir: Path
    ) -> None:
        """A moving mechanism part: child body at its authored world pose with
        a hinge/slide joint; anchor/axis from the USD joint frames in world
        metres; limits shifted so qpos=0 is the authored pose.
        """
        child_path = body["path"]
        b0 = j["body0"][0]
        b1 = j["body1"][0]
        # world transforms of the two joint frames
        T0 = (
            np.asarray(self.bodies_by_path[b0]["world_pose"])
            @ _xf(j["local0"]["pos"], j["local0"]["quat_wxyz"])
            if b0 in self.bodies_by_path
            else _xf(j["local0"]["pos"], j["local0"]["quat_wxyz"])
        )
        T1 = (
            np.asarray(self.bodies_by_path[b1]["world_pose"])
            @ _xf(j["local1"]["pos"], j["local1"]["quat_wxyz"])
            if b1 in self.bodies_by_path
            else _xf(j["local1"]["pos"], j["local1"]["quat_wxyz"])
        )
        # joint axis in world: the frame on the PARENT side (the anchored/other body)
        parent_side = T1 if child_path == b0 else T0
        axis_local = {
            "X": np.array([1.0, 0, 0]),
            "Y": np.array([0, 1.0, 0]),
            "Z": np.array([0, 0, 1.0]),
        }[j["axis"]]
        axis_world = parent_side[:3, :3] @ axis_local
        axis_world /= np.linalg.norm(axis_world)
        anchor_world = parent_side[:3, 3]
        # child frame
        Rc = _quat_wxyz_to_mat(body["world_quat_wxyz"])
        tc = np.asarray(body["world_pos"])
        anchor_child = Rc.T @ (anchor_world - tc)
        axis_child = Rc.T @ axis_world
        # authored joint value: relative rotation/translation between the joint frames
        rel = np.linalg.inv(T0) @ T1
        if j["type"] == "PhysicsRevoluteJoint":
            q_auth = float(np.dot(_rotvec(rel[:3, :3]), axis_local))
            lo = math.radians(j["lower"]) - q_auth
            hi = math.radians(j["upper"]) - q_auth
            jtype = "hinge"
        else:
            q_auth = float(np.dot(T1[:3, 3] - T0[:3, 3], axis_world))
            lo = j["lower"] - q_auth
            hi = j["upper"] - q_auth
            jtype = "slide"
        b = ET.SubElement(worldbody, "body")
        b.set("name", body["name"])
        b.set("pos", " ".join(f"{v:.8g}" for v in body["world_pos"]))
        b.set("quat", " ".join(f"{v:.8g}" for v in body["world_quat_wxyz"]))
        jel = ET.SubElement(b, "joint")
        jel.set("name", f"{body['name']}__{j['path'].split('/')[-1]}")
        jel.set("type", jtype)
        jel.set("pos", " ".join(f"{v:.8g}" for v in anchor_child))
        jel.set("axis", " ".join(f"{v:.8g}" for v in axis_child))
        jel.set("range", f"{min(lo, hi) - 1e-6:.8g} {max(lo, hi) + 1e-6:.8g}")
        jel.set("limited", "true")
        b.append(self._inertial(body))
        self._geom_meshes(
            b, body, asset_dir, body["name"], collision=body.get("collision", "hull")
        )

    def _emit_cabinet(self, worldbody: ET.Element, cab: dict, asset_dir: Path) -> None:
        """The Sektion cabinet grafted at the Cabinet prim's world pose."""
        root_pos = np.asarray(cab["world_pose"])[:3, 3]
        root_R = np.asarray(cab["world_pose"])[:3, :3]
        root = ET.SubElement(worldbody, "body")
        root.set("name", cab["graft_path"].strip("/").replace("/", "__"))
        root.set("pos", " ".join(f"{v:.8g}" for v in root_pos))
        root.set("quat", " ".join(f"{v:.8g}" for v in _mat_to_quat_wxyz(root_R)))
        bodies = {b["path"]: b for b in cab["bodies"]}
        anchored, moving, merged = _classify_cabinet(cab)

        def _pose(b):
            return _quat_wxyz_to_mat(b["cabinet_quat_wxyz"]), np.asarray(
                b["cabinet_pos"]
            )

        def _meshes_with_merged(body):
            out = [
                (fn, v, f)
                for fn, v, f in (
                    (fn, *_load_stl(self.scene_dir / "meshes" / fn))
                    for fn in body["meshes"]
                )
            ]
            R_h, t_h = _pose(body)
            for path, host in merged.items():
                if host != body["path"]:
                    continue
                partner = bodies[path]
                R_m, t_m = _pose(partner)
                R = R_h.T @ R_m
                t = R_h.T @ (t_m - t_h)
                for fn in partner["meshes"]:
                    v, f = _load_stl(self.scene_dir / "meshes" / fn)
                    out.append((fn, (R @ v.T).T + t, f))
            return out

        def _geom_block(parent, body, prefix, efe_path, rgba="0.7 0.7 0.7 1"):
            visuals = _meshes_with_merged(body)
            if visuals:
                all_v = np.concatenate([v for _, v, _ in visuals])
                lo, hi = all_v.min(axis=0), all_v.max(axis=0)
                self.bboxes[efe_path] = {
                    "centre_local": ((lo + hi) / 2.0).tolist(),
                    "size_local": (hi - lo).tolist(),
                }
            for i, (fn, v, f) in enumerate(visuals):
                flat = _flat_box(v)
                if flat is not None:
                    centre, half = flat
                    g = ET.SubElement(parent, "geom")
                    g.set("name", f"{prefix}_vis{i}")
                    g.set("type", "box")
                    g.set("pos", " ".join(f"{x:.8g}" for x in centre))
                    g.set("size", " ".join(f"{x:.8g}" for x in half))
                    g.set("contype", "0")
                    g.set("conaffinity", "0")
                    g.set("rgba", rgba)
                    continue
                asset = self._register_mesh(f"{prefix}__vis{i}.stl", v, f, asset_dir)
                g = ET.SubElement(parent, "geom")
                g.set("name", f"{prefix}_vis{i}")
                g.set("type", "mesh")
                g.set("mesh", asset)
                g.set("contype", "0")
                g.set("conaffinity", "0")
                g.set("rgba", rgba)
            # authored collision pieces when present, else one hull of the visuals
            if body.get("collision_meshes"):
                for i, fn in enumerate(body["collision_meshes"]):
                    v, f = _load_stl(self.scene_dir / "meshes" / fn)
                    flat = _flat_box(v)
                    if flat is not None:
                        centre, half = flat
                        g = ET.SubElement(parent, "geom")
                        g.set("name", f"{prefix}_col{i}")
                        g.set("type", "box")
                        g.set("pos", " ".join(f"{x:.8g}" for x in centre))
                        g.set("size", " ".join(f"{x:.8g}" for x in half))
                        g.set("rgba", rgba)
                        continue
                    asset = self._register_mesh(
                        f"{prefix}__authcol{i}.stl", v, f, asset_dir
                    )
                    g = ET.SubElement(parent, "geom")
                    g.set("name", f"{prefix}_col{i}")
                    g.set("type", "mesh")
                    g.set("mesh", asset)
                    g.set("rgba", rgba)
            elif visuals:
                all_v = np.concatenate([v for _, v, _ in visuals])
                all_f = np.concatenate(
                    [
                        f + sum(len(vv) for _, vv, _ in visuals[:k])
                        for k, (_, _, f) in enumerate(visuals)
                    ]
                )
                for i, fn in enumerate(
                    _convex_pieces(
                        all_v,
                        all_f,
                        prefix,
                        asset_dir,
                        decompose=False,
                        unknowns=self.unknowns,
                    )
                ):
                    self.mesh_files[fn] = fn
                    g = ET.SubElement(parent, "geom")
                    g.set("name", f"{prefix}_col{i}")
                    g.set("type", "mesh")
                    g.set("mesh", fn)
                    g.set("rgba", rgba)

        # anchored (or unjointed) bodies -> static holders inside the root
        for path, body in bodies.items():
            if path in anchored or (path not in moving and path not in merged):
                holder = ET.SubElement(root, "body")
                holder.set("name", body["name"])
                holder.set("pos", " ".join(f"{v:.8g}" for v in body["cabinet_pos"]))
                holder.set(
                    "quat", " ".join(f"{v:.8g}" for v in body["cabinet_quat_wxyz"])
                )
                _geom_block(holder, body, body["name"], _efe_of(cab, path))
        # moving bodies with joints
        for j in cab["joints"]:
            if j["type"] == "PhysicsFixedJoint":
                continue
            child = None
            for b in (
                j["body0"][0] if j["body0"] else None,
                j["body1"][0] if j["body1"] else None,
            ):
                if b in moving:
                    child = b
            if child is None:
                continue
            body = bodies[child]
            b0 = bodies.get(j["body0"][0] if j["body0"] else None)
            b1 = bodies.get(j["body1"][0] if j["body1"] else None)
            T0 = (
                _xf(b0["cabinet_pos"], b0["cabinet_quat_wxyz"])
                @ _xf(j["local0"]["pos"], j["local0"]["quat_wxyz"])
                if b0
                else _xf(j["local0"]["pos"], j["local0"]["quat_wxyz"])
            )
            T1 = (
                _xf(b1["cabinet_pos"], b1["cabinet_quat_wxyz"])
                @ _xf(j["local1"]["pos"], j["local1"]["quat_wxyz"])
                if b1
                else _xf(j["local1"]["pos"], j["local1"]["quat_wxyz"])
            )
            parent_side = T1 if child == (j["body0"][0] if j["body0"] else None) else T0
            axis_local = {
                "X": np.array([1.0, 0, 0]),
                "Y": np.array([0, 1.0, 0]),
                "Z": np.array([0, 0, 1.0]),
            }[j["axis"]]
            axis_cab = parent_side[:3, :3] @ axis_local
            axis_cab /= np.linalg.norm(axis_cab)
            anchor_cab = parent_side[:3, 3]
            Rc, tc = _pose(body)
            anchor_child = Rc.T @ (anchor_cab - tc)
            axis_child = Rc.T @ axis_cab
            rel = np.linalg.inv(T0) @ T1
            if j["type"] == "PhysicsRevoluteJoint":
                q_auth = float(np.dot(_rotvec(rel[:3, :3]), axis_local))
                lo, hi = (
                    math.radians(j["lower"]) - q_auth,
                    math.radians(j["upper"]) - q_auth,
                )
                jtype = "hinge"
            else:
                q_auth = float(np.dot(T1[:3, 3] - T0[:3, 3], axis_cab))
                lo, hi = j["lower"] - q_auth, j["upper"] - q_auth
                jtype = "slide"
            b = ET.SubElement(root, "body")
            b.set("name", body["name"])
            b.set("pos", " ".join(f"{v:.8g}" for v in body["cabinet_pos"]))
            b.set("quat", " ".join(f"{v:.8g}" for v in body["cabinet_quat_wxyz"]))
            jel = ET.SubElement(b, "joint")
            jel.set("name", f"{body['name']}__{j['path'].split('/')[-1]}")
            jel.set("type", jtype)
            jel.set("pos", " ".join(f"{v:.8g}" for v in anchor_child))
            jel.set("axis", " ".join(f"{v:.8g}" for v in axis_child))
            jel.set("range", f"{min(lo, hi) - 1e-6:.8g} {max(lo, hi) + 1e-6:.8g}")
            jel.set("limited", "true")
            b.append(self._inertial(body))
            _geom_block(b, body, body["name"], _efe_of(cab, child))


def _rotvec(R) -> np.ndarray:
    c = max(-1.0, min(1.0, (np.trace(R) - 1.0) / 2.0))
    ang = math.acos(c)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if ang < 1e-9:
        return v / 2.0
    if abs(ang - math.pi) < 1e-6:
        a = np.sqrt(np.maximum((np.diag(R) + 1.0) / 2.0, 0.0))
        a = a * np.where(v < 0, -1.0, 1.0) if np.linalg.norm(v) > 1e-9 else a
        return a / max(np.linalg.norm(a), 1e-12) * ang
    return v / (2.0 * math.sin(ang)) * ang


def _efe_of(cab: dict, sektion_path: str) -> str:
    """The EFE /World path of a Sektion body: the graft path + the cabinet-
    relative part (``/cabinet/drawer_top`` -> ``/World/Cabinet_01/drawer_top``).
    """
    suffix = (
        sektion_path[len("/cabinet") :]
        if sektion_path.startswith("/cabinet")
        else sektion_path
    )
    return cab["graft_path"].rstrip("/") + suffix


def _classify_cabinet(cab: dict) -> tuple[set, set, dict]:
    """(anchored, moving, merged) for a cabinet subtree — the same rules as
    the main stage's _classify: fixed-to-world -> anchored, non-fixed joint
    -> moving, fixed into a moving/anchored host -> merged.
    """
    bodies = {b["path"] for b in cab["bodies"]}
    anchored: set = set()
    moving: set = set()
    merged: dict[str, str] = {}
    fixed_pairs = []
    changed = True
    while changed:
        changed = False
        for j in cab["joints"]:
            b0 = j["body0"][0] if j["body0"] else None
            b1 = j["body1"][0] if j["body1"] else None
            if j["type"] == "PhysicsFixedJoint":
                if b0 in bodies and b1 in bodies:
                    if (b0, b1) not in fixed_pairs and (b1, b0) not in fixed_pairs:
                        fixed_pairs.append((b0, b1))
                else:
                    for a, b in ((b0, b1), (b1, b0)):
                        if a in bodies and (
                            b is None or b not in bodies or b in anchored
                        ):
                            if a not in anchored:
                                anchored.add(a)
                                changed = True
    for j in cab["joints"]:
        if j["type"] == "PhysicsFixedJoint":
            continue
        for b in (
            j["body0"][0] if j["body0"] else None,
            j["body1"][0] if j["body1"] else None,
        ):
            if b in bodies and b not in anchored:
                moving.add(b)
    changed = True
    while changed:
        changed = False
        for a, b in fixed_pairs:
            for x, host in ((a, b), (b, a)):
                if x in anchored or x in moving or x in merged:
                    continue
                if host in moving or host in anchored:
                    merged[x] = host
                    changed = True
    return anchored, moving, merged


def main() -> int:
    """CLI: build one family's world MJCF (+meta) from a scene dir."""
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--scene",
        required=True,
        help="dir with scene.json + meshes/ (from labutopia_usd.py)",
    )
    ap.add_argument("--stage-name", required=True, help="lab_001 / lab_003")
    ap.add_argument("--out", default=str(OUT_DIR))
    ap.add_argument(
        "--placement",
        default=None,
        help="labutopia.placements.json: bake the family's mechanism roots at their "
        "seeded positions (the task.reset() placement; free objects stay at their "
        "authored poses — the runtime reset places them from the compile KB)",
    )
    ap.add_argument(
        "--family", default=None, help="family name for --placement and the output file"
    )
    args = ap.parse_args()
    scene_dir = Path(args.scene)
    scene = json.load(open(scene_dir / "scene.json"))
    name = args.family or args.stage_name
    if args.placement:
        if not args.family:
            ap.error("--placement needs --family")
        placements = json.load(open(args.placement))
        mech = (placements.get(args.family) or {}).get("mechanism") or {}
        _apply_placement(scene, mech)
    asset_dir = (
        ASSET_DIR / args.stage_name
    )  # shared across the stage's families (coacd cache)
    mjcf_path = Path(args.out) / f"labutopia-{name}.xml"
    builder = WorldBuilder(scene, scene_dir, name)
    meta = builder.build(mjcf_path, asset_dir)
    meta_path = mjcf_path.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {mjcf_path} (+{meta_path.name})")
    print(
        f"  bodies={len(scene['bodies'])} statics={len(scene['statics'])} cabinets={len(scene['cabinets'])}"
    )
    print(f"  unknowns: {len(meta['unknowns'])}")
    for u in meta["unknowns"][:10]:
        print("   -", u)
    return 0


def _apply_placement(scene: dict, mech: dict[str, list[float]]) -> None:
    """Translate every body/cabinet/static under a mechanism root by
    (placed - authored). The authored root translate is the /World child's
    first xform op (recorded in scene.json's world_children).
    """
    children = scene.get("world_children") or {}
    for root_path, placed in mech.items():
        placed = np.asarray(placed, dtype=np.float64)
        authored = children.get(root_path)
        if authored is None or len(authored) < 3:
            raise SystemExit(
                f"placement root {root_path}: no authored translate in scene world_children"
            )
        delta = placed - np.asarray(authored[:3], dtype=np.float64)
        prefix = root_path.rstrip("/") + "/"
        for b in scene["bodies"]:
            if b["path"] == root_path or b["path"].startswith(prefix):
                b["world_pos"] = (np.asarray(b["world_pos"]) + delta).tolist()
                b["world_pose"][0][3] += delta[0]
                b["world_pose"][1][3] += delta[1]
                b["world_pose"][2][3] += delta[2]
        for c in scene["cabinets"]:
            if c["graft_path"] == root_path:
                c["world_pose"][0][3] += delta[0]
                c["world_pose"][1][3] += delta[1]
                c["world_pose"][2][3] += delta[2]
        for st in scene["statics"]:
            if st["path"] == root_path or st["path"].startswith(prefix):
                prev = np.asarray(st.get("offset") or [0.0, 0.0, 0.0], dtype=np.float64)
                st["offset"] = (prev + delta).tolist()


if __name__ == "__main__":
    sys.exit(main())
