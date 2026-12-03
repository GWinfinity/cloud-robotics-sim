#!/usr/bin/env python3
"""Compose Genesis-ready RoboARC world packages from the frozen instances.

Every rigid-family instance ships ``instance_assets/mujoco/scene.xml`` (a
complete MuJoCo scene: ALOHA / Panda-Robotiq arms, table, puzzle pieces) plus
``scene.json`` (entity/link inventory) and ``instance.json`` (frozen object
poses, public goal, action layout). This tool:

* rewrites the ``@robot-assets@`` placeholder and relative mesh refs to the
  local mirrors (``assets/roboarc/robots`` from the release commit,
  ``assets/roboarc/instances/<base>/instance_assets``);
* loads the scene in the probe venv (mujoco 3.6) and freezes the default
  state (birth poses are the compiled free-joint qpos0);
* derives the placement-criterion geometry per instance: per-piece collision
  vertices (compound-box corners in the body frame), the goal-region box from
  ``objects.goal_region``, the placement height (max rigid cloud span + 2 cm,
  ``topogym/tasks/placement.py`` verbatim) and the separator plane (axis of
  largest region/part separation, offset = remainder edge + 5 mm);
* records ``public_goal`` (stable window, success/failure sentences) and the
  family table (target = first movable piece, per
  ``topogym/tasks/<family>/common.py::placement_targets = bodies[0]``).

Writes under ``assets/roboarc/worlds/<base>.{xml,qpos.npy,qvel.npy,meta.json}``.

Usage::

    .abcvenv/Scripts/python.exe tools/ra_worlds.py --family interlocked-claws
    .abcvenv/Scripts/python.exe tools/ra_worlds.py --all
"""

from __future__ import annotations

from efe_import.paths import discover_repo_root

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = discover_repo_root()
INSTANCES = ROOT / "data" / "efe" / "upstream" / "ra-src" / "instances"


def _quat_to_mat(q: np.ndarray) -> np.ndarray:
    """Wxyz quat -> rotation matrix (local copy; the probe venv stays light)."""
    w, x, y, z = (float(v) for v in q)
    n = (w * w + x * x + y * y + z * z) ** 0.5 or 1.0
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def _family_of(base: str) -> str | None:
    return next((f for f in FAMILIES if base.startswith(f + "-")), None)


ROBOTS = ROOT / "assets" / "roboarc" / "robots"
WORLDS = ROOT / "assets" / "roboarc" / "worlds"

#: The eight MuJoCo rigid families (soft families stay pending: no MuJoCo
#: flex/UIPC equivalent in Genesis).
FAMILIES = (
    "interlocked-claws",
    "fiber-bundling",
    "buzz-wire-3d",
    "hedgehog-in-cage",
    "cast-coil",
    "cast-keyhole",
    "horseshoe-ring",
    "lock-picking",
    "slotted-post-ring",
    "orbits",
)

#: Phase-1 placement families (goal-region verdict; target = first movable
#: piece). The special families (fiber order / buzz traversal / cast-coil
#: assembly / lock insertion) keep their world packs but stay criteria-pending.
PLACEMENT_FAMILIES = (
    "interlocked-claws",
    "hedgehog-in-cage",
    "cast-keyhole",
    "horseshoe-ring",
    "slotted-post-ring",
)

#: Relative-pose assembly family (gold/silver into one cube, then release).
ASSEMBLY_FAMILIES = ("cast-coil",)

#: Articulated insertion family (passive-disc lock; geometry and rotor stops
#: ship verbatim in the instance's effective_task_parameters).
LOCK_FAMILIES = ("lock-picking",)

#: Wire-traversal family: the rail polyline is the ordered wire-geom center
#: line; the loop aperture is fitted from the wand's metal ring segments.
BUZZ_FAMILIES = ("buzz-wire-3d",)
FIBER_FAMILIES = ("fiber-bundling",)


def _rewrite_xml(xml: str, instance_dir: Path) -> str:
    """Absolute mirror paths for @robot-assets@ and relative mesh refs."""
    mujoco_dir = instance_dir / "instance_assets" / "mujoco"

    def _resolve(match: re.Match[str]) -> str:
        ref = match.group(2)
        candidates: list[Path] = []
        if ref.startswith("@robot-assets@"):
            rel = ref[len("@robot-assets@") :].lstrip("/")
            candidates.append(ROBOTS.parent / rel)
            candidates.append(ROBOTS / Path(rel).name)
        elif ref.startswith("@genesis-assets@"):
            # menagerie layout: @genesis-assets@/xml/<robot>/assets/x.stl
            rel = re.sub(r"^xml/", "", ref[len("@genesis-assets@") :].lstrip("/"))
            menagerie = ROOT / "assets" / "playground" / "menagerie"
            candidates.append(menagerie / rel)
            candidates.append(menagerie / Path(rel).name)
        else:
            candidates.append(mujoco_dir / ref.lstrip("./"))
        cand = next((c for c in candidates if c.is_file()), None)
        if cand is None:
            raise SystemExit(f"asset not found: {ref} (instance {instance_dir.name})")
        return f'{match.group(1)}="{cand.as_posix()}"'

    return re.sub(
        r'(\sfile(?:right|left|up|down|front|back)?)="([^"]+)"', _resolve, xml
    )


def _piece_vertices(model: Any, data: Any, body_id: int) -> list[list[float]]:
    """Collision-geometry vertices in the body frame (compound boxes)."""
    import mujoco

    verts: list[list[float]] = []
    for g in range(model.ngeom):
        if model.geom_bodyid[g] != body_id:
            continue
        gtype = int(model.geom_type[g])
        size = np.asarray(model.geom_size[g], dtype=float)
        gpos = np.asarray(model.geom_pos[g], dtype=float)
        gquat_wxyz = np.asarray(model.geom_quat[g], dtype=float)
        if gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
            signs = np.array(
                [[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
            )
            corners = signs * size[None, :] @ _quat_to_mat(gquat_wxyz).T + gpos
            verts.extend(float(v) for c in corners for v in c)
        elif gtype == int(mujoco.mjtGeom.mjGEOM_MESH):
            mesh_id = int(model.geom_dataid[g])
            vadr = int(model.mesh_vertadr[mesh_id])
            vnum = int(model.mesh_vertnum[mesh_id])
            mv = np.asarray(model.mesh_vert[vadr : vadr + vnum], dtype=float) * float(
                model.geom_size[g][0]
            )
            mv = mv @ _quat_to_mat(gquat_wxyz).T + gpos
            verts.extend(float(v) for row in mv for v in row)
    return [verts[i : i + 3] for i in range(0, len(verts), 3)]


def compose_one(base: str) -> dict[str, Any]:
    """Compose one RoboARC world package; return its meta."""
    import mujoco

    instance_dir = INSTANCES / base
    inst = json.loads((instance_dir / "instance.json").read_text(encoding="utf-8"))
    family = _family_of(base)
    xml = _rewrite_xml(
        (instance_dir / "instance_assets" / "mujoco" / "scene.xml").read_text(
            encoding="utf-8"
        ),
        instance_dir,
    )
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)
    qpos = np.asarray(data.qpos, dtype=np.float64).copy()
    qvel = np.asarray(data.qvel, dtype=np.float64).copy()

    objects = inst.get("objects") or {}
    movable = [n for n, o in objects.items() if not o.get("fixed", False)]
    static = [n for n, o in objects.items() if o.get("fixed", False)]
    link_of = {}
    for name in objects:
        for b in range(model.nbody):
            if model.body(b).name in (name, f"{name}::{name}"):
                link_of[name] = b
                break

    part_vertices: dict[str, list[list[float]]] = {}
    for name in movable:
        bid = link_of.get(name)
        if bid is not None:
            part_vertices[name] = _piece_vertices(model, data, bid)

    # cast-coil assembly criterion geometry: mesh vertices per piece and the
    # tabletop height from the static table body's topmost geom.
    buzz = None
    if family in BUZZ_FAMILIES:
        tp = inst.get("effective_task_parameters") or {}
        terminal = dict(tp.get("terminal") or {})
        wire_body = None
        base_body = None
        for b in range(model.nbody):
            nm = model.body(b).name
            if nm.startswith("wire::"):
                wire_body = b
            elif nm.startswith("wire_base::"):
                base_body = b
        # rail: wire geom centers in name-index order, world frame at freeze
        # (geom_xpos after mj_forward — robust to body orientation)
        rail = []
        if wire_body is not None:
            entries = []
            for g in range(model.ngeom):
                if model.geom_bodyid[g] == wire_body:
                    nm = model.geom(g).name or ""
                    m = re.search(r"__(\d+)$", nm)
                    if m:
                        entries.append(
                            (
                                int(m.group(1)),
                                np.asarray(data.geom_xpos[g], dtype=float),
                            )
                        )
            rail = [[float(v) for v in pos] for _, pos in sorted(entries)]
        # Frozen wand/deck constants: identical across every buzz_wire_3d
        # layout resource (7 layout.json files) and the redesign Design
        # defaults — topogym froze the whole family on one tool. A PCA fit
        # on the wand ring capsules agrees with loop_radius within 0.1 mm.
        layout_vals: dict[str, Any] = {
            "loop_radius_m": 0.0154,
            "loop_tube_radius_m": 0.00126,
            "wire_radius_m": 0.00147,
            "stem_length_m": 0.01596,
            "grip_half_thickness_m": 0.0035,
            "base_size_m": [0.5201, 0.3689, 0.0175],
        }
        base_elevation = float(tp.get("base_elevation_m", 0.125))
        # table height = wire_base body z minus the stacked base thickness
        table_height = None
        if base_body is not None:
            table_height = (
                float(model.body_pos[base_body][2])
                - base_elevation
                - layout_vals["base_size_m"][2] / 2.0
            )
        aperture = (
            layout_vals["loop_radius_m"]
            - layout_vals["loop_tube_radius_m"]
            - layout_vals["wire_radius_m"]
        )
        if rail and table_height is not None:
            buzz = {
                "wand_body": "wand",
                "rail": rail,
                "aperture_m": aperture,
                "table_height_m": table_height,
                "base_elevation_m": base_elevation,
                "terminal": terminal,
                "layout": layout_vals,
                "stable_duration_s": float(
                    (inst.get("public_goal") or {}).get("stable_duration_s", 0.5)
                ),
            }
    lock = None
    if family in LOCK_FAMILIES:
        tp = inst.get("effective_task_parameters") or {}
        geometry = dict(tp.get("geometry") or {})
        stops = tp.get("rotor_stops") or []
        terminal = dict(tp.get("terminal") or {})
        if geometry and stops:
            lock = {
                "key_body": "lock_key",
                "disc_count": len(geometry.get("slots") or []),
                "geometry": geometry,
                "rotor_stops": [
                    {
                        "bounds_deg": [
                            float(v) for v in s0.get("bounds_deg", [-360, 360])
                        ]
                    }
                    for s0 in stops
                ],
                "terminal": terminal,
                "table_height_m": float(
                    (objects.get("lock_base") or {}).get("position", [0, 0, 0.46])[2]
                ),
                "stable_duration_s": float(
                    (inst.get("public_goal") or {}).get("stable_duration_s", 0.5)
                ),
            }
    fiber = None
    if family in FIBER_FAMILIES:
        tp = inst.get("effective_task_parameters") or {}
        geom_cfg = tp.get("geometry") or {}
        import math

        fib_bodies: dict[tuple[int, int], int] = {}
        trunk_ids: list[int] = []
        for b in range(model.nbody):
            nm = model.body(b).name or ""
            mf = re.match(r"fiber_bundle::fiber_(\d+)_(\d+)$", nm)
            if mf:
                fib_bodies[(int(mf.group(1)), int(mf.group(2)))] = b
            mt = re.match(r"fiber_bundle::trunk_(\d+)$", nm)
            if mt:
                trunk_ids.append(b)
        strands = sorted({k[0] for k in fib_bodies})
        segs = sorted({k[1] for k in fib_bodies})
        fiber_radius = None
        station_len = None
        for g in range(model.ngeom):
            if int(model.geom_type[g]) != int(mujoco.mjtGeom.mjGEOM_CAPSULE):
                continue
            if int(model.geom_bodyid[g]) in set(fib_bodies.values()):
                fiber_radius = float(model.geom_size[g][0])
                break
        # Station spacing is the upstream layout constant (fiber_length_m /
        # fiber_segments); the first capsule is a visual half-segment, so the
        # geom length is NOT the station length.
        if segs:
            station_len = 0.08 / len(segs)
        ring_pos = None
        ring_quat = None
        table_z = None
        for b in range(model.nbody):
            nm = model.body(b).name or ""
            if nm == "bundling_ring::ring":
                ring_pos = [float(v) for v in data.xpos[b]]
                ring_quat = [float(v) for v in data.xquat[b]]
            elif nm == "table":
                table_z = float(data.xpos[b][2])
        tube = 0.004  # FiberLayout.ring_tube_radius_m (constant across instances)
        inner = float(geom_cfg.get("ring_inner_radius_m", 0.0135))
        ring_segments = 64  # FiberLayout.ring_segments (default everywhere)
        min_aperture = (inner + tube) * math.cos(math.pi / ring_segments) - tube
        trunk_length = float(geom_cfg.get("trunk_length_m", 0.24))
        trunk_count = len(trunk_ids)
        if (
            strands
            and segs == list(range(len(segs)))
            and fiber_radius is not None
            and station_len is not None
            and ring_pos is not None
            and ring_quat is not None
            and table_z is not None
            and trunk_count > 0
        ):
            fiber = {
                "bundle_prefix": "fiber_bundle",
                "strand_count": len(strands),
                "strand_segments": len(segs),
                "station_length_m": station_len,
                "fiber_radius_m": fiber_radius,
                "trunk_count": trunk_count,
                "trunk_step_m": trunk_length / trunk_count,
                "trunk_radius_m": 0.012,
                "ring_center_m": ring_pos,
                "ring_quat_wxyz": ring_quat,
                "ring_tube_radius_m": tube,
                "minimum_aperture_radius_m": min_aperture,
                "table_height_m": table_z,
                "terminal": dict(tp.get("terminal") or {}),
                "stable_duration_s": float(
                    (inst.get("public_goal") or {}).get("stable_duration_s", 0.5)
                ),
            }
    coil = None
    if family in ASSEMBLY_FAMILIES and {"coil_gold", "coil_silver"} <= set(movable):
        table_z = None
        for b in range(model.nbody):
            if model.body(b).name == "table":
                tops = []
                for g in range(model.ngeom):
                    if model.geom_bodyid[g] == b:
                        gpos = np.asarray(model.geom_pos[g], dtype=float)
                        gsize = np.asarray(model.geom_size[g], dtype=float)
                        tops.append(float(gpos[2] + gsize[2]))
                if tops:
                    table_z = max(tops)
        coil = {
            "pieces": ["coil_gold", "coil_silver"],
            "local_vertices": {
                n: part_vertices[n] for n in ("coil_gold", "coil_silver")
            },
            "table_height_m": table_z,
            "objective": "assemble",
            "pos_tol_m": 0.001,
            "rot_tol_rad": 0.02,
            "table_clearance_m": 0.003,
            "released_force_n": 0.05,
            "quiet_linear_m_s": 0.001,
            "quiet_angular_rad_s": 0.02,
        }

    # goal-region box (frozen ground truth from the instance) + placement
    # height and separator per topogym/tasks/placement.py's choose_region.
    goal = objects.get("goal_region")
    region = None
    if goal and family in PLACEMENT_FAMILIES:
        center = np.asarray(goal["position"], dtype=float)[:2]
        half = (np.asarray(goal["size"], dtype=float)[:2] / 2.0).tolist()
        clouds = {n: np.asarray(v, dtype=float) for n, v in part_vertices.items() if v}
        target = movable[0]
        remainder = [n for n in movable if n != target]
        rigid = [
            float(np.linalg.norm(np.max(clouds[n], axis=0) - np.min(clouds[n], axis=0)))
            for n in movable
            if n in clouds
        ]
        height = max(0.15, (max(rigid) if rigid else 0.15) + 0.02)
        parts_xy = np.array([objects[n]["position"][:2] for n in movable], dtype=float)
        delta = center - parts_xy.mean(axis=0)
        axis = int(np.argmax(np.abs(delta)))
        normal = np.zeros(2)
        normal[axis] = 1.0 if delta[axis] >= 0 else -1.0
        edge = -float("inf")
        for n in remainder:
            if n in clouds and len(clouds[n]):
                edge = max(edge, float(np.max(clouds[n][:, :2] @ normal)))
        if not np.isfinite(edge):
            edge = float(np.max(parts_xy @ normal))
        table_z = float(goal["position"][2])
        region = {
            "center_xy_m": [float(center[0]), float(center[1])],
            "half_size_m": [float(half[0]), float(half[1])],
            "table_height_m": table_z,
            "placement_height_m": height,
            "separator_normal_xy": [float(normal[0]), float(normal[1])],
            "separator_offset_m": edge + 0.005,
            "separation_margin_m": 0.02,
            "boundary_margin_m": 0.001,
            "penetration_tolerance_m": 0.001,
        }

    meta: dict[str, Any] = {
        "suite": "roboarc",
        "task": base,
        "family": family,
        "topogym_task": inst.get("topogym_task"),
        "text": inst.get("text", ""),
        "public_goal": inst.get("public_goal") or {},
        "success_rule": inst.get("success_rule"),
        "action_dim": inst.get("action_dim"),
        "control_hz": inst.get("control_hz"),
        "robot_id": inst.get("simulator", {}).get("robot_id"),
        "objects": objects,
        "movable": movable,
        "static": static,
        "placement": (
            {
                "target": movable[0],
                "remainder": [n for n in movable if n != movable[0]],
                "part_vertices": part_vertices,
                "goal_region": region,
                "linear_limit_m_s": 0.001,
                "angular_limit_rad_s": 0.02,
                "stable_duration_s": float(
                    (inst.get("public_goal") or {}).get("stable_duration_s", 0.5)
                ),
            }
            if family in PLACEMENT_FAMILIES and region
            else None
        ),
        "joints": [
            {
                "name": model.joint(i).name,
                "qposadr": int(model.jnt_qposadr[i]),
            }
            for i in range(model.njnt)
        ],
        "actuators": [
            {
                "name": model.actuator(i).name,
                "joint": model.joint(int(model.actuator_trnid[i, 0])).name,
                "ctrlrange": [float(v) for v in model.actuator_ctrlrange[i]],
            }
            for i in range(model.nu)
        ],
        "buzz": buzz,
        "fiber": fiber,
        "coil": coil,
        "lock": lock,
        "state_sha": inst.get("state_sha"),
        "upstream": {"release_commit": "7947eaa7b3a9533b7bfb29a8caad01899019272e"},
    }
    WORLDS.mkdir(parents=True, exist_ok=True)
    (WORLDS / f"{base}.xml").write_text(xml, encoding="utf-8")
    np.save(WORLDS / f"{base}.qpos.npy", qpos)
    np.save(WORLDS / f"{base}.qvel.npy", qvel)
    (WORLDS / f"{base}.meta.json").write_text(
        json.dumps(meta, indent=1, sort_keys=True, ensure_ascii=False),
        encoding="utf-8",
    )
    print(
        f"{base}: family={family} nq={len(qpos)} movable={len(movable)} "
        f"region={'Y' if region else 'N'}"
    )
    return meta


def main(argv: list[str] | None = None) -> int:
    """CLI entry point; --family/--task/--all select the instance set."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family")
    parser.add_argument("--task")
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args(argv)

    if args.task:
        names = [args.task]
    elif args.family:
        names = sorted(
            p.name for p in INSTANCES.iterdir() if _family_of(p.name) == args.family
        )
    elif args.all:
        names = sorted(p.name for p in INSTANCES.iterdir() if _family_of(p.name))
    else:
        raise SystemExit("give --family <name>, --task <base> or --all")
    failures = 0
    for name in names:
        try:
            compose_one(name)
        except Exception as exc:  # noqa: BLE001 - batch keeps going
            failures += 1
            print(f"ERROR {name}: {type(exc).__name__}: {exc}", file=sys.stderr)
    print(f"done: {len(names) - failures} composed, {failures} failed")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
