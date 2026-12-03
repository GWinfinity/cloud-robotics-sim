#!/usr/bin/env python3
"""Export the PandaDyn (pandadyn) EFE suite to whole-world packs.

PandaDyn runs on ManiSkill 3.0.1 / SAPIEN 3.0.3 / PhysX CPU with one or two
stock Franka Panda arms plus motorized fixture carts.  There is no MJCF to
capture, but the whole built scene is enumerable, so this tool boots EFE's
own composition entry point (``rcb_pandadyn.Session``) on the pinned
Windows stack (``.pdvenv``) and dumps each frozen instance:

* ``assets/pandadyn/worlds/<task>.xml``  the ENTIRE scene — arms, fixture
  carts, task objects and static structure at their settled poses — as one
  whole-world MJCF (robot and world are NOT separated for this suite);
  convex-mesh collisions are extracted vertex-by-vertex into the mirror as
  STL; every 1-dof joint is dumped with axis ``1 0 0`` because SAPIEN/PhysX
  re-frames every joint so its motion axis is +x of the joint frame
  (measured, see tools/pandadyn_mini_pin.py);
* ``<task>.qpos.npy`` / ``<task>.qvel.npy``  the frozen world DOF vector
  (7 per free body, 1 per articulated joint, document order) with
  component names in the meta;
* ``<task>.meta.json``  task/env/seed, parameter block, frozen-vs-rebuilt
  state-sha deviation record, DOF name table.

Pinocchio replacement: the pinned Windows stack has no ``pin`` wheels, so
``tools/pandadyn_mini_pin.py`` (quadrants qd_rbd kernel) is patched in as
``PhysxArticulation.create_pinocchio_model`` before any Session is built
(FK validated to 1.5e-6 m against SAPIEN ground truth; the RNEA/CRBA mass
path feeds the same torque servo the Linux image runs).

Fidelity: structural.  PhysX-CPU state differs across builds/hosts, so the
rebuilt state hash never matches the Linux-blessed ``initial_sha``; the
deviation is recorded per task, and the scene geometry/placement is the
platform-independent truth.

Usage::

    .pdvenv/Scripts/python.exe tools/pandadyn_worlds.py --all
    .pdvenv/Scripts/python.exe tools/pandadyn_worlds.py --task pandadyn-d01-reciprocal-cup-relay-i00
    .pdvenv/Scripts/python.exe tools/pandadyn_worlds.py --check-assets
"""

from __future__ import annotations

from efe_import.paths import discover_repo_root

import argparse
import json
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = discover_repo_root()
STAGE = ROOT / ".efe_stage"
PD_ROOT = STAGE / "pandadyn_base_root" / "opt" / "pandadyn"
RCB_DIR = STAGE / "pandadyn_files_root" / "privileged" / "environment"
UPSTREAM = ROOT / "data" / "efe" / "upstream" / "tasks" / "pandadyn"
OUT = ROOT / "assets" / "pandadyn"
WORLDS = OUT / "worlds"
ASSETS = OUT / "assets"


def boot() -> None:
    """Windows export host setup (see module docstring)."""
    # svulkan2 statically links the OpenVR client; point the registry
    # override at a nonexistent path so VR_Init fails fast (no SteamVR).
    os.environ.setdefault("VR_PATHREG_OVERRIDE", str(STAGE / "no_vr_runtime"))
    os.environ.setdefault("RCB_SESSION_LOG", "")
    os.chdir(PD_ROOT)
    for path in (
        str(ROOT / "tools"),
        str(RCB_DIR),
        str(PD_ROOT),
    ):
        if path not in sys.path:
            sys.path.insert(0, path)

    # pinocchio stand-in (quadrants qd_rbd) — must be patched before any
    # Session builds its torque servo / kinematics.
    import sapien

    import pandadyn_mini_pin as mini_pin

    try:
        sapien.physx.PhysxArticulation.create_pinocchio_model = (
            mini_pin.create_pinocchio_model
        )
    except AttributeError:
        sapien.Articulation.create_pinocchio_model = mini_pin.create_pinocchio_model


def _inventory_tasks() -> list[str]:
    data = json.loads(
        (ROOT / "data" / "efe" / "tasks" / "pandadyn.json").read_text(encoding="utf-8")
    )
    return [t["name"] for t in data["tasks"]]


def _task_dir(task_name: str) -> Path:
    for suffix in ("-standard", "-privileged", "-realtime"):
        cand = UPSTREAM / f"{task_name}{suffix}"
        if (cand / "environment" / "sim" / "instance.json").is_file():
            return cand
    raise FileNotFoundError(f"instance.json missing for {task_name}")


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


def _write_stl(name: str, vertices, triangles, scale) -> str:
    import numpy as np

    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
    if scale is not None:
        verts = verts * np.asarray(scale, dtype=np.float64)
    path = ASSETS / f"{name}.stl"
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


def _capsule_half(shape) -> float:
    """Capsule half length across SAPIEN builds (3.0.0b1 get_half_height /
    3.0.3 get_half_length)."""
    for attr in ("get_half_height", "get_half_length"):
        fn = getattr(shape, attr, None)
        if fn is not None:
            try:
                return float(fn())
            except TypeError:
                pass
    return float(getattr(shape, "half_length"))


def _dump_articulation(
    articulation,
    worldbody,
    asset,
    task_name: str,
    qpos_parts: list,
    qpos_names: list[str],
) -> None:
    """Dump one articulation (Panda arm, fixture cart, prop) as an MJCF
    kinematic tree with its frozen qpos appended to qpos_parts.

    Joint names are prefixed with the articulation name (two Panda arms
    both have ``panda_joint1``).  Every movable joint carries axis
    ``1 0 0``: SAPIEN/PhysX re-frames 1-dof joints so the motion axis is
    +x of the joint frame, and MJCF hinge/slide axes are body-local (the
    body carries the child link frame).
    """
    import numpy as np

    name = articulation.get_name() or f"articulation_{len(qpos_parts)}"
    links = articulation.get_links()
    link_joint = {}
    for link in links:
        joint = link.get_joint()
        if joint is not None:
            link_joint[link] = joint
    children: dict = {link: [] for link in links}
    roots = []
    for link in links:
        joint = link_joint.get(link)
        if joint is None:
            roots.append(link)
            continue
        parent = joint.get_parent_link()
        if parent is None or parent not in children:
            roots.append(link)
        else:
            children[parent].append(link)
    qpos = list(articulation.get_qpos())
    try:
        active_names = {j.get_name() for j in articulation.get_active_joints()}
    except Exception:
        active_names = None  # fall back: every joint movable

    def emit(link, parent_el):
        pose = link.get_pose()
        pos = [float(v) for v in pose.get_p()]
        quat = _quat_wxyz_to_xyzw([float(v) for v in pose.get_q()])
        body = _sub(
            parent_el,
            "body",
            name=f"{name}_{link.get_name()}",
            pos=pos,
            quat=quat,
        )
        joint = link_joint.get(link)
        movable = joint is not None and (
            active_names is None or (joint.get_name() or "") in active_names
        )
        if movable:
            jname = f"{name}_{joint.get_name() or 'j'}"
            type_name = str(joint.get_type()).lower()
            mj = _sub(
                body,
                "joint",
                name=jname,
                type="slide" if "prismatic" in type_name else "hinge",
            )
            # SAPIEN/PhysX re-frames 1-dof joints so the motion axis is +x
            # of the JOINT frame; the MJCF body carries the child link
            # frame (axes are body-local), so rotate +x_joint into the
            # child link frame via pose_in_child.
            import numpy as np

            w, x, y, z = (float(v) for v in joint.get_pose_in_child().get_q())
            xhat = np.array(
                [
                    1 - 2 * (y * y + z * z),
                    2 * (x * y + w * z),
                    2 * (x * z - w * y),
                ]
            )
            mj.set("axis", " ".join(f"{v:.6g}" for v in xhat))
            try:
                limits = joint.get_limits()
            except Exception:
                limits = None
            if (
                limits is not None
                and len(limits)
                and None not in limits[0]
                and abs(float(limits[0][1]) - float(limits[0][0])) > 1e-6
            ):
                mj.set(
                    "range",
                    f"{float(limits[0][0]):.8g} {float(limits[0][1]):.8g}",
                )
            if qpos:
                value = qpos.pop(0)
                qpos_parts.append(np.array([value], dtype=np.float64))
                qpos_names.append(jname)
        inertial = None
        mass = float(getattr(link, "mass", 0.0) or 0.0)
        cmass = getattr(link, "cmass_local_pose", None)
        inertia_diag = getattr(link, "inertia", None)
        if mass > 1e-6:
            inertial = _sub(body, "inertial", mass=mass, pos=[0.0, 0.0, 0.0])
            if cmass is not None:
                inertial.set(
                    "pos",
                    " ".join(f"{float(v):.8g}" for v in cmass.get_p()),
                )
            if inertia_diag is not None:
                diag = [float(v) for v in inertia_diag]
                if len(diag) == 3 and all(v > 1e-12 for v in diag):
                    inertial.set(
                        "diaginertia",
                        " ".join(f"{v:.8g}" for v in diag),
                    )
        entity = link.get_entity()
        if entity is not None:
            rigid_shapes = next(
                (
                    c
                    for c in entity.get_components()
                    if "PhysxRigid" in type(c).__name__
                ),
                None,
            )
            if rigid_shapes is not None:
                for shape in rigid_shapes.get_collision_shapes():
                    stype = type(shape).__name__
                    if "Plane" in stype:
                        continue
                    local = shape.get_local_pose()
                    spos = [float(v) for v in local.get_p()]
                    squat = _quat_wxyz_to_xyzw([float(v) for v in local.get_q()])
                    if "Box" in stype:
                        half = (
                            shape.get_half_size()
                            if hasattr(shape, "get_half_size")
                            else [0.01] * 3
                        )
                        _sub(
                            body,
                            "geom",
                            type="box",
                            size=[float(v) for v in half],
                            pos=spos,
                            quat=squat,
                            rgba=[0.7, 0.7, 0.75, 1],
                        )
                    elif "Sphere" in stype:
                        _sub(
                            body,
                            "geom",
                            type="sphere",
                            size=[float(shape.get_radius())],
                            pos=spos,
                            quat=squat,
                            rgba=[0.7, 0.7, 0.75, 1],
                        )
                    elif "Capsule" in stype:
                        _sub(
                            body,
                            "geom",
                            type="capsule",
                            size=[
                                float(shape.get_radius()),
                                _capsule_half(shape),
                            ],
                            pos=spos,
                            quat=squat,
                            rgba=[0.7, 0.7, 0.75, 1],
                        )
                    else:
                        mesh_name = (
                            f"{task_name}_{name}_{link.get_name()}_"
                            f"{len(qpos_parts)}"
                        )
                        rel = _write_stl(
                            mesh_name,
                            shape.get_vertices(),
                            shape.get_triangles(),
                            shape.get_scale() if hasattr(shape, "get_scale") else 1.0,
                        )
                        _sub(asset, "mesh", name=mesh_name, file=rel)
                        _sub(
                            body,
                            "geom",
                            type="mesh",
                            mesh=mesh_name,
                            pos=spos,
                            quat=squat,
                            rgba=[0.7, 0.7, 0.75, 1],
                        )
        for child in children.get(link, []):
            emit(child, body)

    for root in roots:
        emit(root, worldbody)


def export_one(task_name: str) -> str:
    task_dir = _task_dir(task_name)
    inst_path = task_dir / "environment" / "sim" / "instance.json"
    inst = json.loads(inst_path.read_text(encoding="utf-8"))
    boot()
    import rcb_pandadyn as rcb

    session = rcb.Session(str(inst_path))
    try:
        scene = session.u.scene

        mujoco = ET.Element("mujoco", model=task_name)
        _sub(mujoco, "compiler", angle="radian", balanceinertia="true")
        opt = ET.SubElement(mujoco, "option")
        opt.set("timestep", "0.001")
        asset = ET.SubElement(mujoco, "asset")
        worldbody = ET.SubElement(mujoco, "worldbody")
        _sub(
            worldbody,
            "geom",
            name="ground_plane",
            type="plane",
            size=[10, 10, 0.1],
            pos=[0, 0, 0],
            rgba=[0.9, 0.9, 0.9, 1],
        )

        import numpy as np

        qpos_parts: list[np.ndarray] = []
        qpos_names: list[str] = []
        mesh_index = 0
        n_dynamic = 0

        actors = (
            scene.get_all_actors()
            if hasattr(scene, "get_all_actors")
            else list(scene.actors)
        )
        for entity in actors:
            pose = entity.get_pose()
            pos = [float(v) for v in pose.get_p()]
            quat = _quat_wxyz_to_xyzw([float(v) for v in pose.get_q()])
            components = entity.get_components()
            rigid = next(
                (c for c in components if "PhysxRigid" in type(c).__name__),
                None,
            )
            if rigid is None:
                continue
            shapes = rigid.get_collision_shapes()
            if not shapes:
                continue
            dynamic = "Dynamic" in type(rigid).__name__
            holder = (
                _sub(
                    worldbody,
                    "body",
                    name=entity.get_name() or f"actor_{mesh_index}",
                    pos=pos,
                    quat=quat,
                )
                if dynamic
                else worldbody
            )
            if dynamic:
                _sub(
                    holder,
                    "freejoint",
                    name=f"{entity.get_name()}_freej",
                )
                n_dynamic += 1
                mass = float(getattr(rigid, "get_mass", lambda: 0.0)())
                if mass > 1e-6:
                    inertial = _sub(holder, "inertial", mass=mass, pos=[0.0, 0.0, 0.0])
                    com_fn = getattr(rigid, "get_cmass_local_pose", None)
                    if com_fn is not None:
                        try:
                            com = com_fn()
                            inertial.set(
                                "pos",
                                " ".join(f"{float(v):.8g}" for v in com.get_p()),
                            )
                        except (AttributeError, TypeError):
                            pass
                    inertia_fn = getattr(rigid, "get_inertia", None)
                    if inertia_fn is not None:
                        try:
                            diag = [float(v) for v in inertia_fn()]
                        except (TypeError, ValueError):
                            diag = None
                        if diag and len(diag) == 3 and all(v > 1e-12 for v in diag):
                            inertial.set(
                                "diaginertia",
                                " ".join(f"{v:.8g}" for v in diag),
                            )
            for shape in shapes:
                local = shape.get_local_pose()
                spos = [float(v) for v in local.get_p()]
                squat = _quat_wxyz_to_xyzw([float(v) for v in local.get_q()])
                stype = type(shape).__name__
                common = dict(
                    pos=spos if dynamic else None,
                    quat=squat if dynamic else None,
                )
                if "Plane" in stype:
                    continue
                if "Box" in stype:
                    half = (
                        shape.get_half_size()
                        if hasattr(shape, "get_half_size")
                        else [0.01] * 3
                    )
                    _sub(
                        holder,
                        "geom",
                        type="box",
                        size=[float(v) for v in half],
                        rgba=[0.7, 0.7, 0.75, 1],
                        **common,
                    )
                elif "Sphere" in stype:
                    _sub(
                        holder,
                        "geom",
                        type="sphere",
                        size=[float(shape.get_radius())],
                        rgba=[0.7, 0.7, 0.75, 1],
                        **common,
                    )
                elif "Capsule" in stype:
                    _sub(
                        holder,
                        "geom",
                        type="capsule",
                        size=[
                            float(shape.get_radius()),
                            _capsule_half(shape),
                        ],
                        rgba=[0.7, 0.7, 0.75, 1],
                        **common,
                    )
                else:  # convex mesh: extract vertices into the mirror
                    mesh_name = (
                        f"{task_name}_{entity.get_name() or mesh_index}_"
                        f"{mesh_index}"
                    )
                    rel = _write_stl(
                        mesh_name,
                        shape.get_vertices(),
                        shape.get_triangles(),
                        shape.get_scale() if hasattr(shape, "get_scale") else 1.0,
                    )
                    _sub(asset, "mesh", name=mesh_name, file=rel)
                    _sub(
                        holder,
                        "geom",
                        type="mesh",
                        mesh=mesh_name,
                        rgba=[0.7, 0.7, 0.75, 1],
                        **common,
                    )
                    mesh_index += 1
            if dynamic:
                qpos_parts.append(np.array([*pos, *quat], dtype=np.float64))
                qpos_names.extend(
                    [f"{entity.get_name()}.pos.{axis}" for axis in "xyz"]
                    + [f"{entity.get_name()}.quat.{axis}" for axis in "wxyz"]
                )

        # PandaDyn architecture: arms AND fixtures AND props all live in the
        # one world entity (no separate robot dump).
        n_articulations = 0
        for articulation in scene.get_all_articulations():
            _dump_articulation(
                articulation,
                worldbody,
                asset,
                task_name,
                qpos_parts,
                qpos_names,
            )
            n_articulations += 1

        WORLDS.mkdir(parents=True, exist_ok=True)
        header = (
            f"<!-- PandaDyn {task_name}: dumped from the built SAPIEN scene "
            f"by tools/pandadyn_worlds.py (arms + fixtures + props in one "
            f"world; every movable joint axis is +x of the joint frame per "
            f"the measured SAPIEN/PhysX convention). -->\n"
        )
        (WORLDS / f"{task_name}.xml").write_text(
            header + ET.tostring(mujoco, encoding="unicode"), encoding="utf-8"
        )
        world_qpos = np.concatenate(qpos_parts) if qpos_parts else np.zeros(0)
        np.save(WORLDS / f"{task_name}.qpos.npy", world_qpos)
        np.save(WORLDS / f"{task_name}.qvel.npy", np.zeros(len(world_qpos)))

        meta = {
            "benchmark": "pandadyn",
            "task": inst.get("task"),
            "env_id": inst.get("env_id"),
            "difficulty": inst.get("difficulty"),
            "seed": inst.get("seed"),
            "parameters": inst.get("parameters", {}),
            "arms": inst.get("arms", {}),
            "action_dim": inst.get("action_dim", 0),
            "control_hz": inst.get("control_hz", 100),
            "horizon_s": inst.get("horizon_s", 0.0),
            "phases": inst.get("phases", []),
            "expected_state_sha": inst.get("initial_sha"),
            "rebuilt_state_sha": getattr(session, "initial_sha", None),
            "hash_deviation": not bool(getattr(session, "instance_matches", True)),
            "fidelity": (
                "structural: PhysX-CPU state differs across hosts, so the "
                "rebuilt state hash never matches the frozen initial_sha; "
                "scene geometry and placement are the "
                "platform-independent truth; arms + fixtures + props are "
                "one world entity (no separate robot dump)"
            ),
            "pinocchio": "quadrants qd_rbd via tools/pandadyn_mini_pin.py "
            "(FK validated to 1.5e-6 m vs SAPIEN ground truth)",
            "qpos_names": qpos_names,
            "nq_world": int(len(world_qpos)),
            "n_dynamic_actors": n_dynamic,
            "n_articulations": n_articulations,
            "n_meshes": mesh_index,
        }
        (WORLDS / f"{task_name}.meta.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return (
            f"{task_name}: world_nq={len(world_qpos)} "
            f"art={n_articulations} dyn={n_dynamic} meshes={mesh_index} "
            f"dev={'yes' if meta['hash_deviation'] else 'no'}"
        )
    finally:
        close = getattr(session, "close", None)
        if close is not None:
            try:
                close()
            except Exception:  # noqa: BLE001 - best effort cleanup
                pass


def check_assets() -> int:
    import numpy as np

    problems: list[str] = []
    for name in _inventory_tasks():
        for suffix in (".xml", ".qpos.npy", ".qvel.npy", ".meta.json"):
            if not (WORLDS / f"{name}{suffix}").is_file():
                problems.append(f"missing: {name}{suffix}")
        qpos_path = WORLDS / f"{name}.qpos.npy"
        meta_path = WORLDS / f"{name}.meta.json"
        if qpos_path.is_file() and meta_path.is_file():
            q = np.load(qpos_path)
            if q.ndim != 1:
                problems.append(f"world qpos shape {q.shape} bad for {name}")
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if int(meta.get("nq_world", -1)) != int(q.shape[0]):
                problems.append(
                    f"meta nq_world={meta.get('nq_world')} != qpos {q.shape[0]} for {name}"
                )
            if len(meta.get("qpos_names") or []) != int(q.shape[0]):
                problems.append(f"qpos_names length mismatch for {name}")
            if not meta.get("task"):
                problems.append(f"meta task missing for {name}")
    for problem in problems:
        print(f"ERROR {problem}")
    if not problems:
        print(f"OK {len(_inventory_tasks())} pandadyn world packs present")
    return 1 if problems else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--task")
    ap.add_argument("--check-assets", action="store_true")
    args = ap.parse_args()
    if args.check_assets:
        return check_assets()
    names = _inventory_tasks() if args.all else [args.task]
    if not names or names == [None]:
        ap.error("--all, --task or --check-assets required")
    failures = 0
    for name in names:
        if (
            (WORLDS / f"{name}.xml").is_file()
            and (WORLDS / f"{name}.meta.json").is_file()
            and (WORLDS / f"{name}.qpos.npy").is_file()
        ):
            print(f"[export] {name}: already exported, skip")
            continue
        try:
            print(f"[export] {export_one(name)}", flush=True)
        except Exception as error:  # noqa: BLE001 - report and continue
            print(f"[export] {name}: FATAL {type(error).__name__}: {error}")
            import traceback

            traceback.print_exc()
            failures += 1
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
