#!/usr/bin/env python3
"""Export the RoboTwin-2 (robotwin-2) EFE suite to world packs + robot state.

RoboTwin 2.0 runs on SAPIEN 3 / PhysX with dual-arm ALOHA-AgileX robots.
There is no MJCF to capture, but the whole built scene is enumerable, so
this tool boots EFE's own composition entry point (``rcb_traj.Session``)
on the pinned Windows stack (``.rwvenv``: SAPIEN 3.0.0b1, same build as
the image) and dumps each frozen instance:

* ``assets/robotwin2/worlds/<task>.xml``  the non-robot scene (ground,
  table, walls and task objects at their settled poses) as whole-world
  MJCF — dynamic actors become free bodies, convex-mesh collisions are
  extracted vertex-by-vertex into the mirror as STL;
* ``<task>.qpos.npy``  the world's frozen DOF vector (7 per free body,
  document order);
* ``<task>.robot_qpos.npy`` + names in meta  the ALOHA articulation's
  settled joint vector (applied by name at runtime — the robot itself
  loads from the mirrored URDF, not from this XML);
* ``<task>.meta.json``  task/seed, expected vs rebuilt state hashes with
  the cross-platform deviation recorded.

Fidelity: structural.  PhysX-CPU state differs across builds/hosts (and
the arm planner is a no-op here), so the rebuilt state hash never matches
the Linux-blessed ``state_sha``; the deviation is recorded per task, and
the scene geometry/placement is the platform-independent truth.

Usage::

    .rwvenv/Scripts/python.exe tools/robotwin2_worlds.py --all
    .rwvenv/Scripts/python.exe tools/robotwin2_worlds.py --task robotwin_2_0_adjust_bottle-i00
    .rwvenv/Scripts/python.exe tools/robotwin2_worlds.py --check-assets
"""

from __future__ import annotations

from efe_import.paths import discover_repo_root

import argparse
import json
import os
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = discover_repo_root()
STAGE = ROOT / ".efe_stage"
RW_ROOT = STAGE / "robotwin2_base_root" / "opt" / "RoboTwin"
UPSTREAM = ROOT / "data" / "efe" / "upstream" / "tasks" / "robotwin-2"
OUT = ROOT / "assets" / "robotwin2"
WORLDS = OUT / "worlds"
ASSETS = OUT / "assets"

EMBODIMENTS_SRC = RW_ROOT / "assets" / "embodiments"


def _kill_openvr_processes() -> None:
    """Legacy no-op: OpenVR is now blocked at load time by the
    ``openvr_api.dll`` shadow stub next to the export venv's python.exe
    (tools/robotwin2_stubs/openvr_stub.c), so SteamVR is never started."""
    return None


def boot() -> None:
    """Windows export host setup (see module docstring)."""
    os.environ["ROBOTWIN_ROOT"] = str(RW_ROOT)
    # svulkan2 statically links the OpenVR client; VR_Init would locate
    # SteamVR via the path registry and start vrserver/vrmonitor on every
    # renderer init.  Pointing the registry override at a nonexistent path
    # makes init fail fast with no spawn (verified: zero vr processes).
    os.environ["VR_PATHREG_OVERRIDE"] = str(ROOT / ".efe_stage" / "no_vr_runtime")
    os.chdir(RW_ROOT)
    for path in (str(ROOT / "tools" / "robotwin2_stubs"), "."):
        if path not in sys.path:
            sys.path.insert(0, path)

    import numpy as np
    import envs.robot.robot as rw_robot

    class _NoPlanner:
        """Planning-free stand-in (gripper interpolation replicated)."""

        def __init__(self, *a, **k):
            pass

        def plan_grippers(self, now_val, target_val):
            num_step = 200
            dis = target_val - now_val
            return {
                "num_step": num_step,
                "per_step": dis / num_step,
                "result": np.linspace(now_val, target_val, num_step),
            }

        def __getattr__(self, name):
            raise RuntimeError(
                f"planner stub: {name} needs real motion planning "
                "(curobo/mplib are Linux-GPU only)"
            )

    rw_robot.CuroboPlanner = _NoPlanner


def _load_rcb(task_dir: Path):
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        f"rcb_traj_{task_dir.parent.name}", task_dir / "environment" / "sim" / "rcb_traj.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    original = module.Session.reset

    def tolerant_reset(self):
        try:
            original(self)
        except RuntimeError as error:
            self._hash_deviation = str(error)

    module.Session.reset = tolerant_reset
    return module


def _inventory_tasks() -> list[str]:
    data = json.loads((ROOT / "data" / "efe" / "tasks" / "robotwin-2.json").read_text(encoding="utf-8"))
    return [t["name"] for t in data["tasks"]]


def _task_dir(task_name: str) -> Path:
    return UPSTREAM / f"{task_name}-standard"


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


def _dump_object_articulation(
    articulation, worldbody, asset, task_name: str, qpos_parts: list
) -> None:
    """Dump a non-robot articulation (laptop/microwave/stapler/switch) as
    an MJCF kinematic tree with its frozen qpos appended to qpos_parts."""
    import numpy as np

    name = articulation.get_name() or f"articulation_{len(qpos_parts)}"
    links = articulation.get_links()
    joints = articulation.get_joints()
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
        nonlocal qpos
        pose = link.get_pose()
        pos = [float(v) for v in pose.get_p()]
        quat = _quat_wxyz_to_xyzw([float(v) for v in pose.get_q()])
        body = _sub(parent_el, "body", name=f"{name}_{link.get_name()}", pos=pos, quat=quat)
        joint = link_joint.get(link)
        movable = joint is not None and (
            active_names is None or (joint.get_name() or "") in active_names
        )
        if movable:
            jname = joint.get_name() or f"{name}_j"
            mj = _sub(body, "joint", name=jname)
            axis = None
            try:
                axis = [float(v) for v in joint.get_axis()]
            except Exception:
                axis = None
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
                mj.set("range", f"{float(limits[0][0]):.8g} {float(limits[0][1]):.8g}")
            if axis is not None:
                mj.set("axis", " ".join(f"{v:.6g}" for v in axis))
            if qpos:
                value = qpos.pop(0)
                qpos_parts.append(np.array([value], dtype=np.float64))
        entity = link.get_entity()
        if entity is not None:
            rigid = next(
                (
                    c
                    for c in entity.get_components()
                    if "Physx" in type(c).__name__ and hasattr(c, "get_mass")
                ),
                None,
            )
            if rigid is not None:
                mass_fn = getattr(rigid, "get_mass", None)
                if mass_fn is not None:
                    mass = float(mass_fn())
                    if mass > 1e-6:
                        inertial = _sub(body, "inertial", mass=mass, pos=[0.0, 0.0, 0.0])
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
                            if diag and len(diag) == 3 and all(
                                v > 1e-12 for v in diag
                            ):
                                inertial.set(
                                    "diaginertia",
                                    " ".join(f"{v:.8g}" for v in diag),
                                )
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
                                float(shape.get_half_height()),
                            ],
                            pos=spos,
                            quat=squat,
                            rgba=[0.7, 0.7, 0.75, 1],
                        )
                    else:
                        mesh_name = f"{task_name}_{name}_{link.get_name()}_{len(qpos_parts)}"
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
    if not inst_path.is_file():
        raise FileNotFoundError(f"instance.json missing: {inst_path}")
    inst = json.loads(inst_path.read_text(encoding="utf-8"))
    boot()
    rcb = _load_rcb(task_dir)
    session = rcb.Session(inst["task"], instance=str(inst_path))
    scene = session.env.scene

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
    mesh_index = 0
    n_dynamic = 0
    for entity in scene.get_all_actors():
        pose = entity.get_pose()
        pos = [float(v) for v in pose.get_p()]
        quat = _quat_wxyz_to_xyzw([float(v) for v in pose.get_q()])
        components = entity.get_components()
        rigid = next(
            (
                c
                for c in components
                if "PhysxRigid" in type(c).__name__
            ),
            None,
        )
        if rigid is None:
            continue
        shapes = rigid.get_collision_shapes()
        if not shapes:
            continue
        dynamic = "Dynamic" in type(rigid).__name__
        holder = (
            _sub(worldbody, "body", name=entity.get_name() or f"actor_{mesh_index}", pos=pos, quat=quat)
            if dynamic
            else worldbody
        )
        if dynamic:
            _sub(holder, "freejoint", name=f"{entity.get_name()}_freej")
            n_dynamic += 1
            # Explicit mass/inertia from PhysX: thin-shelled meshes would
            # otherwise compile to near-zero mass (mjMINVAL rejection).
            mass_fn = getattr(rigid, "get_mass", None)
            inertia_fn = getattr(rigid, "get_inertia", None)
            com_fn = getattr(rigid, "get_cmass_local_pose", None)
            if mass_fn is not None:
                mass = float(mass_fn())
                if mass > 1e-6:
                    inertial = _sub(holder, "inertial", mass=mass, pos=[0.0, 0.0, 0.0])
                    if com_fn is not None:
                        try:
                            com = com_fn()
                            inertial.set(
                                "pos",
                                " ".join(f"{float(v):.8g}" for v in com.get_p()),
                            )
                        except (AttributeError, TypeError):
                            pass
                    if inertia_fn is not None:
                        try:
                            diag = [float(v) for v in inertia_fn()]
                        except (TypeError, ValueError):
                            diag = None
                        if diag and len(diag) == 3 and all(
                            v > 1e-12 for v in diag
                        ):
                            inertial.set(
                                "diaginertia",
                                " ".join(f"{v:.8g}" for v in diag),
                            )
        mass = getattr(rigid, "get_mass", lambda: None)()
        for shape in shapes:
            local = shape.get_local_pose()
            spos = [float(v) for v in local.get_p()]
            squat = _quat_wxyz_to_xyzw([float(v) for v in local.get_q()])
            stype = type(shape).__name__
            common = dict(pos=spos if dynamic else None, quat=squat if dynamic else None)
            if "Plane" in stype:
                continue  # the MJCF carries its own ground plane
            if "Box" in stype:
                half = shape.get_half_size() if hasattr(shape, "get_half_size") else [0.01] * 3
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
                    size=[float(shape.get_radius()), float(shape.get_half_height())],
                    rgba=[0.7, 0.7, 0.75, 1],
                    **common,
                )
            else:  # convex mesh (and any future kinds): extract vertices
                name = f"{task_name}_{entity.get_name() or mesh_index}_{mesh_index}"
                rel = _write_stl(
                    name,
                    shape.get_vertices(),
                    shape.get_triangles(),
                    shape.get_scale() if hasattr(shape, "get_scale") else 1.0,
                )
                _sub(asset, "mesh", name=name, file=rel)
                _sub(
                    holder,
                    "geom",
                    type="mesh",
                    mesh=name,
                    rgba=[0.7, 0.7, 0.75, 1],
                    **common,
                )
                mesh_index += 1
        if dynamic:
            qpos_parts.append(np.array([*pos, *quat], dtype=np.float64))

    # Articulations: the ALOHA-AgileX robot (ARX5 arm signature) keeps the
    # name-based robot dump; every OTHER articulation is an articulated
    # OBJECT (laptop, microwave, stapler, switch) and is dumped into the
    # world as a kinematic tree with its frozen qpos.
    robot_qpos_names: list[str] = []
    robot_qpos_values: list[float] = []
    articulations = scene.get_all_articulations()
    for articulation in articulations:
        joints = articulation.get_joints()
        joint_names = [joint.get_name() or "" for joint in joints]
        is_robot = any(
            marker in joint_names for marker in ("fl_joint1", "fr_joint1")
        )
        if is_robot:
            qpos = articulation.get_qpos()
            for joint, value in zip(joints, qpos):
                robot_qpos_names.append(
                    f"{articulation.get_name() or 'arm'}/{joint.get_name()}"
                )
                robot_qpos_values.append(float(value))
            continue
        _dump_object_articulation(
            articulation, worldbody, asset, task_name, qpos_parts
        )

    WORLDS.mkdir(parents=True, exist_ok=True)
    header = (
        f"<!-- RoboTwin-2 {task_name}: dumped from the built SAPIEN scene by "
        f"tools/robotwin2_worlds.py (robot excluded; applied via URDF at "
        f"runtime). -->\n"
    )
    (WORLDS / f"{task_name}.xml").write_text(
        header + ET.tostring(mujoco, encoding="unicode"), encoding="utf-8"
    )
    world_qpos = np.concatenate(qpos_parts) if qpos_parts else np.zeros(0)
    np.save(WORLDS / f"{task_name}.qpos.npy", world_qpos)
    np.save(WORLDS / f"{task_name}.qvel.npy", np.zeros(len(world_qpos)))
    robot_qpos = np.asarray(robot_qpos_values, dtype=np.float64)
    np.save(WORLDS / f"{task_name}.robot_qpos.npy", robot_qpos)

    meta = {
        "benchmark": "robotwin-2",
        "task": inst.get("task"),
        "seed": inst.get("seed"),
        "embodiment": inst.get("embodiment"),
        "expected_state_sha": inst.get("state_sha"),
        "rebuilt_state_sha": getattr(session, "expected_sha", None),
        "hash_deviation": getattr(session, "_hash_deviation", None),
        "fidelity": (
            "structural: PhysX-CPU state differs across hosts and the arm "
            "planner is a no-op on this host; scene geometry and placement "
            "are the platform-independent truth; robot joints applied by "
            "name from robot_qpos.npy to the mirrored URDF embodiment"
        ),
        "robot_urdf": "assets/robotwin2/embodiments/aloha-agilex/urdf/arx5_description_isaac.urdf",
        "robot_qpos_names": robot_qpos_names,
        "nq_world": int(len(world_qpos)),
        "nq_robot": int(len(robot_qpos)),
        "n_dynamic_actors": n_dynamic,
        "n_meshes": mesh_index,
    }
    (WORLDS / f"{task_name}.meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return (
        f"{task_name}: world_nq={len(world_qpos)} robot_nq={len(robot_qpos)} "
        f"dyn={n_dynamic} meshes={mesh_index} "
        f"dev={'yes' if getattr(session, '_hash_deviation', None) else 'no'}"
    )


def copy_embodiments() -> int:
    """Mirror the ALOHA-AgileX embodiment for runtime URDF loading."""
    src = EMBODIMENTS_SRC / "aloha-agilex"
    if not src.is_dir():
        raise FileNotFoundError(f"embodiment missing: {src}")
    dest = OUT / "embodiments" / "aloha-agilex"
    if dest.is_dir():
        shutil.rmtree(dest)
    shutil.copytree(src, dest)
    count = sum(1 for p in dest.rglob("*") if p.is_file())
    return count


def check_assets() -> int:
    import numpy as np

    problems: list[str] = []
    for name in _inventory_tasks():
        for suffix in (".xml", ".qpos.npy", ".qvel.npy", ".robot_qpos.npy", ".meta.json"):
            if not (WORLDS / f"{name}{suffix}").is_file():
                problems.append(f"missing: {name}{suffix}")
        qpos_path = WORLDS / f"{name}.qpos.npy"
        if qpos_path.is_file():
            q = np.load(qpos_path)
            if q.ndim != 1 or q.shape[0] % 7 != 0:
                problems.append(f"world qpos shape {q.shape} bad for {name}")
        meta_path = WORLDS / f"{name}.meta.json"
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if not meta.get("robot_qpos_names"):
                problems.append(f"robot qpos names missing in {meta_path}")
    for problem in problems:
        print(f"ERROR {problem}")
    if not problems:
        print(f"OK {len(_inventory_tasks())} robotwin-2 world packs present")
    return 1 if problems else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--task")
    ap.add_argument("--check-assets", action="store_true")
    ap.add_argument("--copy-embodiments", action="store_true")
    args = ap.parse_args()
    if args.check_assets:
        return check_assets()
    if args.copy_embodiments:
        print(f"[embodiments] copied {copy_embodiments()} files")
        return 0
    names = _inventory_tasks() if args.all else [args.task]
    if not names or names == [None]:
        ap.error("--all, --task or --check-assets required")
    copy_embodiments()
    failures = 0
    for name in names:
        if (
            (WORLDS / f"{name}.xml").is_file()
            and (WORLDS / f"{name}.meta.json").is_file()
            and (WORLDS / f"{name}.robot_qpos.npy").is_file()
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
