#!/usr/bin/env python3
"""Export the RoboPaint EFE suite to whole-world MJCF packs.

RoboPaint runs on ManiSkill 3.0.1 / SAPIEN 3.0.3 (PhysX CPU) — there is no
MJCF to capture.  But its drawing-table scene is fully parameterised by
``instance.json`` (sheets, plate, paint wells, robot base/qpos), so this
tool generates one whole-world MJCF per task directly from those facts:

* table + scored/practice sheets (boxes sized ``rows/cols * px_m``),
* paint plate + per-well cylinders (positions/radii/colours from the
  instance's ``wells`` block),
* the Franka Panda (grafted from the repo's vlabench MJCF mirror) at
  ``robot_base`` holding a slim brush cylinder at the TCP.

The frozen start state is ``robot_qpos`` (arm) + open gripper — no
upstream simulation is needed to reproduce it, so the export is fully
deterministic.  Brush-medium physics (libmypaint strokes / calligraphy
models) and the picture scorer are the verdict layer and do not live in
the static world; they are bridged in Phase 2 (same pattern as the other
suites' ``*_verdict`` conditions).

Usage::

    uv run python tools/robopaint_worlds.py --all
    uv run python tools/robopaint_worlds.py --task robopaint-acrylic-applesoranges-i00
    uv run python tools/robopaint_worlds.py --check-assets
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
UPSTREAM = ROOT / "data" / "efe" / "upstream" / "tasks" / "robopaint"
OUT = ROOT / "assets" / "robopaint"
WORLDS = OUT / "worlds"

#: Franka MJCF graft source (repo mirror, MIT-provenance per vlabench).
FRANKA_MJCF = ROOT / "assets" / "vlabench" / "robots" / "franka_emika_panda" / "panda.xml"

#: Sheet thickness under the instance's top-surface z (ManiSkill's sheet
#: body is a thin box; the exact thickness is not in the instance).
SHEET_THICKNESS = 0.002

#: Brush tool: bristle + handle approximation mounted at the TCP.
BRUSH_HANDLE_LEN = 0.12
BRUSH_RADIUS = 0.004


def _inventory_tasks() -> list[str]:
    data = json.loads((ROOT / "data" / "efe" / "tasks" / "robopaint.json").read_text(encoding="utf-8"))
    return [t["name"] for t in data["tasks"]]


def _task_dir(task_name: str) -> Path:
    return UPSTREAM / f"{task_name}-standard"


def _instance(task_name: str) -> dict:
    path = _task_dir(task_name) / "environment" / "sim" / "instance.json"
    if not path.is_file():
        raise FileNotFoundError(f"instance.json missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _sub(parent: ET.Element, tag: str, **attrs: object) -> ET.Element:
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


def _graft_franka(mujoco: ET.Element, worldbody: ET.Element, robot_base: list[float]) -> int:
    """Inline the vlabench Franka (defaults/assets/worldbody/actuators).

    MuJoCo requires document-wide-unique default class names, so panda's
    nested ``visual``/``collision`` classes are renamed before grafting
    and every class reference inside the grafted subtree is rewritten to
    match.  Mesh/material file references are rewritten to the vlabench
    mirror (``../vlabench/...`` relative to the worlds directory).
    """
    tree = ET.parse(FRANKA_MJCF)
    franka = tree.getroot()
    franka_dir = FRANKA_MJCF.parent
    compiler = franka.find("compiler")
    meshdir = compiler.get("meshdir") if compiler is not None else None
    rename = {"visual": "panda_visual", "collision": "panda_collision"}

    def _fix_paths(section: ET.Element | None) -> None:
        if section is None:
            return
        for el in section.iter():
            file_attr = el.get("file")
            if file_attr:
                src = (franka_dir / meshdir / file_attr).resolve() if meshdir else (
                    franka_dir / file_attr
                ).resolve()
                try:
                    rel = src.relative_to(WORLDS.resolve().parent.parent)
                    el.set("file", str(Path("..") / ".." / rel))
                except ValueError:
                    pass

    def _rewrite_class_refs(section: ET.Element | None) -> None:
        if section is None:
            return
        for el in section.iter():
            cls = el.get("class")
            if cls in rename:
                el.set("class", rename[cls])

    src_default = franka.find("default")
    if src_default is not None:
        for el in src_default.iter("default"):
            name = el.get("class")
            if name in rename:
                el.set("class", rename[name])
        target_default = mujoco.find("default")
        if target_default is None:
            target_default = ET.SubElement(mujoco, "default")
        for d in src_default.findall("default"):
            target_default.append(d)

    src_asset = franka.find("asset")
    if src_asset is not None:
        _fix_paths(src_asset)
        target_asset = mujoco.find("asset")
        if target_asset is None:
            target_asset = ET.SubElement(mujoco, "asset")
        for el in list(src_asset):
            target_asset.append(el)

    base = _sub(worldbody, "body", name="robot_base", pos=robot_base)
    src_worldbody = franka.find("worldbody")
    if src_worldbody is not None:
        for child in list(src_worldbody):
            if child.tag == "body":
                base.append(child)
    _rewrite_class_refs(base)

    for tag in ("actuator", "tendon", "equality", "contact", "sensor"):
        section = franka.find(tag)
        if section is not None and len(section):
            _rewrite_class_refs(section)
            target = mujoco.find(tag)
            if target is None:
                target = ET.SubElement(mujoco, tag)
            for el in list(section):
                target.append(el)

    n_arm = 0
    arm_names = {f"joint{i}" for i in range(1, 8)}
    for joint in base.iter("joint"):
        if (joint.get("name") or "") in arm_names:
            n_arm += 1
    if n_arm != 7:
        raise RuntimeError(f"expected 7 panda arm joints, grafted {n_arm}")
    flange = None
    for body in base.iter("body"):
        if (body.get("name") or "") == "link7":
            flange = body
            break
    if flange is not None:
        brush = _sub(flange, "body", name="brush", pos=[0.0, 0.0, 0.103])
        _sub(
            brush,
            "geom",
            type="cylinder",
            size=[BRUSH_RADIUS, BRUSH_HANDLE_LEN],
            pos=[0.0, 0.0, BRUSH_HANDLE_LEN / 2 + 0.015],
            rgba=[0.3, 0.2, 0.1, 1],
            contype=0,
            conaffinity=0,
            group=2,
        )
    return n_arm


def generate(task_name: str) -> str:
    inst = _instance(task_name)
    sheets = inst["sheets"]
    wells = inst["wells"]
    qpos = [float(v) for v in inst["robot_qpos"]]
    base_pos = [float(v) for v in inst["robot_base"]]

    mujoco = ET.Element("mujoco", model=task_name)
    _sub(mujoco, "compiler", angle="radian")
    default = _sub(mujoco, "default")
    visual_default = _sub(default, "default", **{"class": "visual"})
    _sub(visual_default, "geom", contype=0, conaffinity=0)
    opt = ET.SubElement(mujoco, "option")
    opt.set("timestep", f"{1.0 / float(inst['sim_hz']):.6g}")

    asset = ET.SubElement(mujoco, "asset")
    worldbody = ET.SubElement(mujoco, "worldbody")

    # Table: sheets' top z minus sheet thickness is the working surface.
    main = next(s for s in sheets if s.get("scored"))
    top_z = float(main["z"])
    table_top = top_z - SHEET_THICKNESS
    _sub(
        worldbody,
        "geom",
        name="table",
        type="box",
        size=[0.6, 0.45, table_top],
        pos=[0.0, 0.0, table_top],
        rgba=[0.55, 0.5, 0.45, 1],
    )

    # Sheets.
    for sheet in sheets:
        w = sheet["cols"] * sheet["px_m"]
        h = sheet["rows"] * sheet["px_m"]
        cx, cy = sheet["center_xy"]
        _sub(
            worldbody,
            "geom",
            name=f"sheet_{sheet['name']}",
            type="box",
            size=[w / 2, h / 2, SHEET_THICKNESS / 2],
            pos=[cx, cy, top_z - SHEET_THICKNESS / 2],
            rgba=[0.96, 0.96, 0.94, 1],
        )

    # Paint plate + wells.
    pcx, pcy = wells["plate_center_xy"]
    phx, phy = wells["plate_half_size"][0], wells["plate_half_size"][1]
    plate_top = float(wells["plate_top_z"])
    _sub(
        worldbody,
        "geom",
        name="paint_plate",
        type="box",
        size=[phx, phy, (plate_top - table_top) / 2],
        pos=[pcx, pcy, (plate_top + table_top) / 2],
        rgba=[0.85, 0.85, 0.88, 1],
    )
    for well in wells["wells"]:
        wx, wy = well["center_xy"]
        r = float(well["radius_m"])
        rgb = well["rgb"]
        surface = float(wells["surface_z"])
        _sub(
            worldbody,
            "geom",
            name=f"well_{well['name']}",
            type="cylinder",
            size=[r, max(surface - plate_top, 0.001)],
            pos=[wx, wy, plate_top + max(surface - plate_top, 0.001) / 2],
            rgba=[*rgb, 1.0],
        )

    # Robot + brush.
    _graft_franka(mujoco, worldbody, base_pos)

    xml_text = ET.tostring(mujoco, encoding="unicode")
    header = (
        f"<!-- RoboPaint {task_name}: generated from instance.json by "
        f"tools/robopaint_worlds.py (spec-level port; brush/score physics "
        f"are Phase 2). -->\n"
    )
    WORLDS.mkdir(parents=True, exist_ok=True)
    xml_path = WORLDS / f"{task_name}.xml"
    xml_path.write_text(header + xml_text, encoding="utf-8")

    # Compile once to learn the true DOF layout, then emit the frozen
    # state (arm = robot_qpos, fingers half-open, everything else zero)
    # and a documenting keyframe.
    import mujoco as mj
    import numpy as np

    spec = mj.MjSpec.from_file(str(xml_path))
    model = spec.compile()
    arm = {f"joint{i}": qpos[i] for i in range(min(7, len(qpos)))}
    qpos_full = np.zeros(model.nq, dtype=np.float64)
    for i in range(model.njnt):
        name = model.joint(i).name
        if name in arm:
            qpos_full[model.jnt_qposadr[i]] = arm[name]
        elif name.startswith("finger_joint"):
            qpos_full[model.jnt_qposadr[i]] = 0.04
    np.save(WORLDS / f"{task_name}.qpos.npy", qpos_full)
    np.save(WORLDS / f"{task_name}.qvel.npy", np.zeros(model.nv))

    keyframe = ET.SubElement(mujoco, "keyframe")
    key = ET.SubElement(keyframe, "key", name="frozen", ctrl="0 0 0 0 0 0 0")
    key.set("qpos", " ".join(f"{v:.8g}" for v in qpos_full))
    xml_path.write_text(header + ET.tostring(mujoco, encoding="unicode"), encoding="utf-8")

    target_src = _task_dir(task_name) / "environment" / "sim" / "target.png"
    if target_src.is_file():
        shutil.copyfile(target_src, WORLDS / f"{task_name}.target.png")

    meta = {
        "benchmark": "robopaint",
        "family": inst.get("family"),
        "medium": inst.get("medium"),
        "task": inst.get("task"),
        "sheets": sheets,
        "wells": {
            "plate_center_xy": wells["plate_center_xy"],
            "plate_half_size": wells["plate_half_size"],
            "plate_top_z": wells["plate_top_z"],
            "surface_z": wells["surface_z"],
            "wells": wells["wells"],
        },
        "robot_qpos": qpos,
        "robot_base": base_pos,
        "control_hz": inst.get("control_hz"),
        "sim_hz": inst.get("sim_hz"),
        "max_steps": inst.get("max_steps"),
        "brush": {k: v for k, v in (inst.get("brush") or {}).items() if k != "preset_json"},
        "success": (inst.get("target") or {}).get("success"),
        "truth_sha": (inst.get("target") or {}).get("truth_sha"),
        "nq": int(model.nq),
        "nv": int(model.nv),
        "fidelity": (
            "spec: scene generated from instance.json facts (sheets/plate/"
            "wells/robot); table thickness, brush tool shape and gripper "
            "posture are declared approximations; brush-medium physics and "
            "picture scoring are the Phase 2 verdict bridge"
        ),
    }
    (WORLDS / f"{task_name}.meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return f"{task_name}: nq={len(qpos_full)} wells={len(wells['wells'])} sheets={len(sheets)}"


def check_assets() -> int:
    import numpy as np

    problems: list[str] = []
    names = _inventory_tasks()
    for name in names:
        for suffix in (".xml", ".qpos.npy", ".qvel.npy", ".meta.json"):
            if not (WORLDS / f"{name}{suffix}").is_file():
                problems.append(f"missing: {name}{suffix}")
        if not (WORLDS / f"{name}.target.png").is_file():
            # some media (calligraphy) ship no png target — informational
            if not (_task_dir(name) / "environment" / "sim" / "target.png").is_file():
                print(f"NOTE {name}: no target.png upstream (non-png target)")
        qpos_path = WORLDS / f"{name}.qpos.npy"
        if qpos_path.is_file():
            q = np.load(qpos_path)
            if q.ndim != 1 or q.shape[0] < 7:
                problems.append(f"qpos shape {q.shape} bad for {name}")
    for problem in problems:
        print(f"ERROR {problem}")
    if not problems:
        print(f"OK {len(names)} robopaint world packs present")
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
        ap.error("--all or --task required")
    failures = 0
    for name in names:
        try:
            print(f"[export] {generate(name)}")
        except Exception as error:  # noqa: BLE001 - report and continue
            print(f"[export] {name}: FATAL {type(error).__name__}: {error}")
            import traceback

            traceback.print_exc()
            failures += 1
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
