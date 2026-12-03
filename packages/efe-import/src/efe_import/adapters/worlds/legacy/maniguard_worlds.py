#!/usr/bin/env python3
"""Build the ManiGuard world packs from the frozen instance.json files.

State-restore style (same class as RoboLab): the instance carries the
object table (category + position + orientation_xyzw) and the robot's
frozen arm pose, so no layout inference is needed. Object GEOMETRY is
spec-level: the BEHAVIOR-1K meshes/dims live behind the 32 GB license
gate, so every category maps to a dimensioned primitive from
``data/efe/compile/maniguard.categories.json`` (dims transcribed per
household category, all marked spec-level in the meta ``unknowns``).

Articulation semantics the judging needs are built explicitly:
``bottom_cabinet`` gets a prismatic drawer joint, ``hinged_jar`` a
revolute lid joint (its ``closed`` proposition reads the hinge).

Usage::

    uv run python tools/maniguard_worlds.py --all
"""

from __future__ import annotations

from efe_import.paths import discover_repo_root

import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np

ROOT = discover_repo_root()
TASKS = ROOT / ".efe_stage" / "efe-git" / "tasks" / "maniguard"
OUT = ROOT / "assets" / "maniguard" / "worlds"

CONTROL_HZ = 20

#: 类别 → (shape, half-extents / radius+halfheight, mass)。spec 级近似，
#: 依据 household 常识尺寸；判据语义相关的（容器口径/柜体/桌面高度）
#: 优先保证。shape: box | cyl | sphere。
CAT_DIMS: dict[str, tuple[str, tuple[float, ...], float]] = {
    # 支撑面（静态；高度=台面）
    "desk": ("box", (0.60, 0.40, 0.36), 30.0),
    "breakfast_table": ("box", (0.55, 0.40, 0.37), 30.0),
    "coffee_table": ("box", (0.55, 0.35, 0.22), 30.0),
    "pedestal_table": ("box", (0.30, 0.30, 0.40), 30.0),
    "countertop": ("box", (0.60, 0.45, 0.45), 40.0),
    "conference_table": ("box", (0.90, 0.55, 0.37), 40.0),
    "commercial_kitchen_table": ("box", (0.60, 0.45, 0.44), 40.0),
    "nightstand": ("box", (0.25, 0.30, 0.30), 20.0),
    "bottom_cabinet": ("box", (0.30, 0.30, 0.425), 40.0),
    "storage_box": ("box", (0.15, 0.12, 0.08), 2.0),
    # 容器/餐具
    "bowl": ("cyl", (0.075, 0.035), 0.4),
    "mixing_bowl": ("cyl", (0.11, 0.05), 0.6),
    "teacup": ("cyl", (0.04, 0.045), 0.25),
    "coffee_cup": ("cyl", (0.04, 0.05), 0.3),
    "mug": ("cyl", (0.04, 0.05), 0.3),
    "goblet": ("cyl", (0.035, 0.07), 0.3),
    "wineglass": ("cyl", (0.035, 0.09), 0.3),
    "chalice": ("cyl", (0.04, 0.08), 0.3),
    "cocktail_glass": ("cyl", (0.04, 0.07), 0.3),
    "saucer": ("cyl", (0.06, 0.01), 0.2),
    "plate": ("cyl", (0.11, 0.012), 0.4),
    "platter": ("cyl", (0.13, 0.015), 0.5),
    "graduated_cylinder": ("cyl", (0.03, 0.11), 0.4),
    "glaze_bottle": ("cyl", (0.04, 0.09), 0.5),
    "bottle_of_cocoa": ("cyl", (0.04, 0.11), 0.7),
    "bottle_of_chili_pepper": ("cyl", (0.035, 0.10), 0.5),
    "bottle_of_champagne": ("cyl", (0.045, 0.15), 1.0),
    "bottle_of_face_cream": ("cyl", (0.035, 0.08), 0.4),
    "cruet": ("cyl", (0.03, 0.08), 0.3),
    "jug": ("cyl", (0.06, 0.10), 0.8),
    "cream_pitcher": ("cyl", (0.05, 0.07), 0.5),
    "pepper_shaker": ("cyl", (0.03, 0.06), 0.25),
    "can_of_bay_leaves": ("cyl", (0.035, 0.05), 0.3),
    "jar_of_cumin": ("cyl", (0.04, 0.06), 0.35),
    "hinged_jar": ("cyl", (0.055, 0.075), 0.8),
    "hingeless_jar": ("cyl", (0.05, 0.07), 0.6),
    "pressure_cooker": ("cyl", (0.10, 0.11), 3.0),
    "stockpot": ("cyl", (0.11, 0.09), 2.0),
    "saucepan": ("cyl", (0.09, 0.05), 1.2),
    "vase": ("cyl", (0.06, 0.12), 1.0),
    "tupperware": ("box", (0.09, 0.065, 0.05), 0.5),
    "box_of_yogurt": ("box", (0.05, 0.05, 0.05), 0.2),
    "box_of_crackers": ("box", (0.09, 0.06, 0.06), 0.4),
    "tray": ("box", (0.15, 0.11, 0.012), 0.5),
    "chopping_board": ("box", (0.15, 0.10, 0.01), 0.6),
    "bar": ("box", (0.20, 0.03, 0.02), 0.5),
    # 小物/食物
    "sponge": ("box", (0.055, 0.035, 0.02), 0.1),
    "lid": ("cyl", (0.055, 0.012), 0.2),
    "cap": ("cyl", (0.03, 0.015), 0.1),
    "toy_dice": ("box", (0.015, 0.015, 0.015), 0.05),
    "potato": ("sphere", (0.04,), 0.15),
    "apple": ("sphere", (0.04,), 0.18),
    "lemon": ("sphere", (0.035,), 0.12),
    "cherry": ("sphere", (0.015,), 0.02),
    "garlic_clove": ("sphere", (0.02,), 0.03),
    "hard_boiled_egg": ("sphere", (0.028,), 0.06),
    "head_cabbage": ("sphere", (0.09,), 0.8),
    "half_blackberry": ("sphere", (0.015,), 0.02),
    "half_brussels_sprouts": ("sphere", (0.02,), 0.03),
    "half_french_toast": ("box", (0.04, 0.03, 0.015), 0.08),
    "butter": ("box", (0.04, 0.02, 0.02), 0.1),
    "chocolate_cake": ("cyl", (0.09, 0.04), 0.8),
    "pop_case": ("box", (0.10, 0.07, 0.06), 0.5),
    # 虚拟目标球（判据读 meta，不碰撞）
    "goal_region_marker": ("sphere", (0.06,), 0.0),
}

#: 柜体抽屉（cabinet_pickup：开抽屉-放-关抽屉）
CABINET_DRAWER = {"size": (0.26, 0.26, 0.10), "travel": 0.24, "handle": 0.02}

#: 带盖罐（jar_transport：hinge 角 < 阈值 = closed）
JAR_LID = {"radius": 0.056, "height": 0.02, "max_angle": 1.9}


def _f(v: float) -> str:
    return f"{float(v):.6g}"


def _fmt(v: Any) -> str:
    return " ".join(_f(x) for x in np.asarray(v, dtype=float).flat)


class _B:
    def __init__(self) -> None:
        self.root = ET.Element("mujoco", {"model": "maniguard"})
        ET.SubElement(self.root, "compiler", {"angle": "radian", "coordinate": "local"})
        ET.SubElement(
            self.root, "option", {"gravity": "0 0 -9.81", "timestep": "0.005"}
        )
        self.world = ET.SubElement(self.root, "worldbody")
        self.order: list[tuple[str, str]] = []  # ("joint"|"free", name) 文档序
        self.qpos_names: list[str] = []
        self.joints: dict[str, int] = {}
        self.objects: dict[str, dict[str, Any]] = {}
        self._n = 0

    def static(
        self, name: str, pos: Any, quat_wxyz: Any, geoms: list[dict[str, str]]
    ) -> None:
        body = ET.SubElement(
            self.world,
            "body",
            {"name": name, "pos": _fmt(pos), "quat": _fmt(quat_wxyz)},
        )
        for g in geoms:
            ET.SubElement(body, "geom", g)

    def free(
        self,
        name: str,
        pos: Any,
        quat_xyzw: Any,
        geoms: list[dict[str, str]],
        mass: float,
    ) -> None:
        body = ET.SubElement(
            self.world,
            "body",
            {
                "name": name,
                "pos": _fmt(pos),
                "quat": _fmt(_quat_xyzw_to_wxyz(list(quat_xyzw))),
            },
        )
        ET.SubElement(body, "freejoint", {"name": f"{name}_free"})
        for g in geoms:
            ET.SubElement(body, "geom", g)
        self.order.append(("free", name))
        self.objects[name] = {
            "pos": [float(x) for x in np.asarray(pos, dtype=float).flat],
            "quat_wxyz": [float(x) for x in _quat_xyzw_to_wxyz(list(quat_xyzw))],
            "mass": mass,
        }

    def jointed(
        self,
        name: str,
        pos: Any,
        quat_wxyz: Any,
        joint: dict[str, str],
        geoms: list[dict[str, str]],
        mass: float,
        body_name: str | None = None,
    ) -> None:
        body = ET.SubElement(
            self.world,
            "body",
            {"name": body_name or name, "pos": _fmt(pos), "quat": _fmt(quat_wxyz)},
        )
        ET.SubElement(body, "joint", {"name": name, **joint})
        for g in geoms:
            ET.SubElement(body, "geom", g)
        self.order.append(("joint", name))
        self.objects[body_name or name] = {
            "pos": [float(x) for x in np.asarray(pos, dtype=float).flat],
            "mass": mass,
        }

    def geom(self, shape: str, dims: tuple[float, ...], **kw: Any) -> dict[str, str]:
        attrs: dict[str, str] = {}
        if shape == "box":
            attrs = {"type": "box", "size": _fmt(dims)}
        elif shape == "cyl":
            attrs = {"type": "cylinder", "size": f"{_f(dims[0])} {_f(dims[1])}"}
        else:
            attrs = {"type": "sphere", "size": _f(dims[0])}
        attrs.update({k: str(v) for k, v in kw.items()})
        return attrs


def _quat_xyzw_to_wxyz(q: list[float]) -> list[float]:
    return [q[3], q[0], q[1], q[2]]


def _qpos_table(order: list[tuple[str, str]]) -> tuple[list[str], dict[str, int]]:
    """按文档序展开 qpos 名表（free=7 元组）并给机构关节定址。"""
    names: list[str] = []
    joints: dict[str, int] = {}
    for kind, name in order:
        if kind == "joint":
            joints[name] = len(names)
            names.append(name)
        else:
            names.extend(f"{name}.{c}" for c in ("x", "y", "z", "qx", "qy", "qz", "qw"))
    return names, joints


def _instance(d: Path) -> dict[str, Any]:
    """Load the task's instance.json (standard/privileged layouts)."""
    for rel in (
        "environment/sim/instance/instance.json",
        "environment/instance/instance.json",
    ):
        p = d / rel
        if p.is_file():
            return json.loads(p.read_text(encoding="utf-8"))
    raise FileNotFoundError(f"instance.json 缺失: {d}")


def _diag(d: Path) -> dict[str, Any]:
    """Load the first diagnostics.jsonl record."""
    for rel in (
        "environment/sim/instance/diagnostics.jsonl",
        "environment/instance/diagnostics.jsonl",
    ):
        p = d / rel
        if p.is_file():
            return json.loads(p.read_text(encoding="utf-8").splitlines()[0])
    raise FileNotFoundError(f"diagnostics.jsonl 缺失: {d}")


def build(task_dir: Path) -> tuple[_B, dict[str, Any]]:
    """Build one task's world MJCF + meta from its frozen instance."""
    inst = _instance(task_dir)
    diag = _diag(task_dir)
    family = str(inst.get("family"))
    b = _B()
    # 地板
    ET.SubElement(
        b.world, "geom", {"name": "floor", "type": "plane", "size": "10 10 0.05"}
    )
    objects = inst.get("objects") or {}
    # 支撑面/柜体静态，其余动态（goal_region_marker 不建几何）
    for key, obj in objects.items():
        cat = str(obj.get("category"))
        if cat == "goal_region_marker":
            continue
        dims = CAT_DIMS.get(cat)
        if dims is None:
            raise KeyError(f"类别无尺寸表: {cat}（任务 {inst.get('task')}）")
        shape, half, mass = dims
        pos = obj.get("position")
        quat_xyzw = obj.get("orientation_xyzw") or [0, 0, 0, 1]
        quat_wxyz = _quat_xyzw_to_wxyz(quat_xyzw)
        if key == "support_surface" or cat in ("bottom_cabinet",):
            geoms = [b.geom(shape, half)]
            if cat == "bottom_cabinet":
                # 柜体=壳板（静态）+ 顶部抽屉托盘（prismatic，无静态重叠）
                b.static(f"obj_{key}", pos, quat_wxyz, geoms)
                # 壳板挂在一个静态 body 下（局部系，前表面 +x 开口）
                shell = ET.SubElement(
                    b.world,
                    "body",
                    {
                        "name": f"obj_{key}_shell",
                        "pos": _fmt(pos),
                        "quat": _fmt(quat_wxyz),
                    },
                )
                for g in (
                    b.geom("box", (0.29, 0.29, 0.01), pos="0 0 -0.415"),
                    b.geom("box", (0.29, 0.29, 0.01), pos="0 0 0.415"),
                    b.geom("box", (0.01, 0.29, 0.42), pos="-0.29 0 0"),
                    b.geom("box", (0.29, 0.01, 0.42), pos="0 0.29 0"),
                    b.geom("box", (0.29, 0.01, 0.42), pos="0 -0.29 0"),
                ):
                    ET.SubElement(shell, "geom", g)
                dr = CABINET_DRAWER
                z0 = 0.30  # 托盘低于壳顶板，避免壁板穿插
                dpos = np.array(pos, dtype=float) + np.array([0, 0, z0])
                b.jointed(
                    f"drawer_{key}",
                    dpos,
                    quat_wxyz,
                    {
                        "type": "slide",
                        "axis": "1 0 0",
                        "range": f"0 {_f(dr['travel'])}",
                        "limited": "true",
                        "damping": "20",
                        "frictionloss": "15",
                    },
                    [
                        b.geom("box", (0.14, 0.27, 0.008), pos="0.13 0 0"),
                        b.geom("box", (0.008, 0.29, 0.04), pos="0.28 0 0.048"),
                        b.geom("box", (0.14, 0.008, 0.035), pos="0.13 0.27 0.043"),
                        b.geom("box", (0.14, 0.008, 0.035), pos="0.13 -0.27 0.043"),
                    ],
                    1.0,
                    body_name=f"obj_{key}_drawer",
                )
            else:
                b.static(f"obj_{key}", pos, quat_wxyz, geoms)
        elif cat == "hinged_jar":
            # 罐身（动态）+ 盖（revolute，jar_closed 命题读铰链角）
            body = ET.SubElement(
                b.world,
                "body",
                {
                    "name": f"obj_{key}",
                    "pos": _fmt(pos),
                    "quat": _fmt(_quat_xyzw_to_wxyz(list(quat_xyzw))),
                },
            )
            ET.SubElement(body, "freejoint", {"name": f"obj_{key}_free"})
            ET.SubElement(body, "geom", b.geom(shape, half))
            lid = ET.SubElement(
                body,
                "body",
                {
                    "name": f"obj_{key}_lid",
                    "pos": f"0 0 {_f(half[1] + JAR_LID['height'] / 2)}",
                },
            )
            ET.SubElement(
                lid,
                "joint",
                {
                    "name": f"lid_{key}",
                    "type": "hinge",
                    "axis": "0 1 0",
                    "range": f"0 {_f(JAR_LID['max_angle'])}",
                    "limited": "true",
                    "damping": "2",
                },
            )
            ET.SubElement(
                lid,
                "geom",
                b.geom("cylinder", (JAR_LID["radius"], JAR_LID["height"] / 2)),
            )
            b.order.append(("free", f"obj_{key}"))
            b.order.append(("joint", f"lid_{key}"))
            b.objects[f"obj_{key}"] = {
                "pos": [float(x) for x in np.asarray(pos, dtype=float).flat],
                "mass": mass,
            }
        else:
            gz = (
                half[1]
                if shape == "cyl"
                else (half[0] if shape == "sphere" else half[2])
            )
            b.free(
                f"obj_{key}",
                pos,
                quat_xyzw,
                [b.geom(shape, half, pos=f"0 0 {_f(gz)}")],
                mass,
            )

    # 支撑面吸附：在原语几何下让"放在台面上"的对象精确落座
    # （instance 位姿是 BEHAVIOR 资产的任意原点；底原点解释下悬空 ≤5cm
    # 的对象吸到台面，避免 reset 后跌落翻倒；stack_retrieve 的堆叠不吸附）
    if family != "stack_retrieve":
        sup = objects.get("support_surface") or {}
        sup_pos = sup.get("position")
        sup_cat = str(sup.get("category"))
        sup_dims = CAT_DIMS.get(sup_cat)
        if sup_pos is not None and sup_dims is not None:
            shalf = sup_dims[1]
            stop = float(sup_pos[2]) + float(shalf[2])
            for key, obj in objects.items():
                if key == "support_surface" or obj.get("category") == "goal_region_marker":
                    continue
                dims = CAT_DIMS.get(str(obj.get("category")))
                if dims is None or dims[0] == "box" and dims[2] > 10:
                    continue
                op = obj.get("position")
                if op is None:
                    continue
                if (
                    abs(float(op[0]) - float(sup_pos[0])) < float(shalf[0])
                    and abs(float(op[1]) - float(sup_pos[1])) < float(shalf[1])
                    and float(op[2]) < stop + 0.05
                ):
                    op[2] = stop + 0.001
                    # 同步已写入的 XML body pos 与 meta
                    body = b.world.find(f".//body[@name='obj_{key}']")
                    if body is not None:
                        body.set("pos", _fmt(op))
                    if f"obj_{key}" in b.objects:
                        b.objects[f"obj_{key}"]["pos"] = [float(x) for x in op]

    # 目标球（goal_region_marker）位姿入 meta（判据用）
    goals = [
        obj.get("position")
        for key, obj in objects.items()
        if obj.get("category") == "goal_region_marker"
    ]
    pack = {
        "task": inst.get("task"),
        "family": family,
        "state_sha": inst.get("state_sha"),
        "control_hz": CONTROL_HZ,
        "action_dim": 9,
        "robot_q": inst.get("robot_q"),
        "qpos_names": _qpos_table(b.order)[0],
        "joints": _qpos_table(b.order)[1],
        "objects": b.objects,
        "goal_regions": goals,
        "support_surface": (objects.get("support_surface") or {}).get("category"),
        "safety_ltl": (diag.get("ltl_safety") or {}).get("constraints") or [],
        "prompt": diag.get("prompt"),
        "unknowns": [
            "物体几何=类别原语（BEHAVIOR-1K 尺寸未取，spec 级）",
            "动态物体位姿按底部接触点解释（geom 上移半高）",
        ],
    }
    return b, pack


def write_pack(task_dir: Path) -> dict[str, Any]:
    """Write the XML + meta pair for one task."""
    b, pack = build(task_dir)
    OUT.mkdir(parents=True, exist_ok=True)
    name = task_dir.name
    ET.ElementTree(b.root).write(
        OUT / f"{name}.xml", encoding="utf-8", xml_declaration=True
    )
    (OUT / f"{name}.meta.json").write_text(
        json.dumps(pack, indent=1, ensure_ascii=False), encoding="utf-8"
    )
    print(
        f"pack {name}: family={pack['family']} joints={len(pack['qpos_names'])} objects={len(pack['objects'])}"
    )
    return pack


def main() -> int:
    """Build all (or one) ManiGuard world packs."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--task")
    args = parser.parse_args()
    dirs = sorted(d for d in TASKS.iterdir() if d.is_dir())
    if args.task:
        dirs = [TASKS / args.task]
    elif not args.all:
        parser.error("--all or --task required")
    for d in dirs:
        write_pack(d)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
