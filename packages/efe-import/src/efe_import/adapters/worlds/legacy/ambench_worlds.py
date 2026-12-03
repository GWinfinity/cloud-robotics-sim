#!/usr/bin/env python3
"""Build the AM-Bench world packs (one MJCF + meta + qpos per task).

The packs carry the scene MINUS the robot: ground, the (static) concrete
wall, the task mechanism (button / slider / valve / lever / door / cabinet /
socket / fruits / marker) and the free objects (can / lemon / peg). The
FA-Hexa robot is a separate URDF asset loaded by the runtime; the layouts
come from ``tools/ambench_layout.py`` (oracle-inferred, spec level).

Everything is primitives — the upstream USDs are visual-first and the EFE
judging is state-based, so boxes/cylinders with the spec'd dimensions and
joint semantics are the faithful subset. Non-observable draws are listed in
each pack's meta ``unknowns``.

Usage::

    uv run python tools/ambench_worlds.py --all
"""

from __future__ import annotations

from efe_import.paths import discover_repo_root

import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = discover_repo_root()
LAYOUTS = ROOT / "data" / "efe" / "compile" / "ambench.layouts.json"
OUT = ROOT / "assets" / "ambench" / "worlds"

CONTROL_HZ = 120
ACTION_DIM = 8

#: 每家族 episode 时长（秒）——逐字取自 instruction.md「## Success」节。
EPISODE_S = {
    "press_button": 20.0,
    "push_slider": 26.0,
    "rotate_valve": 20.0,
    "pull_lever": 20.0,
    "peg_in_hole": 20.0,
    "open_door": 15.0,
    "cabinet_pick_place": 60.0,
    "lemon_harvesting": 30.0,
    "ndt": 20.0,
}

GRIPPER_OPEN_WIDTH = 0.0898  # arm_lfinger_joint + arm_rfinger_joint 上限之和

#: 每家族的世界自由体（与 runtime/efe.py 的 _AMBENCH_FREE_BODIES 同步；
#: MJCF 文档序 = 机构关节之后）。
_AMBENCH_FREE_BODIES: dict[str, list[str]] = {
    "press_button": [],
    "push_slider": [],
    "rotate_valve": [],
    "pull_lever": [],
    "peg_in_hole": ["peg"],
    "open_door": [],
    "cabinet_pick_place": ["can"],
    "lemon_harvesting": ["lemon"],
    "ndt": [],
}


def _f(v: float) -> str:
    return f"{float(v):.6g}"


def _fmt_vec(v: Any) -> str:
    return " ".join(_f(x) for x in np.asarray(v, dtype=float).flat)


def _quat_xyzw_to_wxyz(q: np.ndarray) -> list[float]:
    return [float(v) for v in [q[3], q[0], q[1], q[2]]]


def _quat_mul_wxyz(a: Any, b: Any) -> list[float]:
    """Hamilton product of two wxyz quaternions."""
    aw, ax, ay, az = (float(v) for v in a)
    bw, bx, by, bz = (float(v) for v in b)
    return [
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ]


class _Builder:
    def __init__(self) -> None:
        self.root = ET.Element("mujoco", {"model": "ambench"})
        ET.SubElement(self.root, "compiler", {"angle": "radian", "coordinate": "local"})
        ET.SubElement(
            self.root, "option", {"gravity": "0 0 -9.81", "timestep": "0.00833333"}
        )
        self.world = ET.SubElement(self.root, "worldbody")
        self.qpos_names: list[str] = []
        self.objects: dict[str, dict[str, Any]] = {}
        self.joints: dict[str, int] = {}

    def ground(self, half: float = 30.0) -> None:
        ET.SubElement(
            self.world,
            "geom",
            {"name": "ground", "type": "plane", "size": f"{_f(half)} {_f(half)} 0.05"},
        )

    def static_box(
        self,
        name: str,
        pos: Any,
        half: Any,
        quat_wxyz: Any = (1.0, 0.0, 0.0, 0.0),
    ) -> None:
        body = ET.SubElement(self.world, "body", {"name": name, "pos": _fmt_vec(pos)})
        ET.SubElement(
            body,
            "geom",
            {"type": "box", "size": _fmt_vec(half), "quat": _fmt_vec(quat_wxyz)},
        )

    def wall(self, record: dict[str, Any]) -> None:
        size = record["size"]  # [thickness, width, height] full sizes
        self.static_box(
            "wall", record["center"], [s / 2 for s in size], record["quat_wxyz"]
        )

    def jointed(
        self,
        name: str,
        pos: Any,
        joint: dict[str, str],
        geoms: list[dict[str, str]],
        quat_wxyz: Any = (1.0, 0.0, 0.0, 0.0),
        body_name: str | None = None,
    ) -> None:
        body = ET.SubElement(
            self.world,
            "body",
            {
                "name": body_name or name,
                "pos": _fmt_vec(pos),
                "quat": _fmt_vec(quat_wxyz),
            },
        )
        ET.SubElement(body, "joint", {"name": name, **joint})
        for geom in geoms:
            ET.SubElement(body, "geom", geom)
        self.joints[name] = len(self.qpos_names)
        self.qpos_names.append(name)

    def free_body(
        self,
        name: str,
        pos: Any,
        geoms: list[dict[str, str]],
        quat_wxyz: Any = (1.0, 0.0, 0.0, 0.0),
    ) -> None:
        body = ET.SubElement(
            self.world,
            "body",
            {"name": name, "pos": _fmt_vec(pos), "quat": _fmt_vec(quat_wxyz)},
        )
        ET.SubElement(body, "freejoint", {"name": f"{name}_free"})
        for geom in geoms:
            ET.SubElement(body, "geom", geom)
        self.objects[name] = {
            "pos": [float(x) for x in np.asarray(pos, dtype=float).flat]
        }

    def cyl(
        self,
        radius: float,
        half_depth: float,
        pos: Any = (0.0, 0.0, 0.0),
        quat_wxyz: Any = (1.0, 0.0, 0.0, 0.0),
        name: str | None = None,
    ) -> dict[str, str]:
        attrs = {
            "type": "cylinder",
            "size": f"{_f(radius)} {_f(half_depth)}",
            "pos": _fmt_vec(pos),
            "quat": _fmt_vec(quat_wxyz),
        }
        if name:
            attrs["name"] = name
        return attrs

    def box(
        self,
        half: Any,
        pos: Any = (0.0, 0.0, 0.0),
        quat_wxyz: Any = (1.0, 0.0, 0.0, 0.0),
    ) -> dict[str, str]:
        return {
            "type": "box",
            "size": _fmt_vec(half),
            "pos": _fmt_vec(pos),
            "quat": _fmt_vec(quat_wxyz),
        }


# ---------------------------------------------------------------------------
# per-family scenes
# ---------------------------------------------------------------------------


def _wall_quat_r(record: dict[str, Any]) -> Rotation:
    return Rotation.from_quat(
        [
            record["quat_wxyz"][1],
            record["quat_wxyz"][2],
            record["quat_wxyz"][3],
            record["quat_wxyz"][0],
        ]
    )


def _n(record: dict[str, Any]) -> np.ndarray:
    return _wall_quat_r(record).apply(np.array([1.0, 0.0, 0.0]))


def scene_press_button(b: _Builder, ly: dict[str, Any]) -> None:
    """墙 + 按钮（外壳静态、柱塞滑块弹簧关节 0..0.01 m）。"""
    b.ground()
    b.wall(ly["wall"])
    n = _n(ly["wall"])
    front = np.array(ly["wall"]["front_face"])
    scale = ly["button"]["scale"]
    btn = np.array(ly["button"]["pos"])
    # 外壳（静态）+ 柱塞（滑块关节沿法向，0..0.01，弹簧回中）
    b.static_box(
        "button_housing",
        front - n * 0.006,
        [0.006, 0.072 * scale, 0.072 * scale],
        ly["wall"]["quat_wxyz"],
    )
    b.jointed(
        "PlungerSlideJoint",
        btn - n * 0.015,
        {
            "type": "slide",
            "axis": _fmt_vec(n),
            "range": "0 0.01",
            "limited": "true",
            "stiffness": "1000",
            "springref": "0",
            "damping": "80",
        },
        [
            b.cyl(
                0.06 * scale,
                0.005,
                quat_wxyz=_quat_mul_wxyz(
                    ly["wall"]["quat_wxyz"], [0.7071068, 0.0, 0.7071068, 0.0]
                ),
            )
        ],
        ly["wall"]["quat_wxyz"],
        body_name="button_plunger",
    )
    b.objects["button"] = {"pos": [float(v) for v in btn]}


def scene_push_slider(b: _Builder, ly: dict[str, Any]) -> None:
    """墙 + 滑轨（静态）与旋钮（滑块关节 ±0.5 m，起始 -0.5）。"""
    b.ground()
    b.wall(ly["wall"])
    front = np.array(ly["wall"]["front_face"])
    rail = np.array(ly["slider"]["rail_center"])
    # 轨道（静态，沿 y 1.02 m）+ 旋钮（滑块关节沿 -y，±0.5，起始 -0.5）
    b.static_box(
        "slider_rail",
        front
        - np.array([0.015, 0.0, 0.0])
        + (rail - front) * np.array([0.0, 1.0, 1.0]),
        [0.015, 0.51, 0.03],
    )
    start = rail + np.array([0.0, 0.5, 0.0])
    b.jointed(
        "SliderJoint",
        start - np.array([0.07, 0.0, 0.0]),
        {
            "type": "slide",
            "axis": "0 -1 0",
            "range": "-0.5 0.5",
            "limited": "true",
            "damping": "5",
            "frictionloss": "2",
        },
        [b.box([0.02, 0.02, 0.03], pos=(0.05, 0.0, 0.0))],
        body_name="slider_knob",
    )
    b.objects["slider"] = {"pos": [float(v) for v in start]}


def scene_rotate_valve(b: _Builder, ly: dict[str, Any]) -> None:
    """墙 + 阀（底座静态、盘+柄回转关节 base_to_shaft 沿法向无阻位）。"""
    b.ground()
    b.wall(ly["wall"])
    center = np.array(ly["valve"]["center"])
    r_orbit = ly["valve"]["orbit_radius"]
    qy90 = Rotation.from_euler("y", 90.0, degrees=True)
    q_wxyz = _quat_xyzw_to_wxyz(qy90.as_quat())
    # 底座（静态）+ 盘+柄（回转关节 base_to_shaft 沿法向，无阻位）
    b.static_box(
        "valve_base", center + np.array([0.02, 0.0, 0.0]), [0.02, 0.235, 0.235]
    )
    b.jointed(
        "base_to_shaft",
        center,
        {
            "type": "hinge",
            "axis": "1 0 0",
            "range": "-100 100",
            "limited": "false",
            "damping": "15",
            "frictionloss": "0.2",
        },
        [
            b.cyl(0.235, 0.01, quat_wxyz=q_wxyz),
            b.cyl(0.02, 0.08, pos=(0.0, 0.0, -r_orbit), quat_wxyz=q_wxyz),
        ],
        body_name="valve_disc",
    )
    b.objects["valve"] = {"pos": [float(v) for v in center]}


def scene_pull_lever(b: _Builder, ly: dict[str, Any]) -> None:
    """墙 + 杠杆（基座静态、杆+横柄回转关节 ±45° 弹簧回中）。"""
    b.ground()
    b.wall(ly["wall"])
    n = _n(ly["wall"])
    pivot = np.array(ly["lever"]["pivot"])
    qx90 = Rotation.from_euler("x", 90.0, degrees=True)
    # 基座（静态）+ 杆+横柄（回转关节 lever_joint，水平轴 ∥ 墙面，±45°，弹簧回中）
    b.static_box(
        "lever_base", pivot + n * 0.03, [0.03, 0.075, 0.075], ly["wall"]["quat_wxyz"]
    )
    b.jointed(
        "lever_joint",
        pivot,
        {
            "type": "hinge",
            "axis": "0 1 0",
            "range": "-0.785398 0.785398",
            "limited": "true",
            "stiffness": "50",
            "springref": "0",
            "damping": "20",
        },
        [
            b.box([0.15, 0.015, 0.03], pos=(-0.15, 0.0, 0.0)),
            b.cyl(
                0.02,
                0.075,
                pos=(-0.3, 0.0, 0.0),
                quat_wxyz=_quat_xyzw_to_wxyz(qx90.as_quat()),
            ),
        ],
        body_name="lever_bar",
    )
    b.objects["lever"] = {"pos": [float(v) for v in pivot]}


def scene_peg_in_hole(b: _Builder, ly: dict[str, Any]) -> None:
    """墙 + 插座框/封板（静态）与夹持钉（自由刚体，运行时 grasp-attach）。"""
    b.ground()
    b.wall(ly["wall"])
    n = _n(ly["wall"])
    socket = np.array(ly["socket"]["pos"])
    scale = ly["socket"]["scale"]
    half_side = 0.03 * scale
    outer = 0.05 * scale
    # 框：四根静态梁围出开口；红色封板在 3 cm 深处（静态）
    wall_quat = ly["wall"]["quat_wxyz"]
    cx, cy, cz = socket
    bar = 0.02
    b.static_box(
        "socket_frame_top",
        socket + np.array([0, 0, outer]),
        [bar, outer, bar],
        wall_quat,
    )
    b.static_box(
        "socket_frame_bottom",
        socket + np.array([0, 0, -outer]),
        [bar, outer, bar],
        wall_quat,
    )
    b.static_box(
        "socket_frame_left",
        socket + np.array([0, outer, 0]),
        [bar, bar, outer],
        wall_quat,
    )
    b.static_box(
        "socket_frame_right",
        socket + np.array([0, -outer, 0]),
        [bar, bar, outer],
        wall_quat,
    )
    b.static_box(
        "socket_plate",
        socket + n * 0.025,
        [0.005, half_side + 0.01, half_side + 0.01],
        wall_quat,
    )
    b.objects["socket"] = {
        "pos": [float(v) for v in socket],
        "quat_wxyz": [float(v) for v in wall_quat],
        "half_side": half_side,
    }
    # 钉：自由刚体，初始在夹爪中（运行时 grasp-attach）
    peg = ly["peg"]
    b.free_body(
        "peg",
        peg["pos"],
        [
            b.cyl(
                0.02,
                0.075,
                quat_wxyz=_quat_xyzw_to_wxyz(
                    Rotation.from_euler("y", 90.0, degrees=True).as_quat()
                ),
            )
        ],
        peg["quat_wxyz"],
    )


def scene_open_door(b: _Builder, ly: dict[str, Any]) -> None:
    """门框（静态）+ 面板（Hinge 回转关节 0..90°，竖直轴）。"""
    b.ground()
    d = ly["door"]
    hinge = np.array(d["hinge"])
    yaw = np.radians(d["yaw_deg"])
    u = np.array([np.sin(yaw), -np.cos(yaw), 0.0])  # 铰链→自由边（世界系）
    phi = float(np.arctan2(u[1], u[0]))
    q_z = Rotation.from_euler("z", phi, degrees=False).as_quat()
    q_wxyz = [float(q_z[3]), float(q_z[0]), float(q_z[1]), float(q_z[2])]
    # 门框立柱（静态）+ 面板（Hinge 回转关节，竖直轴，0..90°）
    for i, (name, off) in enumerate(
        (("door_post_hinge", 0.0), ("door_post_free", 1.4))
    ):
        p = hinge + u * off
        b.static_box(name, (p[0], p[1], 1.0), [0.04, 0.02, 1.0], q_wxyz)
    b.static_box(
        "door_crossbar",
        hinge + u * 0.7 + np.array([0.0, 0.0, 2.0]),
        [0.7, 0.04, 0.02],
        q_wxyz,
    )
    b.jointed(
        "Hinge",
        hinge,
        {
            "type": "hinge",
            "axis": "0 0 1",
            "range": "0 1.5707963",
            "limited": "true",
            "damping": "10",
            "frictionloss": "1",
        },
        [b.box([0.7, 0.02, 1.0], pos=(0.7, 0.0, -0.2))],
        q_wxyz,
        body_name="door_panel",
    )
    b.objects["door"] = {"pos": [float(v) for v in hinge], "quat_wxyz": q_wxyz}


def scene_cabinet(b: _Builder, ly: dict[str, Any]) -> None:
    """柜体板组（静态）+ 滑动门（pull_door_slide 0..0.6 m）与罐（自由刚体）。"""
    b.ground()
    # 柜体（静态板组）：柜体 x∈[1.5,2.3]，前板在 x=1.5（机器人侧）
    x0, x1 = 1.5, 2.3
    xm = (x0 + x1) / 2
    b.static_box("cabinet_base", (xm, 0.0, 0.5675), [0.4, 0.6, 0.5675])
    b.static_box("cabinet_compartment_floor", (xm, 0.0, 1.135), [0.4, 0.6, 0.015])
    b.static_box("cabinet_top", (xm, 0.0, 1.66), [0.4, 0.6, 0.02])
    b.static_box("cabinet_back", (x1 - 0.02, 0.0, 0.84), [0.02, 0.6, 0.84])
    b.static_box("cabinet_side_left", (xm, 0.58, 0.84), [0.4, 0.02, 0.84])
    b.static_box("cabinet_side_right", (xm, -0.58, 0.84), [0.4, 0.02, 0.84])
    # 前板：右半固定，左半滑动门（pull_door_slide，沿 -y，0..0.6）
    b.static_box("cabinet_fixed_panel", (x0 + 0.01, -0.3, 1.273), [0.01, 0.3, 0.1375])
    b.jointed(
        "pull_door_slide",
        (x0 + 0.01, 0.3, 1.273),
        {
            "type": "slide",
            "axis": "0 -1 0",
            "range": "0 0.6",
            "limited": "true",
            "damping": "8",
            "frictionloss": "2",
        },
        [
            b.box([0.01, 0.3, 0.1375]),
            b.cyl(0.01, 0.1, pos=(-0.03, 0.25, 0.0)),
        ],
        body_name="cabinet_door",
    )
    can = np.array(ly["can"]["pos"])
    b.free_body("can", can, [b.cyl(0.02, 0.032)])
    b.objects["cabinet"] = {"pos": [1.5, 0.0, 0.0]}


def scene_lemon(b: _Builder, ly: dict[str, Any]) -> None:
    """墙 + 青柠占位（静态）+ 柠檬（自由刚体，运行时可断固持）+ 桌/tote。"""
    b.ground()
    b.wall(ly["wall"])
    lemon = np.array(ly["lemon"]["pos"])
    tote = np.array(ly["tote"]["pos"])
    # 6 个青柠（静态占位，位置不可观测——与判据无关）
    rng = np.random.default_rng(20261126)
    placed = [lemon]
    limes: list[list[float]] = []
    tries = 0
    while len(limes) < 6 and tries < 500:
        tries += 1
        cand = np.array([1.93, rng.uniform(-0.5, 0.5), rng.uniform(1.1, 1.5)])
        if all(np.linalg.norm(cand[1:] - p[1:]) >= 0.15 for p in placed):
            placed.append(cand)
            limes.append([float(v) for v in cand])
    for i, p in enumerate(limes):
        b.static_box(f"lime_{i}", p, [0.03, 0.035, 0.035], (1.0, 0.0, 0.0, 0.0))
    # 柠檬（自由刚体，运行时钉住模拟可断固持）
    b.free_body("lemon", lemon, [b.box([0.025, 0.038, 0.025])])
    # 桌子 + 开口 tote（静态）
    b.static_box("table", (tote[0], tote[1], 0.33), [0.225, 0.24, 0.33])
    t = 0.01
    b.static_box("tote_bottom", (tote[0], tote[1], 0.66 + t), [0.2, 0.15, t])
    b.static_box(
        "tote_wall_l", (tote[0], tote[1] + 0.15 - t, 0.66 + 0.085), [0.2, t, 0.085]
    )
    b.static_box(
        "tote_wall_r", (tote[0], tote[1] - 0.15 + t, 0.66 + 0.085), [0.2, t, 0.085]
    )
    b.static_box(
        "tote_wall_f", (tote[0] + 0.2 - t, tote[1], 0.66 + 0.085), [t, 0.15, 0.085]
    )
    b.static_box(
        "tote_wall_b", (tote[0] - 0.2 + t, tote[1], 0.66 + 0.085), [t, 0.15, 0.085]
    )
    b.objects["tote"] = {
        "pos": [float(v) for v in tote],
        "box_min": [float(tote[0] - 0.2), float(tote[1] - 0.15), float(tote[2])],
        "box_max": [float(tote[0] + 0.2), float(tote[1] + 0.15), float(tote[2] + 0.17)],
    }


def scene_ndt(b: _Builder, ly: dict[str, Any]) -> None:
    """远墙 + 标记胶带（视觉）；仓库场景不重建。"""
    b.ground()
    # 仓库不重建：远墙 + 标记胶带（视觉）
    b.static_box("ndt_far_wall", ly["far_wall_pos"], [0.05, 1.0, 1.0])
    b.static_box(
        "ndt_marker",
        ly["marker_pos"],
        [0.005, 0.11, 0.15],
        (0.0, 0.7071068, 0.0, 0.7071068),
    )
    b.objects["marker"] = {"pos": list(ly["marker_pos"])}


SCENES = {
    "press_button": scene_press_button,
    "push_slider": scene_push_slider,
    "rotate_valve": scene_rotate_valve,
    "pull_lever": scene_pull_lever,
    "peg_in_hole": scene_peg_in_hole,
    "open_door": scene_open_door,
    "cabinet_pick_place": scene_cabinet,
    "lemon_harvesting": scene_lemon,
    "ndt": scene_ndt,
}

#: 判据 spec（逐字转写自 data/efe/compile/ambench.specs.md 的 ## Success 节）。
JUDGE = {
    "press_button": {
        "type": "joint_threshold",
        "joint": "PlungerSlideJoint",
        "op": ">=",
        "value": 0.004,
    },
    "push_slider": {
        "type": "joint_threshold",
        "joint": "SliderJoint",
        "op": ">=",
        "value": 0.45,
    },
    "rotate_valve": {
        "type": "joint_unwrapped",
        "joint": "base_to_shaft",
        "op": ">=",
        "value": 2.96706,
    },
    "pull_lever": {
        "type": "joint_threshold",
        "joint": "lever_joint",
        "op": ">",
        "value": 0.698132,
    },
    "open_door": {
        "type": "joint_threshold",
        "joint": "Hinge",
        "op": ">",
        "value": 0.349066,
    },
    "cabinet_pick_place": {
        "type": "and",
        "conditions": [
            {"type": "body_z_window", "body": "can", "min": 1.67, "max": 1.72},
            {"type": "body_speed_lt", "body": "can", "value": 0.1},
        ],
    },
    "lemon_harvesting": {
        "type": "and",
        "conditions": [
            {"type": "body_in_box", "body": "lemon", "box": "tote"},
            {"type": "gripper_width_gt", "value": GRIPPER_OPEN_WIDTH},
        ],
    },
    "peg_in_hole": {"type": "peg_in_socket", "peg": "peg", "socket": "socket"},
    "ndt": {
        "type": "ee_hold_region",
        "center": [1.77, 0.0, 7.0],
        "abs_dx_lt": 0.03,
        "radial_lt": 0.08,
        "hold_steps": 100,
    },
}


def build(family: str, layouts: dict[str, Any]) -> dict[str, Any]:
    """Build one family's scene + frozen meta/qpos."""
    ly = layouts[family]
    b = _Builder()
    SCENES[family](b, ly)
    max_steps = int(round(EPISODE_S[family] * CONTROL_HZ)) - 1  # AM-Bench 在 N-1 步截断
    # 冻结 qpos 覆盖整个世界向量：机构关节（文档序）+ 各自由体 freejoint
    # （pos xyz + quat xyzw = 7，初始位形取 body 放置位姿）。Genesis 按
    # MJCF 文档序分配 qpos 地址，场景函数先写机构、后写自由体。
    free_bodies = _AMBENCH_FREE_BODIES[family]
    qpos_names = list(b.qpos_names)
    qpos0 = np.zeros(len(qpos_names) + 7 * len(free_bodies), dtype=np.float64)
    if "SliderJoint" in b.joints:
        qpos0[b.joints["SliderJoint"]] = -0.5
    mech_n = len(b.qpos_names)
    for i, body in enumerate(free_bodies):
        init = (b.objects.get(body) or {}).get("pos")
        if init is None:
            raise ValueError(f"{family}: 自由体 {body} 缺初始位形")
        adr = mech_n + 7 * i
        qpos0[adr : adr + 3] = np.asarray(init, dtype=float)
        qpos0[adr + 3 : adr + 7] = np.array([1.0, 0.0, 0.0, 0.0])  # Genesis freejoint=wxyz
        qpos_names.extend(
            f"{body}.{c}" for c in ("x", "y", "z", "qx", "qy", "qz", "qw")
        )
    meta = {
        "task": family,
        "control_hz": CONTROL_HZ,
        "action_dim": ACTION_DIM,
        "max_episode_steps": max_steps,
        "episode_length_s": EPISODE_S[family],
        "qpos_names": qpos_names,
        "joints": b.joints,
        "objects": b.objects,
        "judge": JUDGE[family],
        "arm_init": ly.get("arm_init", {}),
        "unknowns": ly.get("unknowns", []),
        "layout_provenance": {
            "oracle_rows": ly.get("oracle_rows"),
            "observable": ly.get("observable", {}),
        },
    }
    return {"builder": b, "qpos0": qpos0, "meta": meta}


def write_pack(family: str, pack: dict[str, Any]) -> None:
    """Write the MJCF/qpos/meta triple for one family."""
    OUT.mkdir(parents=True, exist_ok=True)
    xml_path = OUT / f"ambench-{family.replace('_', '-')}-fahexa-i00.xml"
    ET.ElementTree(pack["builder"].root).write(
        xml_path, encoding="utf-8", xml_declaration=True
    )
    np.save(
        OUT / f"ambench-{family.replace('_', '-')}-fahexa-i00.qpos.npy", pack["qpos0"]
    )
    meta_path = OUT / f"ambench-{family.replace('_', '-')}-fahexa-i00.meta.json"
    meta_path.write_text(
        json.dumps(pack["meta"], indent=1, ensure_ascii=False), encoding="utf-8"
    )
    print(
        f"pack {family}: joints={len(pack['meta']['qpos_names'])} steps={pack['meta']['max_episode_steps']}"
    )


def main() -> int:
    """Build all (or one) AM-Bench world packs."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true", help="build every family")
    parser.add_argument("--family", choices=sorted(SCENES))
    args = parser.parse_args()
    if not args.all and not args.family:
        parser.error("--all or --family required")
    layouts = json.loads(LAYOUTS.read_text(encoding="utf-8"))
    families = sorted(SCENES) if args.all else [args.family]
    for family in families:
        write_pack(family, build(family, layouts))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
