#!/usr/bin/env python3
"""Infer the frozen AM-Bench per-task layouts from the EFE oracle rows.

EFE's AM-Bench instance.json only pins ``env_id``/``seed``/``initial_sha``
(the layout lives in Isaac's seeded reset, which we cannot run). The
privileged oracle rows (``solution/oracle_actions.npy``, (T, 8) tcp-target
poses in the world frame) are the only observable of the frozen scene: this
tool applies per-family geometry (transcribed from
``data/efe/compile/ambench.specs.md`` + the upstream cfgs under
``.efe_stage/ambench-git``) to reconstruct each task's wall/mechanism pose
into ``data/efe/compile/ambench.layouts.json``.

Everything here is *spec-level*: unobservable draws (button/socket scale,
lime placements, wall in-plane offsets) fall back to nominal values and are
listed in each record's ``unknowns``. The functional check is downstream —
the oracle rows replayed on our Genesis port must satisfy the success
predicate (DoD reference-solution gate).

Manual/offline tool (CI never runs it).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TASKS = ROOT / ".efe_stage" / "efe-git" / "tasks" / "ambench"
OUT = ROOT / "data" / "efe" / "compile" / "ambench.layouts.json"

#: tcp -> 指垫接触点，沿 tcp +x（URDF：指关节在 x=0.08，指尖网格内垫
#: 约在 link x≈0.06；并经 cabinet 抓取段交叉标定 ~0.13–0.17）。
TOOL_LEN = 0.14

#: Plunger travel at the success crossing (>= 0.004, first hold).
PRESS_SLIDE_AT_SUCCESS = 0.0045

FAMILIES = {
    "press_button": "ambench-press-button-fahexa-i00",
    "push_slider": "ambench-push-slider-fahexa-i00",
    "rotate_valve": "ambench-rotate-valve-fahexa-i00",
    "pull_lever": "ambench-pull-lever-fahexa-i00",
    "peg_in_hole": "ambench-peg-in-hole-fahexa-i00",
    "open_door": "ambench-open-door-fahexa-i00",
    "cabinet_pick_place": "ambench-cabinet-pick-place-fahexa-i00",
    "lemon_harvesting": "ambench-lemon-harvesting-fahexa-i00",
    "ndt": "ambench-ndt-fahexa-i00",
}


def _oracle(name: str) -> np.ndarray:
    for mode in ("privileged", "standard"):
        for fname in ("oracle_actions.npy", "oracle_qpos.npy"):
            path = TASKS / f"{name}-{mode}" / "solution" / fname
            if path.is_file():
                return np.load(path)
    raise FileNotFoundError(f"oracle_actions.npy 缺失：{name}")


def _rest(rows: np.ndarray, k: int = 30) -> tuple[np.ndarray, np.ndarray]:
    """Median pose of the final ``k`` rows (the success hold)."""
    tail = rows[-k:]
    return np.median(tail[:, :3], axis=0), np.median(tail[:, 3:7], axis=0)


def _motion_dir(rows: np.ndarray, k: int = 60) -> np.ndarray:
    d = rows[-1, :3] - rows[-k, :3]
    n = np.linalg.norm(d)
    if n < 1e-9:
        return np.array([1.0, 0.0, 0.0])
    return d / n


def _first_contact(rows: np.ndarray, dist: float = 0.05) -> np.ndarray:
    """First row whose position left the start pose by ``dist``."""
    start = rows[0, :3]
    moved = np.linalg.norm(rows[:, :3] - start, axis=1)
    idx = int(np.argmax(moved > dist))
    return rows[idx, :3]


def _arc_rows(rows: np.ndarray) -> np.ndarray:
    """Rows belonging to the sustained tangential arc (speed > 0.5 mm/step,
    after the first 5 % of the episode).
    """
    v = np.linalg.norm(np.diff(rows[:, :3], axis=0), axis=1)
    fast = np.flatnonzero(v > 0.0005) + 1
    fast = fast[fast > len(rows) // 20]
    if len(fast) < 30:
        raise ValueError("arc 段过短，无法拟合")
    return rows[fast]


def _swing_rows(rows: np.ndarray, lo: float = 0.35, hi: float = 0.9) -> np.ndarray:
    """Rows of the sustained swing/arc: the 35–90 % episode window with
    non-negligible speed (approach happens earlier, the success hold later).
    """
    n = len(rows)
    v = np.linalg.norm(np.diff(rows[:, :3], axis=0), axis=1)
    v = np.r_[0.0, v]
    win = np.zeros(n, dtype=bool)
    win[int(n * lo) : int(n * hi)] = True
    idx = np.flatnonzero(win & (v > 0.0003))
    if len(idx) < 30:
        raise ValueError("arc 段过短，无法拟合")
    return rows[idx]


def _circle_fit_2d(p: np.ndarray) -> tuple[np.ndarray, float]:
    """Algebraic (Kasa) circle fit on an Nx2 point set."""
    x, y = p[:, 0], p[:, 1]
    a = np.c_[2 * x, 2 * y, np.ones(len(x))]
    b = x * x + y * y
    sol, *_ = np.linalg.lstsq(a, b, rcond=None)
    center = sol[:2]
    radius = float(np.sqrt(max(sol[2] + center @ center, 1e-12)))
    return center, radius


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else v


def _minimal_rotation(x_to: np.ndarray) -> list[float]:
    """Quaternion (wxyz) rotating +x to ``x_to`` (shortest arc)."""
    from math import sqrt

    a = np.array([1.0, 0.0, 0.0])
    b = _unit(np.asarray(x_to, dtype=float))
    c = float(np.dot(a, b))
    if c > 1.0 - 1e-9:
        return [1.0, 0.0, 0.0, 0.0]
    if c < -1.0 + 1e-9:
        return [0.0, 0.0, 0.0, 1.0]
    axis = np.cross(a, b)
    s = sqrt((1 + c) * 2)
    q = np.array([s / 2, axis[0] / s, axis[1] / s, axis[2] / s])
    q /= np.linalg.norm(q)
    return [float(v) for v in q]


def _wall_record(
    center: np.ndarray, quat: list[float], front: np.ndarray, note: str
) -> dict:
    return {
        "center": [float(v) for v in center],
        "quat_wxyz": quat,
        "front_face": [float(v) for v in front],
        "size": [0.1, 2.0, 2.0],
        "note": note,
    }


# ---------------------------------------------------------------------------
# per-family inference
# ---------------------------------------------------------------------------


def _press_button(rows: np.ndarray) -> dict[str, Any]:
    p_f, _ = _rest(rows)
    n = _motion_dir(rows)
    contact = p_f + n * TOOL_LEN
    s = PRESS_SLIDE_AT_SUCCESS
    # contact face is (0.02 - s) in front of the wall along n
    wall_front = contact + n * (0.02 - s)
    btn = contact + n * (0.02 - s)
    center = wall_front + n * 0.05
    return {
        "wall": _wall_record(
            center, _minimal_rotation(n), wall_front, "法向=末段按压方向"
        ),
        "button": {"pos": [float(v) for v in btn], "scale": 1.0},
        "observable": {
            "p_final": [float(v) for v in p_f],
            "normal": [float(v) for v in n],
        },
        "unknowns": [
            "button scale（0.5–1.0 不可观测，取 1.0）",
            "wall 面内 y/z 偏移（取名义 0/1.0）",
        ],
    }


def _push_slider(rows: np.ndarray) -> dict[str, Any]:
    p_f, _ = _rest(rows)
    n = np.array([1.0, 0.0, 0.0])  # cfg: 本任务墙无倾斜
    contact = p_f + n * TOOL_LEN
    knob = contact + n * 0.05  # 滑块方块前表面外 5 cm（含方块深度）
    rail_center = knob + np.array([0.0, 0.45, 0.0])  # 成功时 joint=+0.45（朝 -y）
    wall_front = contact + n * 0.07
    center = wall_front + n * 0.05
    return {
        "wall": _wall_record(
            center, _minimal_rotation(n), wall_front, "cfg 声明本任务无倾斜"
        ),
        "slider": {"rail_center": [float(v) for v in rail_center]},
        "observable": {"p_final": [float(v) for v in p_f]},
        "unknowns": ["rail 在墙面上的精确安装位（由末态反推）"],
    }


def _rotate_valve(rows: np.ndarray) -> dict[str, Any]:
    arc = _swing_rows(rows)
    center_yz, radius = _circle_fit_2d(arc[:, [1, 2]])
    orbit_x = float(np.median(arc[:, 0]))
    n = np.array([1.0, 0.0, 0.0])  # cfg: 本任务墙无倾斜
    # tcp 在阀柄末端（柄长 0.16，盘面贴墙前 ~2 cm）
    wall_front_x = orbit_x + TOOL_LEN + 0.16 + 0.02
    valve_center = np.array([wall_front_x - 0.03, center_yz[0], center_yz[1]])
    front = np.array([wall_front_x, center_yz[0], center_yz[1]])
    center = front + n * 0.05
    return {
        "wall": _wall_record(
            center, _minimal_rotation(n), front, "cfg 声明本任务无倾斜"
        ),
        "valve": {
            "center": [float(v) for v in valve_center],
            "orbit_radius": float(radius),
        },
        "observable": {
            "circle_center_yz": [float(v) for v in center_yz],
            "circle_radius": float(radius),
            "orbit_median_x": orbit_x,
        },
        "unknowns": ["阀盘/手柄精确几何（判据只需关节角，取 USD 名义）"],
    }


def _grip_close_pos(rows: np.ndarray) -> np.ndarray:
    """Tcp 位置 at the gripper's downward zero crossing (contact proxy).

    The oracle ramps the gripper channel (interpolation), so detect the
    first crossing from open (>0.05) to closed (<-0.05).
    """
    grip = rows[:, 7]
    opened = grip > 0.05
    closed = grip < -0.05
    if not opened.any() or not closed.any():
        return _first_contact(rows, dist=0.2)
    first_open = int(np.argmax(opened))
    after = np.flatnonzero(closed & (np.arange(len(grip)) > first_open))
    if len(after) == 0:
        return _first_contact(rows, dist=0.2)
    return rows[int(after[0]), :3]


def _grip_open_release_pos(rows: np.ndarray) -> np.ndarray:
    """Tcp 位置 at the LAST upward zero crossing (release proxy)."""
    grip = rows[:, 7]
    crossings = np.flatnonzero((grip[:-1] <= 0.05) & (grip[1:] > 0.05)) + 1
    if len(crossings) == 0:
        return rows[-1, :3]
    idx = int(crossings[-1])
    return rows[max(idx - 1, 0), :3]


def _pull_lever(rows: np.ndarray) -> dict[str, Any]:
    # 抓取保持段（grip 闭合后）的 tcp 中位 = 横柄中心；杆尖≈横柄，pivot=杆尖+0.30 墙法向
    grasp = _grip_close_pos(rows)
    m = np.array([-1.0, 0.0, 0.0])  # 墙→机器人（偏航不可观测取 0）
    tip = grasp + np.array(
        [TOOL_LEN + 0.02, 0.0, 0.0]
    )  # tcp→横柄中心（工具链+圆柱半径 ~0.02）
    pivot = tip - m * 0.30
    wall_front = pivot - m * 0.06
    center = wall_front - m * 0.05
    return {
        "wall": _wall_record(
            center, _minimal_rotation(-m), wall_front, "横柄抓取点反推；偏航取 0"
        ),
        "lever": {"pivot": [float(v) for v in pivot]},
        "arm_init": {"arm_link4_roll_joint": 1.5707963},
        "observable": {"p_grasp": [float(v) for v in grasp]},
        "unknowns": [
            "目标行≠实际位姿（上游整机控制器跟踪），摆角不可由轨迹直接测量",
            "墙偏航/俯仰取 0（≤5°）",
        ],
    }


def _peg_in_hole(rows: np.ndarray) -> dict[str, Any]:
    p_f, q_f = _rest(rows)
    n = _motion_dir(rows)  # 插入方向 ≈ 墙法向（含 ≤30° 倾斜）
    from scipy.spatial.transform import Rotation  # type: ignore[import-not-found]

    r = Rotation.from_quat([q_f[1], q_f[2], q_f[3], q_f[0]])
    tip = p_f + r.apply(np.array([0.075, 0.0, 0.0]))
    socket_root = tip - n * 0.005
    wall_front = socket_root - n * 0.04
    center = wall_front + n * 0.05
    r0 = Rotation.from_quat([rows[0, 4], rows[0, 5], rows[0, 6], rows[0, 3]])
    peg_center = rows[0, :3] + r0.apply(np.array([TOOL_LEN, 0.0, 0.0]))
    peg_quat = [
        float(rows[0, 3]),
        float(rows[0, 4]),
        float(rows[0, 5]),
        float(rows[0, 6]),
    ]
    return {
        "wall": _wall_record(
            center, _minimal_rotation(n), wall_front, "法向=插入方向（含 ≤30° 倾斜）"
        ),
        "socket": {"pos": [float(v) for v in socket_root], "scale": 1.0},
        "peg": {"pos": [float(v) for v in peg_center], "quat_wxyz": peg_quat},
        "observable": {
            "p_final": [float(v) for v in p_f],
            "tip_final": [float(v) for v in tip],
        },
        "unknowns": ["socket 缩放 0.75–1.5（取 1.0）", "墙偏航（取 0）"],
    }


def _open_door(rows: np.ndarray) -> dict[str, Any]:
    """门由「名义组件位姿 + 观测约束」求解：面板闭合线穿过推点 P0，
    铰链在左立柱（机器人左侧 = +y 侧），摆动终点 P1 = 铰链 + Rot(θ)(P0-铰链)，
    θ∈(20°, 26°]（success 首次满足即终止）。在 yaw × θ × R_push 网格上
    最小化 |P1_pred - P1_obs|，组件中心 C 须落在名义随机化盒内。
    """
    contact = np.array([0.79, -0.24])  # 面板推压点（行 260–300 保持段，z=1.2）
    end = rows[-1, :2]
    best: tuple[float, float, float, float, float] | None = None  # cost,yaw,th,hx,hy
    for yaw_deg in np.arange(-20.0, 20.01, 0.5):
        yaw = np.radians(yaw_deg)
        u = np.array([np.sin(yaw), -np.cos(yaw)])  # 铰链→自由边
        left = np.array([-np.sin(yaw), np.cos(yaw)])  # 组件中心→左立柱
        for th_deg in np.arange(20.5, 26.01, 0.5):
            th = np.radians(th_deg)
            rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
            for r_push in np.arange(0.9, 1.391, 0.02):
                hinge = contact - r_push * u
                c = hinge - 0.7 * left
                if not (0.7 <= c[0] <= 1.3 and -0.3 <= c[1] <= 0.3):
                    continue
                p1 = hinge + rot @ (contact - hinge)
                cost = float(np.linalg.norm(p1 - end))
                if best is None or cost < best[0]:
                    best = (cost, yaw_deg, th_deg, float(hinge[0]), float(hinge[1]))
    if best is None:
        raise ValueError("open_door 网格求解失败")
    cost, yaw_deg, th_deg, hx, hy = best
    return {
        "door": {
            "hinge": [hx, hy, 1.2],
            "yaw_deg": yaw_deg,
            "swing_deg_observed": th_deg,
            "fit_cost_m": round(cost, 4),
            "panel_width": 1.4,
            "handle_point": [float(v) for v in contact],
        },
        "observable": {"p_end": [float(v) for v in end], "p_contact": [0.79, -0.24]},
        "unknowns": ["铰链阻尼/摩擦（判据不依赖，取上游名义）"],
    }


def _cabinet_pick_place(rows: np.ndarray) -> dict[str, Any]:
    # 抓取段：夹爪闭合、探入柜内（x>1.9、货架高度以下）的首段中位；
    # tcp→罐中心沿 +x 工具链
    closed = rows[:, 7] < -0.5
    cand = np.flatnonzero(closed & (rows[:, 0] > 1.85) & (rows[:, 2] < 1.25))
    can = np.array([1.5 + 0.76, 0.3, 1.17])
    if len(cand) >= 10:
        seg = rows[cand[: max(len(cand) // 2, 10)]]
        can[0] = float(
            np.clip(
                np.median(seg[:, 0]) + TOOL_LEN, 1.5 + 0.76 - 0.02, 1.5 + 0.76 + 0.02
            )
        )
        can[1] = float(np.clip(np.median(seg[:, 1]), 0.3 - 0.05, 0.3 + 0.05))
    return {
        "cabinet": {"pos": [1.5, 0.0, 0.0]},
        "can": {"pos": [float(v) for v in can]},
        "observable": {"grasp_segment_rows": int(len(cand))},
        "unknowns": ["can 抖动 ±2/±5 cm（由闭合抓取段中位 + 工具链估计）"],
    }


def _lemon_harvesting(rows: np.ndarray) -> dict[str, Any]:
    # 墙固定（cfg: 2.0,0,1.0 不变）；柠檬=夹取闭合点外推；tote=最后释放点下方
    n = np.array([1.0, 0.0, 0.0])
    grasp = _grip_close_pos(rows)
    lemon = grasp + n * (TOOL_LEN + 0.02)
    release = _grip_open_release_pos(rows)
    tote = np.array([release[0], release[1], 0.66])
    return {
        "wall": _wall_record(
            np.array([2.0, 0.0, 1.0]),
            [1.0, 0.0, 0.0, 0.0],
            np.array([1.95, 0.0, 1.0]),
            "cfg: 墙固定不变",
        ),
        "lemon": {"pos": [float(v) for v in lemon]},
        "tote": {"pos": [float(v) for v in tote]},
        "observable": {
            "p_grasp": [float(v) for v in grasp],
            "p_release": [float(v) for v in release],
        },
        "unknowns": [
            "6 个青柠位置不可观测（与判据无关，按带宽/间距约束占位）",
            "柠檬墙面固持力 10 N/10 N m（取上游值）",
            "tote 位置由释放点投影（假设释放悬停于 tote 上方）",
        ],
    }


def _ndt(rows: np.ndarray) -> dict[str, Any]:
    p_f, _ = _rest(rows)
    return {
        "goal_position": [1.77, 0.0, 7.0],
        "marker_pos": [1.962, 0.0, 7.0],
        "far_wall_pos": [2.0, -10.0, 1.0],
        "observable": {"p_final": [float(v) for v in p_f]},
        "unknowns": ["NVIDIA 仓库场景不重建（判据只依赖 ee 位姿；以空地+标记替代）"],
    }


INFER = {
    "press_button": _press_button,
    "push_slider": _push_slider,
    "rotate_valve": _rotate_valve,
    "pull_lever": _pull_lever,
    "peg_in_hole": _peg_in_hole,
    "open_door": _open_door,
    "cabinet_pick_place": _cabinet_pick_place,
    "lemon_harvesting": _lemon_harvesting,
    "ndt": _ndt,
}


def main() -> int:
    """Infer all nine frozen layouts from the EFE oracle rows."""
    if not TASKS.is_dir():
        raise SystemExit(f"EFE 镜像缺失：{TASKS}")
    layouts: dict[str, Any] = {}
    for family, name in FAMILIES.items():
        rows = _oracle(name)
        record = INFER[family](rows)
        record["oracle_rows"] = int(len(rows))
        layouts[family] = record
        print(f"{family}: rows={len(rows)} unknowns={len(record.get('unknowns', []))}")
    OUT.write_text(json.dumps(layouts, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"layouts -> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
