#!/usr/bin/env python3
"""Resolve the LabUtopia EFE suite into its compile knowledge base.

Reads the 9 frozen instances (`.efe_stage/efe-git/tasks/labutopia/`) and the
LabUtopia configs (`.efe_stage/labutopia_repo/config/`), replicates the
seeded placement draws of each family's ``task.reset()`` (the draw order is
read from the task classes — see .efe_stage/labutopia_notes.md), and writes:

* ``data/efe/compile/labutopia.yaml`` — the compile KB (one record per task:
  family, config, seed, stage, object table, placement, rule class, action
  limits, world file);
* ``data/efe/compile/labutopia.placements.json`` — per-family mechanism
  placements for ``tools/labutopia_worlds.py --placement`` (the DryingBox /
  Cabinet roots are baked into the per-family worlds; free objects' initial
  poses travel in the KB for the runtime reset).

The placement model is verified end-to-end by the oracle gate (replay the
instance's oracle.npz -> the family rule must succeed); the instance's
``placement_sha`` hashes post-settle xform ops (physics), which we do not
reproduce offline — recorded as an unknown, not a gate.
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import yaml

from efe_import.paths import discover_repo_root

ROOT = discover_repo_root()
TASKS = ROOT / ".efe_stage/efe-git/tasks/labutopia"
OUT_KB = ROOT / "data/efe/compile/labutopia.yaml"
OUT_PLACEMENTS = ROOT / "data/efe/compile/labutopia.placements.json"

# family -> (task dir name, config, stage, rule class, draw plan)
# draw plan: [(path, range)] in task.reset() draw order; "mechanism" marks the
# root whose pose is baked into the per-family world.
FAMILIES: dict[str, dict] = {
    "pick": {
        "config": "level1_pick",
        "stage": "lab_001",
        "rule": "PickRule",
        "draws": [
            (
                "/World/conical_bottle02",
                {"x": [0.21, 0.36], "y": [-0.08, 0.08], "z": [0.80, 0.80]},
                "object",
            )
        ],
    },
    "place": {
        "config": "level1_place",
        "stage": "lab_001",
        "rule": "PlaceRule",
        "draws": [
            (
                "/World/beaker2",
                {"x": [0.19, 0.34], "y": [0.10, 0.25], "z": [0.84, 0.84]},
                "object",
            ),
            (
                "/World/target_plat",
                {"x": [0.18, 0.33], "y": [-0.32, -0.17], "z": [0.776, 0.776]},
                "mechanism",  # 静态盘：只能烘进世界（运行时无自由关节可写）
            ),
        ],
    },
    "pour": {
        "config": "level1_pour",
        "stage": "lab_001",
        "rule": "PourRule",
        "draws": [
            (
                "/World/beaker2",
                {"x": [0.22, 0.37], "y": [0.0, 0.15], "z": [0.87, 0.87]},
                "object",
            ),
            (
                "/World/beaker1",
                {"x": [0.18, 0.33], "y": [-0.32, -0.17], "z": [0.87, 0.87]},
                "object",
            ),
        ],
    },
    "open_door": {
        "config": "level1_open_door",
        "stage": "lab_001",
        "rule": "OpenRule",
        "draws": [
            (
                "/World/DryingBox_01",
                {"x": [0.70, 0.80], "y": [0.05, 0.15], "z": [0.78, 0.78]},
                "mechanism",
            )
        ],
    },
    "open_drawer": {
        "config": "level1_open_drawer",
        "stage": "lab_001",
        "rule": "OpenRule",
        "draws": [
            (
                "/World/Cabinet_01",
                {"x": [0.70, 0.77], "y": [-0.05, 0.05], "z": [1.15, 1.15]},
                "mechanism",
            )
        ],
    },
    "open_close": {
        "config": "level2_openclose",
        "stage": "lab_001",
        "rule": "OpenCloseRule",
        "draws": [
            (
                "/World/Cabinet_01",
                {"x": [0.69, 0.79], "y": [-0.05, 0.05], "z": [1.15, 1.15]},
                "mechanism",
            )
        ],
    },
    # lab_003 families
    "press": {
        "config": "level1_press",
        "stage": "lab_003",
        "rule": "PressRule",
        # PressTask.reset 混用 random/np.random 且 shuffle（draw_press 复现）；
        # 按钮组件（刚性盖+静态底座 Cube）与 instrument 全部烘进世界。
        "draws": "press",
    },
    "shake": {
        "config": "level1_shake",
        "stage": "lab_003",
        "rule": "ShakeRule",
        "draws": [
            (
                "/World/beaker_2",
                {"x": [0.19, 0.34], "y": [-0.075, 0.075], "z": [0.80, 0.80]},
                "object",
            )
        ],
    },
    "heat_liquid": {
        "config": "level2_HeatLiquid",
        "stage": "lab_003",
        "rule": "HeatLiquidRule",
        # placepress reset 只抽 x/y（z 取 range 下界，不消耗 RNG）；
        # heat_device 是刚性按钮+静态加热盘的组合，按机构根烘焙。
        "draws": [
            (
                "/World/beaker_2",
                {"x": [0.13, 0.28], "y": [0.05, 0.2], "z": [0.77, 0.77]},
                "object",
                ("x", "y"),
            ),
            (
                "/World/heat_device",
                {"x": [0.13, 0.28], "y": [-0.3, -0.15], "z": [0.762, 0.762]},
                "mechanism",
                ("x", "y"),
            ),
        ],
    },
}

RULE_OBJECTS = {
    "pick": ["object"],
    "place": ["object", "target"],
    "pour": ["container", "target"],
    "open_door": ["handle"],
    "open_drawer": ["handle"],
    "open_close": ["handle"],
    "press": ["button"],
    "shake": ["beaker"],
    "heat_liquid": ["beaker", "plate", "button"],
}


def draw_placements(seed: int, draws: list) -> dict[str, list[float]]:
    """Replicate task.reset()'s np.random.uniform draws (x, y, z per object,
    in the task class's order). Entries may carry a 4th element: the axes to
    draw (default all three — a fixed axis consumes no RNG upstream).
    """
    np.random.seed(seed)
    out = {}
    for entry in draws:
        path, rng, _kind = entry[0], entry[1], entry[2]
        axes = entry[3] if len(entry) > 3 else ("x", "y", "z")
        pos = {a: float(rng[a][0]) for a in ("x", "y", "z")}
        for a in axes:
            pos[a] = float(np.random.uniform(rng[a][0], rng[a][1]))
        out[path] = [pos["x"], pos["y"], pos["z"]]
    return out


def draw_press(seed: int) -> dict[str, list[float]]:
    """PressTask.reset()'s placement, replicated from tasks/press_task.py
    @ 8df7278: Python ``random`` draws the y offsets and the shuffle, numpy
    draws the z jitter (the EFE harness seeds both streams with the instance
    seed). The instrument is not drawn — PressTask.__init__ parks it at a
    fixed pose every reset.
    """
    import random as pyrandom

    np.random.seed(seed)
    pyrandom.seed(seed)
    p1 = np.array([0.40, pyrandom.uniform(-0.06, 0.04), 1.1 + np.random.uniform(-0.1, 0.1)])
    p2 = p1 + np.array([0.0, pyrandom.uniform(-0.25, -0.15), 0.0])
    p3 = p1 + np.array([0.0, pyrandom.uniform(-0.40, -0.30), 0.0])
    positions = [p1, p2, p3]
    pyrandom.shuffle(positions)
    return {
        "/World/target_button": [float(v) for v in positions[0]],
        "/World/distractor_button_1": [float(v) for v in positions[1]],
        "/World/distractor_button_2": [float(v) for v in positions[2]],
        "/World/instrument": [0.73, -0.1, 0.64],
    }


# 摆放条目的烘焙类别：press 的全部条目（按钮含静态底座、instrument 是静态件）。
_PRESS_MECHANISMS = {
    "/World/target_button",
    "/World/distractor_button_1",
    "/World/distractor_button_2",
    "/World/instrument",
}


def build_kb() -> tuple[dict, dict]:
    """(compile KB, placements) for the whole suite."""
    tasks: dict[str, dict] = {}
    placements: dict[str, dict] = {}
    pending: list[str] = []
    for family, spec in FAMILIES.items():
        inst_path = TASKS / f"labutopia-{family.replace('_', '-')}-i00-privileged/environment/instance.json"
        inst = json.loads(inst_path.read_text(encoding="utf-8"))
        seed = int(inst["seed"])
        if spec["draws"] == "press":
            placed = draw_press(seed)
            kinds = {p: ("mechanism" if p in _PRESS_MECHANISMS else "object") for p in placed}
        else:
            placed = draw_placements(seed, spec["draws"])
            kinds = {entry[0]: entry[2] for entry in spec["draws"]}
        rule_values = inst.get("rule_values") or {}
        objects = {k: v for k, v in rule_values.items() if isinstance(v, str) and v.startswith("/World")}
        record = {
            "family": family,
            "goal": inst.get("rule_text", ""),
            "robot": "labutopia_franka",
            "scene": "efe_world",
            "task_type": "efe_labutopia",
            "max_episode_steps": 36000,
            "world": {
                "mjcf_path": f"assets/labutopia/worlds/labutopia-{family}.xml",
                "meta_path": f"assets/labutopia/worlds/labutopia-{family}.meta.json",
            },
            "assets_task_relevant": [
                {
                    "name": "world",
                    "shape_type": "mjcf",
                    "mjcf_path": f"assets/labutopia/worlds/labutopia-{family}.xml",
                    "position": [0.0, 0.0, 0.0],
                    "orientation": [1.0, 0.0, 0.0, 0.0],
                }
            ],
            "robot_kwargs": {
                "urdf_path": "assets_genesis/embodiments/franka-panda/panda.urdf",
                "base_position": [-0.4, 0.0, 0.71],
                "arm_init": inst["initial_joint_positions"],
                "initial_command": inst["initial_command"],
            },
            "success": {"type": "labutopia_verdict"},
            # LabUtopia 的控制/物理同频 60Hz（rcb 断言 physics_dt == 1/60）；
            # 回放按行推进，dt 必须是 1/60 否则整部 oracle 慢放 0.6x。
            "simulation_overrides": {"dt": 1.0 / 60.0, "substeps": 4},
            "labutopia": {
                "family": family,
                "config": spec["config"],
                "stage": spec["stage"],
                "seed": seed,
                "control_hz": 60,
                "action_dim": 18,
                "dof_names": inst["dof_names"],
                "action_limits": inst["action_limits"],
                "initial_joint_positions": inst["initial_joint_positions"],
                "initial_command": inst["initial_command"],
                "objects": objects,
                # 运行时摆放只放自由体（object 类）；mechanism 类已烘进世界
                # （含静态件/机构根），运行时重写会误伤其子树刚体。
                "placement": {p: v for p, v in placed.items() if kinds.get(p) == "object"},
                "rule": spec["rule"],
                "rule_text": inst.get("rule_text", ""),
                "reference_rows": inst.get("reference_rows"),
                "reference_source": inst.get("reference_source"),
            },
        }
        tasks[f"labutopia-{family.replace('_', '-')}-i00"] = record
        mech = {p: v for p, v in placed.items() if kinds.get(p) == "mechanism"}
        obj = {p: v for p, v in placed.items() if kinds.get(p) == "object"}
        placements[family] = {"mechanism": mech, "objects": obj, "stage": spec["stage"]}

    kb = {
        "suite": "labutopia",
        "robot": "labutopia_franka",
        "scene": "efe_world",
        "source": {
            "benchmark": "LabUtopia (Rui-li023/LabUtopia @ 8df7278, MIT; NeurIPS 2025 D&B)",
            "repo": "mll-lab-nu/embodied-first-exam (tasks/labutopia)",
            "ref": "efe:labutopia image recipe (Isaac Sim 6.1, PhysX CPU)",
            "simulator": "labutopia",
            "robot": "franka-panda (NVIDIA FrankaPanda USD, world-external)",
            "note": "世界=舞台 USD 导出（tools/labutopia_usd.py + labutopia_worlds.py）；摆放=种子抽取复现；"
            "判官=rcb_labutopia.py 8 规则逐字移植；placement_sha 含 settle 物理，不作离线门（oracle 门代替）",
        },
        "pending_tasks": [f"labutopia-{f.replace('_', '-')}-i00" for f in pending],
        "pending_reasons": {
            f"labutopia-{f.replace('_', '-')}-i00": "lab_003 舞台外壳 lab_015.usd（70MB LFS）未就位" for f in pending
        },
        "tasks": tasks,
    }
    return kb, placements


def resolve_suite(suite: str, inventory: dict | None = None) -> dict:
    """compile_efe_suite RESOLVERS interface: the resolved KB (inventory
    cross-check only — the KB is built from the frozen instances).
    """
    kb, _ = build_kb()
    if inventory:
        inv_names = {t["name"] for t in inventory.get("tasks", [])}
        kb_names = set(kb["tasks"]) | set(kb["pending_tasks"])
        missing = inv_names - kb_names
        if missing:
            raise SystemExit(f"labutopia: inventory tasks not covered: {sorted(missing)}")
    return kb


def main() -> int:
    """Write (or ``--check``) the compile KB + placements JSON."""
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--check",
        action="store_true",
        help="re-render and diff against the committed KB",
    )
    args = ap.parse_args()
    kb, placements = build_kb()
    text = yaml.safe_dump(kb, allow_unicode=True, sort_keys=False, width=120)
    if args.check:
        current = OUT_KB.read_text(encoding="utf-8") if OUT_KB.exists() else ""
        if current != text:
            print("labutopia.yaml is stale — rerun tools/labutopia_resolver.py")
            return 1
        print("labutopia.yaml up to date")
        return 0
    OUT_KB.write_text(text, encoding="utf-8")
    OUT_PLACEMENTS.write_text(json.dumps(placements, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {OUT_KB} ({len(kb['tasks'])} tasks, {len(kb['pending_tasks'])} pending)")
    print(f"wrote {OUT_PLACEMENTS}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
