#!/usr/bin/env python3
"""Resolve the EmbodiedSWE EFE suite into its compile knowledge base.

Reads the 24 frozen instances (`.efe_stage/efe-git/tasks/embodiedswe/`,
standard mode): each task's ``environment/sim/task.json`` (preset, grader,
natural-language goal) and ``environment/sim/instance.json`` (the
``esw-instance/1`` frozen start state — every articulation's
joint_position/velocity + root_pose/velocity and every rigid object's
root_pose/velocity, the Genesis-side reset source; see
.efe_stage/embodiedswe_notes.md).

Unlike LabUtopia there are no placement draws to replicate: the frozen
start_state vector IS the initial layout. Privileged mode is
``task_type=policy`` (deliverable = a solve(env) program, no oracle
trajectory), so the compile KB carries the program-grading surface:
control mode (Franka OSC 8-dim EE-delta / bimanual 16 / G1 pink-ik 28 /
G1 loco 32), the frozen start state, and the grader provenance
(robobench scene class + EFE grader file, both mirrored).

Scope staging (2026-12-02): the 13 single-Franka OSC tasks resolve now
(franka_panda is registered); the 3 bimanual-Franka, 5 G1 pink-ik and
3 G1 loco tasks are ``pending`` until their embodiment/controller tracks
land (bimanual rig, pinocchio/pink QP, loco policy) — see the notes' P1
plan.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import yaml

from efe_import.paths import discover_repo_root

ROOT = discover_repo_root()
TASKS = ROOT / ".efe_stage/efe-git/tasks/embodiedswe"
ROBOBENCH = ROOT / ".efe_stage/embodiedswe_robobench"
OUT_KB = ROOT / "data/efe/compile/embodiedswe.yaml"

#: control track per preset suffix -> (robot key, action_dim, resolved?)
#: （长后缀优先：bimanual_franka.osc 也以 franka.osc 结尾）
_TRACKS = {
    "bimanual_franka.osc": ("franka_bimanual", 16, False),
    "g1.loco_pink_ik": ("unitree_g1", 32, False),
    "g1.pink_ik": ("unitree_g1", 28, False),
    "franka.osc": ("franka_panda_osc", 8, True),
}
_PENDING_REASON = {
    "bimanual_franka.osc": "双臂 Franka 台架未落地（P1 后续 track）",
    "g1.pink_ik": "G1 pink-ik 控制器未移植（pinocchio/pink QP track）",
    "g1.loco_pink_ik": "G1 行走策略未移植（loco_policy RL track，风险最高）",
}

_GRADER_SCENE_RE = re.compile(r"from robobench\.suites\.(?P<suite>\w+)\.scenes\.(?P<module>\w+) import (?P<cls>\w+)")


def _track_of(preset: str) -> tuple[str, str, bool]:
    for suffix, (robot, adim, resolved) in _TRACKS.items():
        if preset.endswith(suffix):
            return robot, adim, resolved
    raise SystemExit(f"embodiedswe: unknown preset track: {preset}")


def _grader_provenance(grader_rel: str, task_dir: Path) -> dict:
    """Scene class + module from the EFE grader file's robobench import.

    The grader ships only in the privileged task dir; the standard dir
    (which drives the KB) carries the same instance/task metadata.
    """
    priv = task_dir.with_name(task_dir.name.replace("-standard", "-privileged"))
    path = priv / "tests" / grader_rel
    out = {"grader_file": grader_rel}
    if path.is_file():
        m = _GRADER_SCENE_RE.search(path.read_text(encoding="utf-8"))
        if m:
            out["scene_module"] = f"robobench.suites.{m['suite']}.scenes.{m['module']}"
            out["scene_class"] = m["cls"]
            scene_py = ROBOBENCH / "suites" / m["suite"] / "scenes" / f"{m['module']}.py"
            out["scene_mirrored"] = scene_py.is_file()
    return out


def _robot_root_pose(inst: dict) -> tuple[list[float], list[float]]:
    """Frozen robot base (pos, quat wxyz) from the start_state vector."""
    ss = inst["start_state"]
    vec = ss["vector"]
    off = 0
    for entry, shape in ss["layout"]:
        n = 1
        for d in shape:
            n *= int(d)
        if entry == "/articulation/robot/root_pose":
            v = [float(x) for x in vec[off : off + n]]
            return v[:3], v[3:7]
        off += n
    raise SystemExit(f"{inst.get('preset')}: start_state has no robot root_pose")


def build_kb() -> tuple[dict, dict]:
    """The compile KB (+ an empty placements stub for pipeline symmetry)."""
    tasks: dict[str, dict] = {}
    pending: list[str] = []
    pending_reasons: dict[str, str] = {}
    for task_dir in sorted(TASKS.glob("*-standard")):
        name = task_dir.name[: -len("-standard")]
        sim = task_dir / "environment" / "sim"
        tj = json.loads((sim / "task.json").read_text(encoding="utf-8"))
        inst = json.loads((sim / "instance.json").read_text(encoding="utf-8"))
        preset = tj["preset"]
        robot, adim, resolved = _track_of(preset)
        if int(inst["action_dim"]) != adim:
            raise SystemExit(f"{name}: action_dim {inst['action_dim']} != track {adim}")
        record = {
            "family": preset,
            "goal": tj["success"],
            "text": tj["text"],
            "title": tj["title"],
            "robot": robot,
            "scene": "efe_world",
            "task_type": "efe_embodiedswe",
            # program-grading: the episode ends when solve(env) returns (or the
            # 4 h agent_timeout); this is only our runner's safety cap.
            "max_episode_steps": 20000,
            # OSC physics/control lattice: 1/240 s physics, one substep per
            # env step, control latched every 16 substeps (1/15 s).
            "simulation_overrides": {
                "dt": float(inst["physics_dt"]),
                "substeps": 1,
            },
            "success": {"type": "embodiedswe_verdict"},
            "embodiedswe": {
                "control": {
                    "mode": preset.rsplit(".", 2)[-2] + "." + preset.rsplit(".", 1)[-1],
                    "action_dim": adim,
                    "control_dt": float(inst["control_dt"]),
                    "physics_dt": float(inst["physics_dt"]),
                    "pos_scale": 0.02,
                    "rot_scale": 0.097,
                    "torque_limit": 100.0,
                },
                "instance": {
                    "seed": int(inst["seed"]),
                    "state_sha": inst["state_sha"],
                    "gpu_model": inst["gpu_model"],
                    "start_state": inst["start_state"],
                },
                "grader": _grader_provenance(tj["grader"], task_dir),
            },
            "world": {
                "mjcf_path": f"assets/embodiedswe/worlds/{name}.xml",
                "meta_path": f"assets/embodiedswe/worlds/{name}.meta.json",
            },
            "assets_task_relevant": [
                {
                    "name": "world",
                    "shape_type": "mjcf",
                    "mjcf_path": f"assets/embodiedswe/worlds/{name}.xml",
                    "position": [0.0, 0.0, 0.0],
                    "orientation": [1.0, 0.0, 0.0, 0.0],
                }
            ],
            "efe": {
                "fidelity": "frozen_state",
                "notes": "start_state 冻结实例逐字；世界 USD→MJCF 恢复（P1）",
            },
        }
        if resolved:
            # Frozen robot base pose (Isaac world frame == world MJCF frame);
            # the Franka spawns there instead of at the factory default.
            base_pos, base_quat = _robot_root_pose(inst)
            record["robot_kwargs"] = {
                "base_position": base_pos,
                "base_orientation": base_quat,
            }
            tasks[name] = record
        else:
            pending.append(name)
            pending_reasons[name] = _PENDING_REASON[preset.rsplit(".", 2)[-2] + "." + preset.rsplit(".", 1)[-1]]
    kb = {
        "suite": "embodiedswe",
        "robot": "franka_panda",
        "scene": "efe_world",
        "source": {
            "benchmark": "EmbodiedSWE (robobench @ 67f44e8a; EFE tasks/embodiedswe)",
            "repo": "mll-lab-nu/embodied-first-exam (tasks/embodiedswe)",
            "ref": "esw-instance/1 frozen start_state (seed 0)",
            "simulator": "embodiedswe",
            "robot": "franka-panda (OSC); bimanual/g1 pending",
            "note": "程序判分（solve(env)）套件：无 oracle 轨迹；判官=EFE grader + robobench 场景类移植",
        },
        "pending_tasks": sorted(pending),
        "pending_reasons": pending_reasons,
        "tasks": tasks,
    }
    return kb, {}


def resolve_suite(suite: str, inventory: dict | None = None) -> dict:
    """compile_efe_suite RESOLVERS interface (inventory cross-check only)."""
    kb, _ = build_kb()
    if inventory:
        inv_names = {t["name"] for t in inventory.get("tasks", [])}
        kb_names = set(kb["tasks"]) | set(kb["pending_tasks"])
        missing = inv_names - kb_names
        if missing:
            raise SystemExit(f"embodiedswe: inventory tasks not covered: {sorted(missing)}")
    return kb


def main() -> int:
    """Write (or ``--check``) the compile KB."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="re-render and diff")
    args = ap.parse_args()
    kb, _ = build_kb()
    text = yaml.safe_dump(kb, allow_unicode=True, sort_keys=False, width=120)
    if args.check:
        current = OUT_KB.read_text(encoding="utf-8") if OUT_KB.exists() else ""
        if current != text:
            print("embodiedswe.yaml is stale — rerun the resolver")
            return 1
        print("embodiedswe.yaml up to date")
        return 0
    OUT_KB.write_text(text, encoding="utf-8")
    print(f"wrote {OUT_KB} ({len(kb['tasks'])} tasks, {len(kb['pending_tasks'])} pending)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
