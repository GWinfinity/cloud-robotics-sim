#!/usr/bin/env python3
"""Resolve the RoboPaint EFE suite to the compile KB.

Merges the generated world packs (``tools/robopaint_worlds.py`` — one
whole-world MJCF per task, generated from ``instance.json`` facts: sheets,
paint plate/wells, Franka at ``robot_base`` with the frozen ``robot_qpos``)
with the EFE task inventory.  The success verdict is ``robopaint_verdict``
— the picture scorer (per-medium brush physics + target-image metrics:
de_mean/de_p90/ssim/edge_corr/paint_iou/...) grades the painted canvas and
is not part of the static world; the runtime task publishes
``info['robopaint_verdict_pass']`` (nop-safe).  ``max_episode_steps`` is
the instance's own cap.

Fidelity: spec-level — the scene geometry is parameterised straight from
``instance.json``; table thickness, brush shape and gripper posture are
declared approximations; brush-medium physics (libmypaint /
calligraphy models) is the Phase 2 verdict bridge.

Usage::

    uv run python tools/compile_efe_suite.py robopaint --resolve
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
WORLDS = ROOT / "assets" / "robopaint" / "worlds"
UPSTREAM_TASKS = ROOT / "data" / "efe" / "upstream" / "tasks" / "robopaint"

SUITE = "robopaint"


class RobopaintBindingError(Exception):
    """A task goes to ``pending_tasks`` with this human-readable reason."""


Reason = RobopaintBindingError  # compact alias used throughout the builders


def _instance(task_name: str) -> dict[str, Any]:
    """Read the mirrored EFE instance.json for one task (the standard mode)."""
    for suffix in ("-standard", "-privileged"):
        path = (
            UPSTREAM_TASKS
            / f"{task_name}{suffix}"
            / "environment"
            / "sim"
            / "instance.json"
        )
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
    raise Reason("EFE instance.json 缺失（先镜像上游任务目录）")


def resolve_suite(suite: str, inventory: dict[str, Any]) -> dict[str, Any]:
    """Resolve the robopaint suite to the compile KB."""
    if suite != SUITE:
        raise Reason(f"robopaint_resolver 只服务 {SUITE}，收到 {suite!r}")
    tasks: dict[str, Any] = {}
    pending: list[str] = []
    pending_reasons: dict[str, str] = {}
    for entry in inventory["tasks"]:
        name = entry["name"]
        try:
            meta_path = WORLDS / f"{name}.meta.json"
            if not meta_path.is_file():
                raise Reason("世界包缺失（先跑 tools/robopaint_worlds.py --all）")
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            inst = _instance(name)
            if meta.get("task") != inst.get("task"):
                raise Reason(
                    f"meta task {meta.get('task')!r} != instance {inst.get('task')!r}"
                )
            max_steps = int(inst.get("max_steps") or 0)
            if max_steps <= 0:
                raise Reason("instance.json max_steps 缺失")
            world_rel = f"assets/robopaint/worlds/{name}.xml"
            tasks[name] = {
                "family": meta.get("family") or entry.get("family", ""),
                "goal": (meta.get("family") or name)[:120],
                "robot": "franka_panda",
                "scene": "efe_world",
                "task_type": "efe_robopaint",
                "world": {
                    "mjcf_path": world_rel,
                    "qpos_path": f"assets/robopaint/worlds/{name}.qpos.npy",
                    "qvel_path": f"assets/robopaint/worlds/{name}.qvel.npy",
                    "meta_path": f"assets/robopaint/worlds/{name}.meta.json",
                },
                "assets_task_relevant": [
                    {
                        "name": "world",
                        "shape_type": "mjcf",
                        "mjcf_path": world_rel,
                        "position": [0.0, 0.0, 0.0],
                        "orientation": [1.0, 0.0, 0.0, 0.0],
                        "static": True,
                    }
                ],
                "robopaint": {
                    "family": meta.get("family", ""),
                    "medium": meta.get("medium", ""),
                    "sim_hz": meta.get("sim_hz"),
                    "control_hz": meta.get("control_hz"),
                    "max_steps": max_steps,
                    "success": meta.get("success"),
                    "truth_sha": meta.get("truth_sha"),
                    "n_wells": len((meta.get("wells") or {}).get("wells", [])),
                },
                "success": {"type": "robopaint_verdict"},
                "max_episode_steps": max_steps,
                "efe": {
                    "fidelity": "spec",
                    "notes": (
                        f"世界=instance.json 参数生成（medium={meta.get('medium')} "
                        f"wells={len((meta.get('wells') or {}).get('wells', []))}）；"
                        f"判据=画笔介质物理+目标图画分（{max_steps} 步，随 Phase 2 桥接）"
                    ),
                },
                "simulation_overrides": {},
            }
        except Reason as exc:
            pending.append(name)
            pending_reasons[name] = str(exc)
    return {
        "suite": SUITE,
        "robot": "franka_panda",
        "scene": "efe_world",
        "source": {
            "benchmark": "RoboPaint",
            "repo": "mll-lab-nu/embodied-first-exam (tasks/robopaint)",
            "ref": "efe:robopaint-0.2.0 (ManiSkill 3.0.1 / SAPIEN 3.0.3)",
            "simulator": "maniskill",
            "robot": "franka-panda",
            "note": "世界=instance.json 参数直生成（spec 级）；判据=画笔介质物理+"
            "目标图评分（verdict 桥接随 Phase 2）",
        },
        "pending_tasks": sorted(pending),
        "pending_reasons": pending_reasons,
        "tasks": tasks,
    }
