#!/usr/bin/env python3
"""Resolve the PandaDyn (pandadyn) EFE suite to the compile KB.

Merges the dumped whole-world packs (``tools/pandadyn_worlds.py`` — arms,
motorized fixture carts and task objects dumped from the built ManiSkill /
SAPIEN scene as ONE whole-world MJCF + the frozen world DOF vector with
component names) with the EFE task inventory.  The success verdict is
``pandadyn_verdict`` — PandaDyn's per-phase event ledger grades the
episode (phases completed in order, no safety-limit or failure events) and
is not part of the static world; the runtime task publishes
``info['pandadyn_verdict_pass']`` (nop-safe).  Unlike robotwin-2 there is
no robot split: both Panda arms live inside the world asset.

Dynamics note: pinocchio has no Windows wheels, so the export host patches
``tools/pandadyn_mini_pin.py`` (quadrants qd_rbd RBD kernel) in as
SAPIEN's pinocchio model; FK is validated to 1.5e-6 m against SAPIEN
ground truth, and the same CRBA mass matrix feeds the torque servo.

Fidelity: structural — PhysX-CPU state differs across hosts, so the
rebuilt state hash never matches the Linux-blessed ``initial_sha``; the
deviation is recorded per task in meta.

Usage::

    uv run python tools/compile_efe_suite.py --suite pandadyn --resolve
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
WORLDS = ROOT / "assets" / "pandadyn" / "worlds"
UPSTREAM_TASKS = ROOT / "data" / "efe" / "upstream" / "tasks" / "pandadyn"

SUITE = "pandadyn"


class PandadynBindingError(Exception):
    """A task goes to ``pending_tasks`` with this human-readable reason."""


Reason = PandadynBindingError  # compact alias used throughout the builders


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
    """Resolve the pandadyn suite to the compile KB."""
    if suite != SUITE:
        raise Reason(f"pandadyn_resolver 只服务 {SUITE}，收到 {suite!r}")
    tasks: dict[str, Any] = {}
    pending: list[str] = []
    pending_reasons: dict[str, str] = {}
    for entry in inventory["tasks"]:
        name = entry["name"]
        try:
            meta_path = WORLDS / f"{name}.meta.json"
            if not meta_path.is_file():
                raise Reason("世界包缺失（先跑 tools/pandadyn_worlds.py --all）")
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            inst = _instance(name)
            if meta.get("task") != inst.get("task"):
                raise Reason(
                    f"meta task {meta.get('task')!r} != instance {inst.get('task')!r}"
                )
            if not meta.get("qpos_names"):
                raise Reason("meta 缺 qpos_names（导出失败？）")
            world_rel = f"assets/pandadyn/worlds/{name}.xml"
            tasks[name] = {
                "family": meta.get("task") or entry.get("family", ""),
                "goal": (inst.get("text") or meta.get("task") or name)[:120],
                "robot": "pandadyn_baked",
                "scene": "efe_world",
                "task_type": "efe_pandadyn",
                "world": {
                    "mjcf_path": world_rel,
                    "qpos_path": f"assets/pandadyn/worlds/{name}.qpos.npy",
                    "qvel_path": f"assets/pandadyn/worlds/{name}.qvel.npy",
                    "meta_path": f"assets/pandadyn/worlds/{name}.meta.json",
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
                "pandadyn": {
                    "task": meta.get("task", ""),
                    "env_id": meta.get("env_id", ""),
                    "seed": meta.get("seed", 0),
                    "expected_state_sha": meta.get("expected_state_sha", ""),
                    "hash_deviation": bool(meta.get("hash_deviation")),
                    "nq_world": meta.get("nq_world", 0),
                    "n_arms": len(meta.get("arms") or {}),
                    "horizon_s": meta.get("horizon_s", 0.0),
                },
                "success": {"type": "pandadyn_verdict"},
                "max_episode_steps": 1000,
                "efe": {
                    "fidelity": "spec",
                    "notes": (
                        f"世界=SAPIEN 场景整包转储（task={meta.get('task')} "
                        f"seed={meta.get('seed')}，哈希偏差已记录="
                        f"{bool(meta.get('hash_deviation'))}，双臂+电动夹具"
                        f"+道具同包）；动力学=quadrants qd_rbd 替代 "
                        f"pinocchio（FK 1.5e-6 m）；判据=PandaDyn 分阶段"
                        f"事件账本（随 Phase 2 桥接）"
                    ),
                },
                "simulation_overrides": {},
            }
        except Reason as exc:
            pending.append(name)
            pending_reasons[name] = str(exc)
    return {
        "suite": SUITE,
        "robot": "pandadyn_baked",
        "scene": "efe_world",
        "source": {
            "benchmark": "PandaDyn (Panda Dynamic Scenes)",
            "repo": "mll-lab-nu/embodied-first-exam (tasks/pandadyn)",
            "ref": "efe:pandadyn-0.1.0 (ManiSkill 3.0.1 / SAPIEN 3.0.3 / PhysX CPU)",
            "simulator": "sapien",
            "robot": "franka-panda x1/x2 + motorized fixture carts (world-baked)",
            "note": "世界=整包转储（凸网格→STL、动态体→freebody、冻结 qpos 按名记录）；"
            "pinocchio 无 Windows 轮，以 quadrants qd_rbd 替代（FK 1.5e-6 m）；"
            "判据=分阶段事件账本（Phase 2 桥接），Phase 1 编译到 nop 门 + 引擎冒烟",
        },
        "pending_tasks": sorted(pending),
        "pending_reasons": pending_reasons,
        "tasks": tasks,
    }
