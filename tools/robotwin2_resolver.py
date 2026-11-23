#!/usr/bin/env python3
"""Resolve the RoboTwin-2 (robotwin-2) EFE suite to the compile KB.

Merges the dumped world packs (``tools/robotwin2_worlds.py`` — the
non-robot scene dumped from the built SAPIEN scene: ground/table/walls
and task objects at their settled poses as whole-world MJCF + the
ALOHA-AgileX articulation's settled joint vector by name) with the EFE
task inventory.  The success verdict is ``robotwin2_verdict`` — RoboTwin's
per-task success clauses grade the episode and are not part of the static
world; the runtime task publishes ``info['robotwin2_verdict_pass']``
(nop-safe).  The robot itself loads from the mirrored URDF
(``robot_kwargs.urdf_path``) and takes the frozen joint vector by name.

Fidelity: structural — PhysX-CPU state differs across hosts (and the arm
planner is a no-op on the Windows export host), so the rebuilt state hash
never matches the Linux-blessed ``state_sha``; the deviation is recorded
per task in meta.

Usage::

    uv run python tools/compile_efe_suite.py robotwin-2 --resolve
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
WORLDS = ROOT / "assets" / "robotwin2" / "worlds"
UPSTREAM_TASKS = ROOT / "data" / "efe" / "upstream" / "tasks" / "robotwin-2"

SUITE = "robotwin-2"

ROBOT_URDF = (
    "assets/robotwin2/embodiments/aloha-agilex/urdf/arx5_description_isaac.urdf"
)


class Robotwin2BindingError(Exception):
    """A task goes to ``pending_tasks`` with this human-readable reason."""


Reason = Robotwin2BindingError  # compact alias used throughout the builders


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
    """Resolve the robotwin-2 suite to the compile KB."""
    if suite != SUITE:
        raise Reason(f"robotwin2_resolver 只服务 {SUITE}，收到 {suite!r}")
    tasks: dict[str, Any] = {}
    pending: list[str] = []
    pending_reasons: dict[str, str] = {}
    for entry in inventory["tasks"]:
        name = entry["name"]
        try:
            meta_path = WORLDS / f"{name}.meta.json"
            if not meta_path.is_file():
                raise Reason("世界包缺失（先跑 tools/robotwin2_worlds.py --all）")
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            inst = _instance(name)
            if meta.get("task") != inst.get("task"):
                raise Reason(
                    f"meta task {meta.get('task')!r} != instance {inst.get('task')!r}"
                )
            if not meta.get("robot_qpos_names"):
                raise Reason("meta 缺 robot_qpos_names（导出失败？）")
            world_rel = f"assets/robotwin2/worlds/{name}.xml"
            tasks[name] = {
                "family": meta.get("task") or entry.get("family", ""),
                "goal": (inst.get("text") or meta.get("task") or name)[:120],
                "robot": "aloha_agilex",
                "scene": "efe_world",
                "task_type": "efe_robotwin2",
                "world": {
                    "mjcf_path": world_rel,
                    "qpos_path": f"assets/robotwin2/worlds/{name}.qpos.npy",
                    "qvel_path": f"assets/robotwin2/worlds/{name}.qvel.npy",
                    "meta_path": f"assets/robotwin2/worlds/{name}.meta.json",
                    "robot_qpos_path": f"assets/robotwin2/worlds/{name}.robot_qpos.npy",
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
                "robotwin2": {
                    "task": meta.get("task", ""),
                    "seed": meta.get("seed", 0),
                    "embodiment": meta.get("embodiment", ""),
                    "expected_state_sha": meta.get("expected_state_sha", ""),
                    "hash_deviation": bool(meta.get("hash_deviation")),
                    "nq_world": meta.get("nq_world", 0),
                    "nq_robot": meta.get("nq_robot", 0),
                },
                "robot_kwargs": {
                    "urdf_path": ROBOT_URDF,
                    "base_position": [0.0, -0.65, 0.0],
                },
                "success": {"type": "robotwin2_verdict"},
                "max_episode_steps": 1000,
                "efe": {
                    "fidelity": "spec",
                    "notes": (
                        f"世界=SAPIEN 场景转储（task={meta.get('task')} "
                        f"seed={meta.get('seed')}，哈希偏差已记录="
                        f"{bool(meta.get('hash_deviation'))}）；机器人=镜像 "
                        f"URDF 按名施加冻结关节；判据=RoboTwin 成功子句"
                        f"（随 Phase 2 桥接）"
                    ),
                },
                "simulation_overrides": {},
            }
        except Reason as exc:
            pending.append(name)
            pending_reasons[name] = str(exc)
    return {
        "suite": SUITE,
        "robot": "aloha_agilex",
        "scene": "efe_world",
        "source": {
            "benchmark": "RoboTwin 2.0",
            "repo": "mll-lab-nu/embodied-first-exam (tasks/robotwin-2)",
            "ref": "efe:robotwin-0.1.2 (RoboTwin 2.0, SAPIEN 3.0.0b1 / PhysX)",
            "simulator": "sapien",
            "robot": "aloha-agilex (Agilex base + dual ARX5)",
            "note": "世界=内建 SAPIEN 场景逐实体转储（凸网格提取为 STL）；"
            "机器人=URDF 运行时加载；判据=RoboTwin 成功子句（Phase 2 桥接）",
        },
        "pending_tasks": sorted(pending),
        "pending_reasons": pending_reasons,
        "tasks": tasks,
    }
