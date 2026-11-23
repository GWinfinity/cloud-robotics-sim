#!/usr/bin/env python3
"""Resolve the MolmoSpaces (molmospaces) EFE suite to the compile KB.

Merges the composed world packages (``tools/molmospaces_worlds.py`` — each
task's frozen episode built from the ``efe:molmospaces-0.2.5`` image with
molmo-spaces 0.2.9 / MuJoCo 3.5.0, exported as whole-world MJCF + frozen
qpos/qvel + meta) with the EFE task inventory.  The success verdict is
``molmospaces_verdict`` — upstream's ``task.judge_success()`` grades the
final state and is not part of the static export; the runtime task
publishes ``info['molmospaces_verdict_pass']`` (nop-safe: missing info is a
failure).  ``max_episode_steps`` is the episode horizon upstream computed.

Usage::

    uv run python tools/compile_efe_suite.py molmospaces --resolve
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
WORLDS = ROOT / "assets" / "molmospaces" / "worlds"
UPSTREAM_TASKS = ROOT / "data" / "efe" / "upstream" / "tasks" / "molmospaces"

SUITE = "molmospaces"

#: Refs recorded in the KB ``source`` block (kept in sync with
#: ``tools/molmospaces_worlds.py``).
IMAGE_REF = "efe:molmospaces-0.2.5 (molmo-spaces 0.2.9, MuJoCo 3.5.0)"

#: robot_config -> runtime robot registry name (the robot lives inside the
#: whole-world MJCF; the registry name only satisfies the loader).
ROBOTS = {
    "FrankaRobotConfig": "franka_droid",
    "RBY1Config": "rby1",
    "RBY1MConfig": "rby1m",
}


class MolmoBindingError(Exception):
    """A task goes to ``pending_tasks`` with this human-readable reason."""


Reason = MolmoBindingError  # compact alias used throughout the builders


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
    """Resolve the molmospaces suite to the compile KB."""
    if suite != SUITE:
        raise Reason(f"molmospaces_resolver 只服务 {SUITE}，收到 {suite!r}")
    tasks: dict[str, Any] = {}
    pending: list[str] = []
    pending_reasons: dict[str, str] = {}
    for entry in inventory["tasks"]:
        name = entry["name"]
        try:
            meta_path = WORLDS / f"{name}.meta.json"
            if not meta_path.is_file():
                raise Reason("世界包缺失（先跑 tools/molmospaces_worlds.py --all）")
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            inst = _instance(name)
            episode = inst.get("episode") or {}
            if meta.get("episode", {}).get("house_index") != episode.get(
                "house_index"
            ) or meta.get("episode", {}).get("scene_dataset") != episode.get(
                "scene_dataset"
            ):
                raise Reason("meta episode 与 instance.json 不一致（重新导出）")
            robot_config = inst.get("robot_config", "")
            robot = ROBOTS.get(robot_config, "franka_droid")
            horizon = int(meta.get("horizon") or 0)
            if horizon <= 0:
                raise Reason("meta horizon 缺失（导出失败？）")
            world_rel = f"assets/molmospaces/worlds/{name}.xml"
            tasks[name] = {
                "family": meta.get("family") or entry.get("family", ""),
                "goal": (meta.get("family") or name)[:120],
                "robot": robot,
                "scene": "efe_world",
                "task_type": "efe_molmospaces",
                "world": {
                    "mjcf_path": world_rel,
                    "qpos_path": f"assets/molmospaces/worlds/{name}.qpos.npy",
                    "qvel_path": f"assets/molmospaces/worlds/{name}.qvel.npy",
                    "meta_path": f"assets/molmospaces/worlds/{name}.meta.json",
                },
                "assets_task_relevant": [
                    {
                        "name": "world",
                        "shape_type": "mjcf",
                        "mjcf_path": world_rel,
                        "position": [0.0, 0.0, 0.0],
                        "orientation": [1.0, 0.0, 0.0, 0.0],
                        "static": True,
                        "properties": {"decompose_object_error_threshold": float("inf")},
                    }
                ],
                "molmospaces": {
                    "robot_config": robot_config,
                    "scene_dataset": episode.get("scene_dataset", ""),
                    "house_index": episode.get("house_index", -1),
                    "policy_dt_ms": meta.get("policy_dt_ms"),
                    "horizon": horizon,
                    "state_sha": meta.get("state_sha", ""),
                    "action_dim": meta.get("action_dim", 0),
                },
                "success": {"type": "molmospaces_verdict"},
                "max_episode_steps": horizon,
                "efe": {
                    "fidelity": "spec",
                    "notes": (
                        f"世界=molmo-spaces 0.2.9 冻结 episode 导出"
                        f"（{episode.get('scene_dataset')} house={episode.get('house_index')} "
                        f"state_sha={str(meta.get('state_sha', ''))[:12]}）；"
                        f"判据=upstream judge_success()（{horizon} 步，随 Phase 2 桥接）"
                    ),
                },
                "simulation_overrides": {},
            }
        except Reason as exc:
            pending.append(name)
            pending_reasons[name] = str(exc)
    return {
        "suite": SUITE,
        "robot": "franka_droid",
        "scene": "efe_world",
        "source": {
            "benchmark": "MoLMoSpaces",
            "repo": "mll-lab-nu/embodied-first-exam (tasks/molmospaces)",
            "ref": IMAGE_REF,
            "simulator": "mujoco",
            "robot": "franka_droid / rainbow rby1",
            "note": "世界=efe:molmospaces-0.2.5 镜像内 molmo-spaces 0.2.9 组合导出"
            "（MjSpec.compile 边界捕获）；判据=upstream judge_success()"
            "（verdict 桥接随 Phase 2）",
        },
        "pending_tasks": sorted(pending),
        "pending_reasons": pending_reasons,
        "tasks": tasks,
    }
