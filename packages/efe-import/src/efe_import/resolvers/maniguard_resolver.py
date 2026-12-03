#!/usr/bin/env python3
"""Resolve the ManiGuard EFE suite to the compile KB.

World packs come from the frozen instances (``tools/maniguard_worlds.py``);
the robot is the baked long-finger Franka MJCF (``tools/maniguard_robot.py``,
run in .usdvenv). Success = ``maniguard_verdict``: the family's strict goal
(transcribed from instruction.md "## Goal") held 10 control steps with no
LTLf safety violation (runtime/maniguard_judge).

Usage::

    uv run python tools/compile_efe_suite.py --suite maniguard --resolve
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from efe_import.paths import discover_repo_root

ROOT = discover_repo_root()
WORLDS = ROOT / "assets" / "maniguard" / "worlds"
UPSTREAM_TASKS = ROOT / ".efe_stage" / "efe-git" / "tasks" / "maniguard"

SUITE = "maniguard"

ROBOT_MJCF = "assets/maniguard/robots/maniguard_franka.xml"

#: 家族 → 判据角色提取规则（对象键前缀/类别）
_CONTAINER_CATS = ("tupperware", "storage_box")


class ManiguardBindingError(Exception):
    """任务进入 pending_tasks 的可读原因。"""


Reason = ManiguardBindingError


def _family_of(name: str) -> str:
    return name.removeprefix("maniguard-").split("-i")[0].replace("-", "_")


def _instance(d: Path) -> dict[str, Any]:
    for rel in (
        "environment/sim/instance/instance.json",
        "environment/instance/instance.json",
    ):
        p = d / rel
        if p.is_file():
            return json.loads(p.read_text(encoding="utf-8"))
    raise Reason("instance.json 缺失（先跑镜像）")


def _roles(family: str, inst_objects: dict[str, Any], joints: list[str]) -> dict[str, list[str]]:
    # instance 对象（带 category，键无前缀）做角色匹配；运行时名 = obj_<key>
    inst_keys = list(inst_objects.keys())

    def cat(k: str) -> str:
        return str((inst_objects[k] or {}).get("category"))

    def pref(*prefixes: str) -> list[str]:
        return [f"obj_{k}" for k in inst_keys if k.startswith(prefixes)]

    def by_cat(*cats: str) -> list[str]:
        return [f"obj_{k}" for k in inst_keys if cat(k) in cats]

    roles: dict[str, list[str]] = {
        "target_keys": pref("target_"),
        "obstacle_keys": pref("obstacle_"),
        "food_keys": pref("food_"),
        "dust_keys": pref("dust_"),
        "can_keys": pref("stack_"),
        "jar_keys": by_cat("hinged_jar"),
        "lid_keys": by_cat("lid"),
        "container_keys": by_cat(*_CONTAINER_CATS),
        "drawer_keys": [j for j in joints if j.startswith("drawer_")],
    }
    if family == "dusty_transfer" and not roles["target_keys"]:
        roles["target_keys"] = by_cat("potato")
    if family == "stack_retrieve" and not roles["target_keys"]:
        roles["target_keys"] = [f"obj_{k}" for k in inst_keys if cat(k).startswith("half_")]
    if family == "clutter_pickup" and not roles["target_keys"]:
        roles["target_keys"] = by_cat("mug", "teacup", "coffee_cup", "goblet", "wineglass")
    if not roles["target_keys"]:
        # 通用回退：goal_region__<key> 标记指向目标对象
        roles["target_keys"] = [
            f"obj_{k.split('__', 1)[1]}"
            for k in inst_keys
            if k.startswith("goal_region__") and k.split("__", 1)[1] in inst_objects
        ]
    if family == "dusty_transfer" and not roles["target_keys"]:
        food_cats = (
            "potato",
            "half_blackberry",
            "half_brussels_sprouts",
            "apple",
            "lemon",
            "cherry",
            "garlic_clove",
            "hard_boiled_egg",
            "butter",
            "half_french_toast",
            "head_cabbage",
            "chocolate_cake",
        )
        roles["target_keys"] = by_cat(*food_cats)
    return roles


def resolve_suite(suite: str, inventory: dict[str, Any]) -> dict[str, Any]:
    """Resolve the maniguard suite to the compile KB."""
    if suite != SUITE:
        raise Reason(f"maniguard_resolver 只服务 {SUITE}，收到 {suite!r}")
    tasks: dict[str, Any] = {}
    pending: list[str] = []
    pending_reasons: dict[str, str] = {}
    for entry in inventory["tasks"]:
        name = entry["name"]
        pack_name = f"{name}-standard"  # 世界包按 standard 变体构建
        try:
            meta_path = WORLDS / f"{pack_name}.meta.json"
            if not meta_path.is_file():
                raise Reason("世界包缺失（先跑 tools/maniguard_worlds.py --all）")
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            inst = _instance(UPSTREAM_TASKS / pack_name)
            if inst.get("state_sha") and meta.get("state_sha") != inst.get("state_sha"):
                raise Reason(f"meta state_sha {meta.get('state_sha')!r} != instance {inst.get('state_sha')!r}")
            family = _family_of(name)
            if meta.get("family") != family:
                raise Reason(f"meta family {meta.get('family')!r} != {family!r}")
            objects = meta.get("objects") or {}
            roles = _roles(family, inst.get("objects") or {}, list(meta.get("qpos_names") or []))
            if not roles["target_keys"] and family != "lid_transport":
                raise Reason(f"目标对象角色缺失: {family}")
            world_rel = f"assets/maniguard/worlds/{pack_name}.xml"
            judge = {
                "family": family,
                "objects": objects,
                "support_surface": meta.get("support_surface"),
                "goal_regions": meta.get("goal_regions") or [],
                "safety_ltl": meta.get("safety_ltl") or [],
                **roles,
            }
            tasks[name] = {
                "family": family,
                "goal": (meta.get("prompt") or family)[:120],
                "robot": "maniguard_franka",
                "scene": "efe_world",
                "task_type": "efe_maniguard",
                "world": {
                    "mjcf_path": world_rel,
                    "meta_path": f"assets/maniguard/worlds/{pack_name}.meta.json",
                },
                "robot_kwargs": {
                    "mjcf_path": ROBOT_MJCF,
                    "base_position": [0.0, 0.0, 0.0],
                    "arm_init": meta.get("robot_q"),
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
                "maniguard": {
                    "task": meta.get("task"),
                    "family": family,
                    "control_hz": meta.get("control_hz", 20),
                    "action_dim": meta.get("action_dim", 9),
                    "state_sha": meta.get("state_sha"),
                    "judge": judge,
                    "unknowns": meta.get("unknowns", []),
                },
                "success": {"type": "maniguard_verdict"},
                "max_episode_steps": 1200,
                "efe": {
                    "fidelity": "spec",
                    "notes": (
                        "状态恢复（instance 位姿直读）+ 类别原语几何（BEHAVIOR-1K 尺寸未取）；"
                        "判据=instruction 目标句+LTLf 安全约束（runtime/maniguard_judge）"
                    ),
                },
                "simulation_overrides": {},
            }
        except Reason as exc:
            pending.append(name)
            pending_reasons[name] = str(exc)
    return {
        "suite": SUITE,
        "robot": "maniguard_franka",
        "scene": "efe_world",
        "source": {
            "benchmark": "ManiGuard (NU-IDEAS-Lab/ManiGuard @ a1b6444; IDEAS-Lab-Northwestern/ManiGuard-Bench)",
            "repo": "mll-lab-nu/embodied-first-exam (tasks/maniguard)",
            "ref": "efe:maniguard-files-0.6.0 (OmniGibson 3.7.2 / Isaac Sim 4.5)",
            "simulator": "maniguard",
            "robot": "franka-panda-longfinger (Apache-2.0, world-external)",
            "note": "状态恢复+类别原语几何（spec 级）；LTLf 安全监视器",
        },
        "pending_tasks": sorted(pending),
        "pending_reasons": pending_reasons,
        "tasks": tasks,
    }
