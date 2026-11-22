#!/usr/bin/env python3
"""Resolve the Embodied Olympics - Match EFE suite to the compile knowledge base.

Merges the composed world packages (``tools/match_worlds.py`` — each task's
genuine plugin Match built on the Dockerfile-assembled stage, exported as
whole-world MJCF + frozen qpos/qvel + meta) with the EFE task inventory into
compiled task entries. The success verdict is ``match_verdict`` — the duel
referees (scores, serve rules, hit chains) and the scripted opponents are
runtime layers of the upstream stack and are not part of the static export;
the runtime task publishes ``info['match_verdict_pass']`` (nop-safe: missing
info is a failure). ``max_episode_steps`` is a suite default (the lockstep
budget is wall-clock based upstream).

Usage::

    uv run python tools/compile_efe_suite.py embodied-olympics-match --resolve
"""

from __future__ import annotations

import json
import re
import tomllib
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
WORLDS = ROOT / "assets" / "olympics-match" / "worlds"
UPSTREAM_TASKS = (
    ROOT / "data" / "efe" / "upstream" / "tasks" / "embodied-olympics-match"
)

SUITE = "embodied-olympics-match"

#: Wall-clock-heavy duels: a generous step cap for the nop gate.
DEFAULT_MAX_STEPS = 30000

#: Refs recorded in the KB ``source`` block (kept in sync with
#: ``tools/match_worlds.py``).
IMAGES_REF = (
    "efe:embodied-olympics-match-0.1.0 + files-0.3.0 + soccer-0.1.0 "
    "+ tabletennisg1-0.1.0"
)


class MatchBindingError(Exception):
    """A task goes to ``pending_tasks`` with this human-readable reason."""


Reason = MatchBindingError  # compact alias used throughout the builders


def _task_toml(task_name: str) -> dict[str, Any]:
    for suffix in ("-standard", "-privileged", "-realtime"):
        path = UPSTREAM_TASKS / f"{task_name}{suffix}" / "task.toml"
        if path.is_file():
            return tomllib.loads(path.read_text(encoding="utf-8"))
    raise Reason("上游 task.toml 缺失（先镜像任务目录）")


def _robot_name(robot: str) -> str:
    """Sanitize the upstream robot id into a runtime robot registry name."""
    return re.sub(r"[^a-z0-9]+", "_", robot.lower()).strip("_")


def resolve_suite(suite: str, inventory: dict[str, Any]) -> dict[str, Any]:
    """Resolve the Embodied Olympics - Match suite to the compile KB."""
    if suite != SUITE:
        raise Reason(f"match_resolver 只服务 {SUITE}，收到 {suite!r}")
    tasks: dict[str, Any] = {}
    pending: list[str] = []
    pending_reasons: dict[str, str] = {}
    for entry in inventory["tasks"]:
        name = entry["name"]
        try:
            meta_path = WORLDS / f"{name}.meta.json"
            if not meta_path.is_file():
                raise Reason("世界包缺失（先跑 tools/match_worlds.py --all）")
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            toml = _task_toml(name)
            md = toml.get("metadata") or {}
            family = md.get("family", "")
            sport_guess = meta.get("sport", "").replace("_", "")
            if (
                family
                and sport_guess
                and not family.replace("_", "").startswith(sport_guess)
            ):
                raise Reason(
                    f"meta sport {meta.get('sport')!r} 与 toml family {family!r} 不相关"
                )
            robot = _robot_name(md.get("robot") or entry.get("robot") or "")
            world_rel = f"assets/olympics-match/worlds/{name}.xml"
            tasks[name] = {
                "family": md.get("family", ""),
                "goal": (toml.get("task") or {}).get("description", "")[:120],
                "robot": robot,
                "scene": "efe_world",
                "task_type": "efe_olympics_match",
                "world": {
                    "mjcf_path": world_rel,
                    "qpos_path": f"assets/olympics-match/worlds/{name}.qpos.npy",
                    "qvel_path": f"assets/olympics-match/worlds/{name}.qvel.npy",
                    "meta_path": f"assets/olympics-match/worlds/{name}.meta.json",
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
                "match": {
                    "family": md.get("family", ""),
                    "sport": meta.get("sport", ""),
                    "format": meta.get("format", ""),
                    "seed": meta.get("seed", 0),
                    "seats": meta.get("seats", ""),
                    "robot": md.get("robot", ""),
                    "opponent_level": md.get("opponent_level"),
                    "protocol": md.get("protocol", ""),
                },
                "success": {"type": "match_verdict"},
                "max_episode_steps": DEFAULT_MAX_STEPS,
                "efe": {
                    "fidelity": "spec",
                    "notes": (
                        f"世界=match 镜像插件组合导出（sport={meta.get('sport')} "
                        f"format={meta.get('format')} seed={meta.get('seed')}）；"
                        f"判据=对抗裁判规则（得分/发球权/击球链，"
                        f"随 Phase 2 桥接，参考 efe_judge 模式）"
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
            "benchmark": "Embodied Olympics - Match",
            "repo": "mll-lab-nu/embodied-first-exam (tasks/embodied-olympics-match)",
            "ref": IMAGES_REF,
            "simulator": "mujoco",
            "robot": "franka_panda / booster_t1 / unitree_g1 / ssl_robot / foosball_rods",
            "note": "世界=efe:embodied-olympics-match 镜像插件（Dockerfile 组装 /srv）"
            "组合导出；判据=对抗裁判（verdict 桥接随 Phase 2）",
        },
        "pending_tasks": sorted(pending),
        "pending_reasons": pending_reasons,
        "tasks": tasks,
    }
