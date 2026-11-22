#!/usr/bin/env python3
"""Resolve the Embodied Olympics - Fun EFE suite to the compile knowledge base.

Merges the composed world packages (``tools/olympics_worlds.py`` — each
family's venue composed by the pinned ``rfo`` 0.5.0 framework + RoboOlympics
robot library and exported as whole-world MJCF + frozen qpos/qvel + meta)
with the EFE task inventory into compiled task entries.  The success verdict
is ``rfo_verdict`` — the upstream referee (rfo/referee.py + the family's
stage latch rules) is a runtime layer over the physics and is not part of
the static world export; the runtime task publishes ``info['rfo_verdict_pass']``
(nop-safe: missing info is a failure).  ``max_episode_steps`` is the
instance's own cap (``t0.horizon_steps`` control steps at ``control_dt``).

Usage::

    uv run python tools/compile_efe_suite.py embodied-olympics-fun --resolve
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
WORLDS = ROOT / "assets" / "olympics-fun" / "worlds"
UPSTREAM_TASKS = ROOT / "data" / "efe" / "upstream" / "tasks" / "embodied-olympics-fun"

SUITE = "embodied-olympics-fun"

#: Refs recorded in the KB ``source`` block (kept in sync with
#: ``tools/olympics_worlds.py``).
RFO_REF = "efe:embodied-olympics-fun-files-0.5.0"
SIM_REF = "efe:embodied-olympics-fun-0.2.1 (roboolympics 7df999b3f, athletics-v3)"


class OlympicsBindingError(Exception):
    """A task goes to ``pending_tasks`` with this human-readable reason."""


Reason = OlympicsBindingError  # compact alias used throughout the builders


def _instance(task_name: str) -> dict[str, Any]:
    """Read the mirrored EFE instance.json for one task (the standard mode)."""
    for suffix in ("-standard", "-privileged", "-realtime"):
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
    """Resolve the Embodied Olympics - Fun suite to the compile KB."""
    if suite != SUITE:
        raise Reason(f"olympics_resolver 只服务 {SUITE}，收到 {suite!r}")
    tasks: dict[str, Any] = {}
    pending: list[str] = []
    pending_reasons: dict[str, str] = {}
    for entry in inventory["tasks"]:
        name = entry["name"]
        try:
            meta_path = WORLDS / f"{name}.meta.json"
            if not meta_path.is_file():
                raise Reason("世界包缺失（先跑 tools/olympics_worlds.py --all）")
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            inst = _instance(name)
            if meta.get("family") != inst.get("family"):
                raise Reason(
                    f"meta family {meta.get('family')!r} != instance {inst.get('family')!r}"
                )
            t0 = inst.get("t0") or {}
            max_steps = int(t0.get("horizon_steps") or 0)
            if max_steps <= 0:
                raise Reason("instance.json t0.horizon_steps 缺失")
            robot = inst.get("robot") or meta.get("robot")
            control_dt = float(t0.get("control_dt", 0.01))
            world_rel = f"assets/olympics-fun/worlds/{name}.xml"
            tasks[name] = {
                "family": inst.get("family", ""),
                "goal": (inst.get("title") or "").strip()[:120],
                "robot": "unitree_g1" if robot == "unitree_g1" else "unitree_h1",
                "scene": "efe_world",
                "task_type": "efe_olympics_fun",
                "world": {
                    "mjcf_path": world_rel,
                    "qpos_path": f"assets/olympics-fun/worlds/{name}.qpos.npy",
                    "qvel_path": f"assets/olympics-fun/worlds/{name}.qvel.npy",
                    "meta_path": f"assets/olympics-fun/worlds/{name}.meta.json",
                    "sim_dir": f"data/efe/upstream/tasks/embodied-olympics-fun/{name}-standard/environment/sim",
                    "instance": f"data/efe/upstream/tasks/embodied-olympics-fun/{name}-standard/environment/sim/instance.json",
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
                "olympics": {
                    "family": inst.get("family", ""),
                    "category": inst.get("category", ""),
                    "title": inst.get("title", ""),
                    "robot": robot,
                    "state_sha": t0.get("state_sha", ""),
                    "control_dt": control_dt,
                    "time_limit_s": float(inst.get("time_limit_s", 0.0)),
                    "stages": list(inst.get("stages") or []),
                    "rulebook": (inst.get("rulebook") or "")[:200],
                },
                "success": {"type": "rfo_verdict"},
                "max_episode_steps": max_steps,
                "efe": {
                    "fidelity": "spec",
                    "notes": (
                        f"世界=rfo 0.5.0 + RoboOlympics 组合场景导出"
                        f"（family={inst.get('family', '?')} robot={robot} "
                        f"state_sha={str(t0.get('state_sha', ''))[:12]}）；"
                        f"判据=rfo referee 的 stage 闩锁裁定（{max_steps} 控制步 @ "
                        f"{control_dt * 1000:.0f} ms，随 Phase 2 移植）"
                    ),
                },
                "simulation_overrides": {},
            }
        except Reason as exc:
            pending.append(name)
            pending_reasons[name] = str(exc)
    return {
        "suite": SUITE,
        "robot": "unitree_g1",
        "scene": "efe_world",
        "source": {
            "benchmark": "Embodied Olympics - Fun",
            "repo": "mll-lab-nu/embodied-first-exam (tasks/embodied-olympics-fun)",
            "ref": f"{RFO_REF} + {SIM_REF}",
            "simulator": "mujoco",
            "robot": "unitree_g1 / unitree_h1",
            "note": "世界=efe:embodied-olympics-fun 镜像内 rfo+RoboOlympics 组合导出；"
            "判据=rfo referee stage 闩锁（verdict 移植随 Phase 2）",
        },
        "pending_tasks": sorted(pending),
        "pending_reasons": pending_reasons,
        "tasks": tasks,
    }
