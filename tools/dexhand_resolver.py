#!/usr/bin/env python3
"""Resolve the DexHandExam EFE suite to the compile knowledge base.

Merges the composed world packages (``tools/dexhand_worlds.py`` — each
family's scene composed by the pinned task-local or shared ``dexhand``
0.2.0/0.6.0 modules over the Sharpa Wave hand assets, exported as
whole-world MJCF + frozen qpos/qvel + meta) with the EFE task inventory
into compiled task entries. The success verdict is ``dexhand_verdict`` —
the upstream checkers (mechanism rules per family: layer stacking, page
folds, cranks, USB seating, ...) are a runtime layer over the physics and
are not part of the static world export; the runtime task publishes
``info['dexhand_verdict_pass']`` (nop-safe: missing info is a failure).
``max_episode_steps`` is the instance's own cap (``max_steps`` controls
at ``control_dt``, 50 Hz).

Usage::

    uv run python tools/compile_efe_suite.py dexhand --resolve
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
WORLDS = ROOT / "assets" / "dexhand" / "worlds"
UPSTREAM_TASKS = ROOT / "data" / "efe" / "upstream" / "tasks" / "dexhand"

SUITE = "dexhand"

#: Worlds the Genesis MJCF parser cannot compose today (2026-11-22 engine
#: probe): paper_half_fold's paper shell is bound by an ``mjEQ_FLEX``
#: equality (edge constraints on the flex), and the parser rejects
#: "Unsupported MJCF equality object type". The world pack is exported for
#: completeness; the task stays pending until the engine gains flex
#: equalities (or the shell is re-modeled).
NOT_COMPOSEABLE = frozenset({"dexhand-paper-half-fold-i00"})

#: Refs recorded in the KB ``source`` block (kept in sync with
#: ``tools/dexhand_worlds.py``).
FILES_REF = "efe:dexhand-files-0.6.0"
BASE_REF = "efe:dexhand-0.2.0"


class DexhandBindingError(Exception):
    """A task goes to ``pending_tasks`` with this human-readable reason."""


Reason = DexhandBindingError  # compact alias used throughout the builders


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


def _robot_name(robot: str) -> str:
    """Sanitize the upstream robot id into a runtime robot registry name."""
    return re.sub(r"[^a-z0-9]+", "_", robot.lower()).strip("_")


def resolve_suite(suite: str, inventory: dict[str, Any]) -> dict[str, Any]:
    """Resolve the DexHandExam suite to the compile KB."""
    if suite != SUITE:
        raise Reason(f"dexhand_resolver 只服务 {SUITE}，收到 {suite!r}")
    tasks: dict[str, Any] = {}
    pending: list[str] = []
    pending_reasons: dict[str, str] = {}
    for entry in inventory["tasks"]:
        name = entry["name"]
        try:
            if name in NOT_COMPOSEABLE:
                raise Reason(
                    "Genesis MJCF 解析器不支持 flex equality（paper 壳边约束），"
                    "世界包已导出但引擎无法构建；待引擎支持或壳体重建模"
                )
            meta_path = WORLDS / f"{name}.meta.json"
            if not meta_path.is_file():
                raise Reason("世界包缺失（先跑 tools/dexhand_worlds.py --all）")
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            inst = _instance(name)
            if meta.get("family") != inst.get("id"):
                raise Reason(
                    f"meta family {meta.get('family')!r} != instance {inst.get('id')!r}"
                )
            config = inst.get("config") or {}
            # step cap / control dt: the suite carries three schemas —
            # composed tasks (top-level), paper_half_fold (config block),
            # pot/sweep (max_rows at 500 Hz), essential (wall-clock
            # verifier; suite default 7500 @ 50 Hz).
            max_steps = int(
                inst.get("max_steps")
                or config.get("max_steps")
                or inst.get("max_rows")
                or 7500
            )
            control_dt = float(
                inst.get("control_dt") or config.get("control_dt") or 0.02
            )
            physics_dt = float(
                inst.get("physics_dt") or config.get("physics_dt") or 0.002
            )
            robot_raw = inst.get("robot") or entry.get("robot") or ""
            if isinstance(robot_raw, dict):
                # marvin families record per-hand carriers: {sharpa: …, wuji: …}
                robot_raw = robot_raw.get("sharpa") or next(
                    iter(robot_raw.values()), ""
                )
            robot = _robot_name(robot_raw)
            world_rel = f"assets/dexhand/worlds/{name}.xml"
            tasks[name] = {
                "family": inst.get("id", ""),
                "goal": (inst.get("title") or "").strip()[:120],
                "robot": robot,
                "scene": "efe_world",
                "task_type": "efe_dexhand",
                "world": {
                    "mjcf_path": world_rel,
                    "qpos_path": f"assets/dexhand/worlds/{name}.qpos.npy",
                    "qvel_path": f"assets/dexhand/worlds/{name}.qvel.npy",
                    "meta_path": f"assets/dexhand/worlds/{name}.meta.json",
                    "sim_dir": f"data/efe/upstream/tasks/dexhand/{name}-standard/environment/sim",
                    "instance": f"data/efe/upstream/tasks/dexhand/{name}-standard/environment/sim/instance.json",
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
                "dexhand": {
                    "family": inst.get("id", ""),
                    "category": inst.get("category", ""),
                    "title": inst.get("title", ""),
                    "hand": meta.get("hand", "sharpa"),
                    "robot": robot_raw,
                    "control_dt": control_dt,
                    "physics_dt": physics_dt,
                    "max_steps": max_steps,
                    "difficulty": inst.get("difficulty", ""),
                },
                "success": {"type": "dexhand_verdict"},
                "max_episode_steps": max_steps,
                "efe": {
                    "fidelity": "spec",
                    "notes": (
                        f"世界=dexhand {BASE_REF}+{FILES_REF} 组合场景导出"
                        f"（family={inst.get('id', '?')} hand=sharpa "
                        f"control_dt={control_dt * 1000:.0f} ms）；"
                        f"判据=family checker 的机制规则（{max_steps} 控制步，"
                        f"随 Phase 2 移植）"
                    ),
                },
                "simulation_overrides": {},
            }
        except Reason as exc:
            pending.append(name)
            pending_reasons[name] = str(exc)
    return {
        "suite": SUITE,
        "robot": "sharpa_wave_floating",
        "scene": "efe_world",
        "source": {
            "benchmark": "DexHandExam",
            "repo": "mll-lab-nu/embodied-first-exam (tasks/dexhand)",
            "ref": f"{BASE_REF} + {FILES_REF}",
            "simulator": "mujoco",
            "robot": "sharpa_wave_floating / sharpa_wave_floating_bimanual /"
            " marvin_bimanual_sharpa_wave",
            "note": "世界=efe:dexhand 镜像内 task-local/shared 模块组合导出；"
            "判据=family checker 机制规则（verdict 移植随 Phase 2）",
        },
        "pending_tasks": sorted(pending),
        "pending_reasons": pending_reasons,
        "tasks": tasks,
    }
