#!/usr/bin/env python3
"""Resolve the KinDER (kinder) EFE suite to the compile knowledge base.

Merges the composed world packages (``tools/kinder_worlds.py`` — each
task's kindergarden 0.2.5 env built on the image package + Windows venv,
exported as whole-world MJCF + frozen qpos/qvel + meta) with the EFE task
inventory into compiled task entries. The success verdict is
``kinder_verdict`` — the kindergarden task-family predicates (block-in-
region, poured-quantity, drawer-closed checks) are a runtime layer over
the physics and are not part of the static export; the runtime task
publishes ``info['kinder_verdict_pass']`` (nop-safe: missing info is a
failure). ``max_episode_steps`` is the instance's own cap.

Usage::

    uv run python tools/compile_efe_suite.py kinder --resolve
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
WORLDS = ROOT / "assets" / "kinder" / "worlds"
UPSTREAM_TASKS = ROOT / "data" / "efe" / "upstream" / "tasks" / "kinder"

SUITE = "kinder"

#: Refs recorded in the KB ``source`` block (kept in sync with
#: ``tools/kinder_worlds.py``).
IMAGE_REF = "efe:kinder-0.1.6 (kindergarden 0.2.5)"


class KinderBindingError(Exception):
    """A task goes to ``pending_tasks`` with this human-readable reason."""


Reason = KinderBindingError  # compact alias used throughout the builders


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
    """Resolve the kinder suite to the compile KB."""
    if suite != SUITE:
        raise Reason(f"kinder_resolver 只服务 {SUITE}，收到 {suite!r}")
    tasks: dict[str, Any] = {}
    pending: list[str] = []
    pending_reasons: dict[str, str] = {}
    for entry in inventory["tasks"]:
        name = entry["name"]
        try:
            meta_path = WORLDS / f"{name}.meta.json"
            if not meta_path.is_file():
                raise Reason("世界包缺失（先跑 tools/kinder_worlds.py --all）")
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            inst = _instance(name)
            if meta.get("env_id") != inst.get("env_id"):
                raise Reason(
                    f"meta env_id {meta.get('env_id')!r} != instance {inst.get('env_id')!r}"
                )
            max_steps = int(inst.get("max_steps") or 0)
            if max_steps <= 0:
                raise Reason("instance.json max_steps 缺失")
            world_rel = f"assets/kinder/worlds/{name}.xml"
            tasks[name] = {
                "family": meta.get("env_id", "").split("/")[-1],
                "goal": meta.get("env_id", "")[:120],
                "robot": "tidybot",
                "scene": "efe_world",
                "task_type": "efe_kinder",
                "world": {
                    "mjcf_path": world_rel,
                    "qpos_path": f"assets/kinder/worlds/{name}.qpos.npy",
                    "qvel_path": f"assets/kinder/worlds/{name}.qvel.npy",
                    "meta_path": f"assets/kinder/worlds/{name}.meta.json",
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
                "kinder": {
                    "env_id": meta.get("env_id", ""),
                    "seed": meta.get("seed", 0),
                    "scene_sha": meta.get("scene_sha", ""),
                    "max_steps": max_steps,
                },
                "success": {"type": "kinder_verdict"},
                "max_episode_steps": max_steps,
                "efe": {
                    "fidelity": "spec",
                    "notes": (
                        f"世界=kindergarden 0.2.5 env 导出（env_id={meta.get('env_id')} "
                        f"seed={meta.get('seed')} scene_sha={str(meta.get('scene_sha', ''))[:12]}）；"
                        f"判据=kinder task-family 谓词（{max_steps} 步，随 Phase 2 桥接）"
                    ),
                },
                "simulation_overrides": {},
            }
        except Reason as exc:
            pending.append(name)
            pending_reasons[name] = str(exc)
    return {
        "suite": SUITE,
        "robot": "tidybot",
        "scene": "efe_world",
        "source": {
            "benchmark": "KinDER",
            "repo": "mll-lab-nu/embodied-first-exam (tasks/kinder)",
            "ref": IMAGE_REF,
            "simulator": "mujoco",
            "robot": "tidybot++",
            "note": "世界=efe:kinder-0.1.6 镜像内 kindergarden 0.2.5 组合导出；"
            "判据=kinder task-family 谓词（verdict 桥接随 Phase 2）",
        },
        "pending_tasks": sorted(pending),
        "pending_reasons": pending_reasons,
        "tasks": tasks,
    }
