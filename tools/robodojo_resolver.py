#!/usr/bin/env python3
"""Resolve the RoboDojo EFE suite to the compile KB.

The world packs are COMPOSED from mirrored assets (tools/robodojo_worlds.py):
dual ARX X5 arms from the in-library X5A URDF (byte-equivalent to RoboDojo's
``Assets/Robots/x5/X5A.urdf``), table/ground/camera_stand per the frozen
layout, and task objects from the Hugging Face dataset
``RoboDojo-Benchmark/RoboDojo`` (Apache-2.0, pinned revision 35efbc7d) —
placement per the EFE frozen instance.json (default_pos/default_ori, wxyz).
Success is ``robodojo_verdict`` — RoboDojo's reward-manager check list
transcribed per task (``data/efe/compile/robodojo.predicates.yaml``).

Usage::

    uv run python tools/compile_efe_suite.py --suite robodojo --resolve
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
WORLDS = ROOT / "assets/robodojo/worlds"
UPSTREAM_TASKS = ROOT / "data/efe/upstream/tasks/robodojo"

SUITE = "robodojo"


class RobodojoBindingError(Exception):
    """A task goes to ``pending_tasks`` with this human-readable reason."""


Reason = RobodojoBindingError


def _instance(task_name: str) -> dict[str, Any]:
    path = (
        UPSTREAM_TASKS
        / f"{task_name}-standard"
        / "environment"
        / "sim"
        / "instance.json"
    )
    if not path.is_file():
        raise Reason("EFE instance.json 缺失（先镜像上游任务目录）")
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_suite(suite: str, inventory: dict[str, Any]) -> dict[str, Any]:
    """Resolve the robodojo suite to the compile KB."""
    if suite != SUITE:
        raise Reason(f"robodojo_resolver 只服务 {SUITE}，收到 {suite!r}")
    tasks: dict[str, Any] = {}
    pending: list[str] = []
    pending_reasons: dict[str, str] = {}
    for entry in inventory["tasks"]:
        name = entry["name"]
        try:
            meta_path = WORLDS / f"{name}.meta.json"
            if not meta_path.is_file():
                raise Reason("世界包缺失（先跑 tools/robodojo_worlds.py --all）")
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            inst = _instance(name)
            if meta.get("task") != inst.get("task"):
                raise Reason(
                    f"meta task {meta.get('task')!r} != instance {inst.get('task')!r}"
                )
            if not meta.get("qpos_names"):
                raise Reason("meta 缺 qpos_names（导出失败？）")
            world_rel = f"assets/robodojo/worlds/{name}.xml"
            step_lim = int(inst.get("step_lim") or 200)
            world_block: dict[str, Any] = {
                "mjcf_path": world_rel,
                "qpos_path": f"assets/robodojo/worlds/{name}.qpos.npy",
                "qvel_path": f"assets/robodojo/worlds/{name}.qvel.npy",
                "meta_path": f"assets/robodojo/worlds/{name}.meta.json",
            }
            assets = [
                {
                    "name": "world",
                    "shape_type": "mjcf",
                    "mjcf_path": world_rel,
                    "position": [0.0, 0.0, 0.0],
                    "orientation": [1.0, 0.0, 0.0, 0.0],
                    "static": True,
                }
            ]
            clutter = meta.get("clutter")
            if clutter:
                clutter_rel = f"assets/robodojo/worlds/{clutter['mjcf']}"
                world_block["clutter_qpos_path"] = (
                    f"assets/robodojo/worlds/{clutter['qpos']}"
                )
                world_block["clutter_qvel_path"] = (
                    f"assets/robodojo/worlds/{clutter['qvel']}"
                )
                assets.append(
                    {
                        "name": "clutter",
                        "shape_type": "mjcf",
                        "mjcf_path": clutter_rel,
                        "position": [0.0, 0.0, 0.0],
                        "orientation": [1.0, 0.0, 0.0, 0.0],
                        "static": True,
                        # Task-irrelevant distractors collide via xuvdb-baked
                        # SDF grids (stock convexify pipeline otherwise).
                        "properties": {"sdf_collision": True},
                    }
                )
            tasks[name] = {
                "family": meta.get("task") or entry.get("family", ""),
                "goal": (inst.get("instruction") or meta.get("task") or name)[:120],
                "robot": "robodojo_baked",
                "scene": "efe_world",
                "task_type": "efe_robodojo",
                "world": world_block,
                "assets_task_relevant": assets,
                "robodojo": {
                    "task": meta.get("task", ""),
                    "labels": meta.get("labels", []),
                    "step_lim": step_lim,
                    "control_hz": meta.get("control_hz", 25),
                    "action_dim": meta.get("action_dim", 14),
                    "expected_state_sha": meta.get("expected_state_sha", ""),
                    "nq_world": meta.get("nq_world", 0),
                },
                "success": {"type": "robodojo_verdict"},
                "max_episode_steps": step_lim,
                "efe": {
                    "fidelity": "spec",
                    "notes": (
                        f"世界=镜像资产组合（双臂 X5A URDF 与 RoboDojo 逐字节等价，"
                        f"task={meta.get('task')}，质量/摩擦取冻结 layout，质量上限 "
                        f"0.5kg 同 rigid.py）；位姿=冻结实例几何（wxyz）；"
                        f"判据=RoboDojo reward_manager 检查表逐字转写"
                    ),
                },
                "simulation_overrides": {},
            }
        except Reason as exc:
            pending.append(name)
            pending_reasons[name] = str(exc)
    return {
        "suite": SUITE,
        "robot": "robodojo_baked",
        "scene": "efe_world",
        "source": {
            "benchmark": "RoboDojo (RoboDojo-Benchmark/RoboDojo @ cb2a37d, MIT)",
            "repo": "mll-lab-nu/embodied-first-exam (tasks/robodojo)",
            "ref": "efe:robodojo-files-0.6.1 (Isaac Lab 2.3 fork / Isaac Sim 5.1)",
            "simulator": "isaaclab",
            "robot": "dual ARX X5 arms with parallel two-finger grippers (world-baked)",
            "note": "世界=镜像资产组合（HF 数据集 Apache-2.0 匿名 LFS，无 sim 镜像依赖）；"
            "判据=RoboDojo reward_manager 检查表（func_parser 语义）",
        },
        "pending_tasks": sorted(pending),
        "pending_reasons": pending_reasons,
        "tasks": tasks,
    }
