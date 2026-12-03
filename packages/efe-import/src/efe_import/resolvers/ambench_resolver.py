#!/usr/bin/env python3
"""Resolve the AM-Bench EFE suite to the compile KB.

World packs (``tools/ambench_worlds.py``) carry the scene minus the robot;
the FA-Hexa robot is a URDF asset (``tools/ambench_assets.py`` mirror of
ambench @ 60bf5b7, Apache-2.0). Success is ``ambench_verdict`` — the
per-task predicate transcribed from the EFE instruction "## Success"
sections (embedded in each pack's meta ``judge`` block), evaluated each
control step by ``runtime/ambench_judge`` against the live world entity.

Usage::

    uv run python tools/compile_efe_suite.py --suite ambench --resolve
"""

from __future__ import annotations

import json
from typing import Any

from efe_import.paths import discover_repo_root

ROOT = discover_repo_root()
WORLDS = ROOT / "assets" / "ambench" / "worlds"
UPSTREAM_TASKS = ROOT / ".efe_stage" / "efe-git" / "tasks" / "ambench"

SUITE = "ambench"

ROBOT_URDF = "assets/ambench/robots/urdf/hexa_scorpion.urdf"

#: 上游 nominal 随机化范围（tools/ambench_layout.py 的约束来源，审计用）。
FAMILY_RANGES = {
    "press_button": "墙 x/y ±0.2、俯仰 ±0.2 rad；按钮 y/z ±0.3；缩放 0.5–1.0",
    "push_slider": "墙 x/y ±0.2（无倾斜）；滑轨 y/z ±0.3",
    "rotate_valve": "墙 x/y ±0.2（无倾斜）；阀 y/z ±0.2",
    "pull_lever": "墙 x/y ±0.2、俯仰 ±5°；杠杆 y/z ±0.3",
    "peg_in_hole": "墙 x/y ±0.2、俯仰 ±30°；插座 y/z ±0.3；缩放 0.75–1.5",
    "open_door": "门 x/y ±0.3、yaw ±15°",
    "cabinet_pick_place": "罐 x ±0.02、y ±0.05",
    "lemon_harvesting": "墙固定；果位 y ±0.5、z 1.1–1.5、间距 ≥0.15",
    "ndt": "无随机化（仓库场景不重建）",
}


class AmbenchBindingError(Exception):
    """A task goes to ``pending_tasks`` with this human-readable reason."""


Reason = AmbenchBindingError


def _instance(task_name: str) -> dict[str, Any]:
    path = UPSTREAM_TASKS / f"{task_name}-standard" / "environment" / "sim" / "instance.json"
    if not path.is_file():
        raise Reason("EFE instance.json 缺失（先镜像上游任务目录）")
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_suite(suite: str, inventory: dict[str, Any]) -> dict[str, Any]:
    """Resolve the ambench suite to the compile KB."""
    if suite != SUITE:
        raise Reason(f"ambench_resolver 只服务 {SUITE}，收到 {suite!r}")
    tasks: dict[str, Any] = {}
    pending: list[str] = []
    pending_reasons: dict[str, str] = {}
    for entry in inventory["tasks"]:
        name = entry["name"]
        try:
            meta_path = WORLDS / f"{name}.meta.json"
            if not meta_path.is_file():
                raise Reason("世界包缺失（先跑 tools/ambench_worlds.py --all）")
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            inst = _instance(name)
            if meta.get("task") != _family_of(name):
                raise Reason(f"meta task {meta.get('task')!r} != 期望 {_family_of(name)!r}")
            if not (WORLDS / f"{name}.xml").is_file():
                raise Reason("世界 MJCF 缺失")
            world_rel = f"assets/ambench/worlds/{name}.xml"
            tasks[name] = {
                "family": meta["task"],
                "goal": (inst.get("task") or meta["task"] or name)[:120],
                "robot": "fahexa",
                "scene": "efe_world",
                "task_type": "efe_ambench",
                "world": {
                    "mjcf_path": world_rel,
                    "qpos_path": f"assets/ambench/worlds/{name}.qpos.npy",
                    "meta_path": f"assets/ambench/worlds/{name}.meta.json",
                },
                "robot_kwargs": {
                    "urdf_path": ROBOT_URDF,
                    "base_position": [0.0, 0.0, 1.0],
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
                "ambench": {
                    "task": meta["task"],
                    "control_hz": meta["control_hz"],
                    "action_dim": meta["action_dim"],
                    "qpos_names": meta["qpos_names"],
                    "joints": meta["joints"],
                    "objects": meta["objects"],
                    "arm_init": meta.get("arm_init", {}),
                    "judge": meta["judge"],
                    "unknowns": meta.get("unknowns", []),
                },
                "success": {"type": "ambench_verdict"},
                "max_episode_steps": meta["max_episode_steps"],
                "efe": {
                    "fidelity": "spec",
                    "notes": (
                        f"世界=oracle 轨迹反推布局（上游 nominal 范围："
                        f"{FAMILY_RANGES.get(meta['task'], '?')}）；机器人=FA-Hexa URDF，"
                        f"底座运动学化+臂 DLS IK 伺服（不建模旋翼整机控制器）；"
                        f"判据逐字转写自 instruction.md"
                    ),
                },
                "simulation_overrides": {},
            }
        except Reason as exc:
            pending.append(name)
            pending_reasons[name] = str(exc)
    return {
        "suite": SUITE,
        "robot": "fahexa",
        "scene": "efe_world",
        "source": {
            "benchmark": "AM-Bench (ambench/ambench @ 60bf5b7, Apache-2.0)",
            "repo": "mll-lab-nu/embodied-first-exam (tasks/ambench)",
            "ref": "efe:ambench-files-0.6.0 (Isaac Lab @ f4aa17f / Isaac Sim 5.1)",
            "simulator": "ambench",
            "robot": "FA-Hexa (hexa_scorpion URDF, world-external)",
            "note": "布局=冻结实例由 oracle 行反推（spec 级）；机构=规格尺寸原语重建；" "NVIDIA 仓库（ndt）不重建",
        },
        "pending_tasks": sorted(pending),
        "pending_reasons": pending_reasons,
        "tasks": tasks,
    }


def _family_of(name: str) -> str:
    # "ambench-press-button-fahexa-i00" -> "press_button"
    mid = name.removeprefix("ambench-").split("-fahexa")[0]
    return mid.replace("-", "_")
