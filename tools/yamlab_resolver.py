#!/usr/bin/env python3
"""Resolve the YAMLab EFE suite to the compile KB.

The world packs are COMPOSED from public assets (tools/yamlab_worlds.py):
YAM dual-arm template from the yamlab repo (MIT), workstation USD, and the
task objects from HF yamlab/yamlab_datasets (MIT) — placement per the EFE
frozen instance.json (initial_state root poses + arm joint positions).
Success is ``yamlab_verdict`` — YAMLab's staged check with the instance's
own success_params; bridged in Phase 2.

Usage::

    uv run python tools/compile_efe_suite.py --suite yamlab --resolve
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
WORLDS = ROOT / "assets/yamlab/worlds"
UPSTREAM_TASKS = ROOT / "data/efe/upstream/tasks/yamlab"

SUITE = "yamlab"


class YamlabBindingError(Exception):
    """A task goes to ``pending_tasks`` with this human-readable reason."""


Reason = YamlabBindingError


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
    """Resolve the yamlab suite to the compile KB."""
    if suite != SUITE:
        raise Reason(f"yamlab_resolver 只服务 {SUITE}，收到 {suite!r}")
    tasks: dict[str, Any] = {}
    pending: list[str] = []
    pending_reasons: dict[str, str] = {}
    for entry in inventory["tasks"]:
        name = entry["name"]
        try:
            meta_path = WORLDS / f"{name}.meta.json"
            if not meta_path.is_file():
                raise Reason("世界包缺失（先跑 tools/yamlab_worlds.py --all）")
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            inst = _instance(name)
            if meta.get("task") != inst.get("task"):
                raise Reason(
                    f"meta task {meta.get('task')!r} != instance {inst.get('task')!r}"
                )
            if not meta.get("qpos_names"):
                raise Reason("meta 缺 qpos_names（导出失败？）")
            if not meta.get("success_params"):
                raise Reason("meta 缺 success_params（重跑 tools/yamlab_worlds.py）")
            world_rel = f"assets/yamlab/worlds/{name}.xml"
            tasks[name] = {
                "family": meta.get("task") or entry.get("family", ""),
                "goal": (inst.get("text") or meta.get("task") or name)[:120],
                "robot": "yamlab_baked",
                "scene": "efe_world",
                "task_type": "efe_yamlab",
                "world": {
                    "mjcf_path": world_rel,
                    "qpos_path": f"assets/yamlab/worlds/{name}.qpos.npy",
                    "qvel_path": f"assets/yamlab/worlds/{name}.qvel.npy",
                    "meta_path": f"assets/yamlab/worlds/{name}.meta.json",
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
                "yamlab": {
                    "task": meta.get("task", ""),
                    "yamlab_env": meta.get("yamlab_env", ""),
                    "stages": meta.get("stages", []),
                    "expected_state_sha": meta.get("expected_state_sha", ""),
                    "nq_world": meta.get("nq_world", 0),
                    "table_top_z": meta.get("table_top_z", 0.0),
                    # Phase 2 判据：YAMLab 分阶段成功检查（manager
                    # update_stage_success 转写），运行时由
                    # runtime/yamlab_judge 对照活体世界逐步评估。
                    "judge": {
                        "version": 1,
                        "task": meta.get("task", ""),
                        "stages": meta.get("stages", []),
                        "success_params": meta.get("success_params") or {},
                    },
                },
                "success": {"type": "yamlab_verdict"},
                "max_episode_steps": 1000,
                "efe": {
                    "fidelity": "spec",
                    "notes": (
                        f"世界=公开资产组合（YAM 双臂+工作站+对象，"
                        f"task={meta.get('task')}，exact PhysX 质量惯量，"
                        f"对象质量=凸包×1000kg/m3）；位姿=冻结实例几何；"
                        f"判据=YAMLab 分阶段成功检查（随 Phase 2 桥接）"
                    ),
                },
                "simulation_overrides": {},
            }
        except Reason as exc:
            pending.append(name)
            pending_reasons[name] = str(exc)
    return {
        "suite": SUITE,
        "robot": "yamlab_baked",
        "scene": "efe_world",
        "source": {
            "benchmark": "YAMLab (ARISE-Initiative/yamlab @ ec0455d, MIT)",
            "repo": "mll-lab-nu/embodied-first-exam (tasks/yamlab)",
            "ref": "efe:yamlab-0.6.0 (Isaac Lab 0.54.3 / Isaac Sim 5.1)",
            "simulator": "isaaclab",
            "robot": "dual I2RT YAM arms with parallel grippers (world-baked)",
            "note": "世界=公开 USD 资产组合（无 sim 镜像依赖）；判据=分阶段成功检查"
            "（Phase 2 桥接），Phase 1 编译到 nop 门 + 引擎冒烟",
        },
        "pending_tasks": sorted(pending),
        "pending_reasons": pending_reasons,
        "tasks": tasks,
    }
