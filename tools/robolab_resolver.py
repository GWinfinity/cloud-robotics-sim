#!/usr/bin/env python3
"""Resolve the RoboLab EFE suite to the compile KB.

The world packs are STATE RESTORES composed from the frozen instance.json
(``tools/robolab_worlds.py``): the DROID Franka+Robotiq robot (13 joints,
the 8 actuated ones with ``<position>`` actuators whose ctrls the runtime
pins to the frozen pose) + table + task objects from the mirrored RoboLab
object USDs (NVlabs/RoboLab, Apache-2.0). Success is ``robolab_verdict`` —
the task's success termination term transcribed from the task class
(``robolab/core/task/conditionals.py``); Phase 2 bridges the runtime judge.

Usage::

    uv run python tools/compile_efe_suite.py --suite robolab --resolve
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
WORLDS = ROOT / "assets/robolab/worlds"
UPSTREAM_TASKS = ROOT / "data/efe/upstream/tasks/robolab"
CHECKS_PATH = ROOT / "data/efe/compile/robolab.checks.json"

SUITE = "robolab"

#: The 8 actuated robot joints (must match tools/robolab_worlds.py).
_ACTUATED_JOINTS = [
    "panda_joint1",
    "panda_joint2",
    "panda_joint3",
    "panda_joint4",
    "panda_joint5",
    "panda_joint6",
    "panda_joint7",
    "finger_joint",
    "right_outer_knuckle_joint",
]


class RobolabBindingError(Exception):
    """A task goes to ``pending_tasks`` with this human-readable reason."""


Reason = RobolabBindingError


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


def _judge_specs() -> dict[str, Any]:
    """Phase 2 serialized judge specs (tools/robolab_checks.py output)."""
    if not CHECKS_PATH.is_file():
        return {}
    return json.loads(CHECKS_PATH.read_text(encoding="utf-8"))


def resolve_suite(suite: str, inventory: dict[str, Any]) -> dict[str, Any]:
    """Resolve the robolab suite to the compile KB."""
    if suite != SUITE:
        raise Reason(f"robolab_resolver 只服务 {SUITE}，收到 {suite!r}")
    judge_specs = _judge_specs()
    tasks: dict[str, Any] = {}
    pending: list[str] = []
    pending_reasons: dict[str, str] = {}
    for entry in inventory["tasks"]:
        name = entry["name"]
        try:
            meta_path = WORLDS / f"{name}.meta.json"
            if not meta_path.is_file():
                raise Reason("世界包缺失（先跑 tools/robolab_worlds.py --all）")
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            inst = _instance(name)
            if meta.get("task") != inst.get("task"):
                raise Reason(
                    f"meta task {meta.get('task')!r} != instance {inst.get('task')!r}"
                )
            qpos_names = meta.get("qpos_names") or []
            if not qpos_names:
                raise Reason("meta 缺 qpos_names（导出失败？）")
            actuator_idx = []
            for joint in _ACTUATED_JOINTS:
                if joint not in qpos_names:
                    raise Reason(f"世界 qpos 缺执行器关节 {joint}")
                actuator_idx.append(qpos_names.index(joint))
            frozen = None
            qpos_path = WORLDS / f"{name}.qpos.npy"
            if qpos_path.is_file():
                import numpy as np

                frozen = np.load(qpos_path)
            actuator_ctrl = (
                [float(frozen[i]) for i in actuator_idx]
                if frozen is not None
                else [0.0] * len(actuator_idx)
            )
            step_lim = int(inst.get("step_lim") or 500)
            judge_spec = judge_specs.get(str(inst.get("robolab_task") or ""))
            if judge_spec is None:
                raise Reason(
                    f"判据 spec 缺失（先跑 tools/robolab_checks.py；"
                    f"robolab_task={inst.get('robolab_task')!r}）"
                )
            # The judge reads baked hulls from the meta file at runtime;
            # embedding them here would balloon the KB/configs by ~400MB.
            objects_slim = {
                label: {k: v for k, v in (obj or {}).items() if k != "hull"}
                for label, obj in (meta.get("objects") or {}).items()
            }
            world_rel = f"assets/robolab/worlds/{name}.xml"
            tasks[name] = {
                "family": meta.get("task") or entry.get("family", ""),
                "goal": (inst.get("instruction") or meta.get("task") or name)[:120],
                "robot": "robolab_baked",
                "scene": "efe_world",
                "task_type": "efe_robolab",
                "world": {
                    "mjcf_path": world_rel,
                    "qpos_path": f"assets/robolab/worlds/{name}.qpos.npy",
                    "qvel_path": f"assets/robolab/worlds/{name}.qvel.npy",
                    "meta_path": f"assets/robolab/worlds/{name}.meta.json",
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
                "robolab": {
                    "task": meta.get("task", ""),
                    "robolab_task": meta.get("robolab_task", ""),
                    "labels": sorted((meta.get("objects") or {}).keys()),
                    "step_lim": step_lim,
                    "control_hz": meta.get("control_hz", 15),
                    "action_dim": meta.get("action_dim", 8),
                    "state_sha": meta.get("state_sha", ""),
                    "nq_world": meta.get("nq_world", 0),
                    "robot_joints": meta.get("robot_joints") or {},
                    "objects": objects_slim,
                    "actuator_dof_indices": actuator_idx,
                    "actuator_ctrl": actuator_ctrl,
                    # Phase 2 判据：任务类 success termination 的序列化
                    # （tools/robolab_checks.py），运行时由
                    # runtime/robolab_judge 对照活体世界逐步评估。
                    "judge": judge_spec,
                },
                "success": {"type": "robolab_verdict"},
                "max_episode_steps": step_lim,
                "efe": {
                    "fidelity": "spec",
                    "notes": (
                        f"世界=冻结实例状态恢复（DROID Franka+Robotiq 13 关节 + "
                        f"task={meta.get('task')}，物体位姿=instance root_pose，"
                        f"质量/摩擦取 object_catalog）；判据=RoboLab 任务类 "
                        f"success termination 转写（conditionals 谓词）"
                    ),
                },
                "simulation_overrides": {},
            }
        except Reason as exc:
            pending.append(name)
            pending_reasons[name] = str(exc)
    return {
        "suite": SUITE,
        "robot": "robolab_baked",
        "scene": "efe_world",
        "source": {
            "benchmark": "RoboLab (NVlabs/RoboLab, Apache-2.0)",
            "repo": "mll-lab-nu/embodied-first-exam (tasks/robolab)",
            "ref": "efe:robolab-files-0.5.2 (Isaac Lab 2.3.2 / Isaac Sim 5.1)",
            "simulator": "isaaclab",
            "robot": "DROID Franka Panda + Robotiq 2F-85 (world-baked)",
            "note": "世界=冻结实例状态恢复（initial_state 全状态转储）；"
            "判据=RoboLab 任务类 success termination（conditionals 谓词）",
        },
        "pending_tasks": sorted(pending),
        "pending_reasons": pending_reasons,
        "tasks": tasks,
    }
