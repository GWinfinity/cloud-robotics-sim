#!/usr/bin/env python3
"""Resolve the BiGym 2.0 (bigym2) EFE suite to the compile KB.

Merges the composed world packs (``tools/bigym2_worlds.py`` — each task's
frozen instance rebuilt by ``efe:bigym2-0.1.1``'s bigym 1.0.0 on
``efe:bigym2-files-0.5.0``'s rcb_bigym2, exported as whole-world MJCF +
frozen qpos/qvel + meta) with the EFE task inventory.  The success verdict
is ``bigym2_verdict`` — upstream's ``bigym.loco.eval.is_success`` grades
the episode and is not part of the static export; the runtime task
publishes ``info['bigym2_verdict_pass']`` (nop-safe: missing info is a
failure).  Instance fidelity rides in the meta (``instance_fidelity``):
Windows onnxruntime kernels re-round the lower-body controller warm-up, so
the rebuilt scene poses differ from the Linux-blessed hash while every
joint rebuilds to ~1e-12 (upstream's own gate anticipates CPU-kernel
variance only).  ``max_episode_steps`` is the instance's own horizon.

Usage::

    uv run python tools/compile_efe_suite.py bigym2 --resolve
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
WORLDS = ROOT / "assets" / "bigym2" / "worlds"
UPSTREAM_TASKS = ROOT / "data" / "efe" / "upstream" / "tasks" / "bigym2"

SUITE = "bigym2"

#: Refs recorded in the KB ``source`` block (kept in sync with
#: ``tools/bigym2_worlds.py``).
IMAGE_REF = "efe:bigym2-0.1.1 (bigym 1.0.0, MuJoCo 3.8.1)"


class Bigym2BindingError(Exception):
    """A task goes to ``pending_tasks`` with this human-readable reason."""


Reason = Bigym2BindingError  # compact alias used throughout the builders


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
    """Resolve the bigym2 suite to the compile KB."""
    if suite != SUITE:
        raise Reason(f"bigym2_resolver 只服务 {SUITE}，收到 {suite!r}")
    tasks: dict[str, Any] = {}
    pending: list[str] = []
    pending_reasons: dict[str, str] = {}
    for entry in inventory["tasks"]:
        name = entry["name"]
        try:
            meta_path = WORLDS / f"{name}.meta.json"
            if not meta_path.is_file():
                raise Reason("世界包缺失（先跑 tools/bigym2_worlds.py --all）")
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            inst = _instance(name)
            if meta.get("task") != inst.get("task"):
                raise Reason(
                    f"meta task {meta.get('task')!r} != instance {inst.get('task')!r}"
                )
            fidelity = meta.get("instance_fidelity") or {}
            if fidelity.get("max_joint_dev", 1.0) > 5e-4:
                raise Reason(
                    f"重建冻结态偏差 {fidelity.get('max_joint_dev'):.3g} > 5e-4"
                    f"（upstream INSTANCE_TOL）"
                )
            t0 = inst.get("t0") or {}
            horizon = int(t0.get("horizon_steps") or 0)
            if horizon <= 0:
                raise Reason("instance.json t0.horizon_steps 缺失")
            world_rel = f"assets/bigym2/worlds/{name}.xml"
            tasks[name] = {
                "family": meta.get("task") or entry.get("family", ""),
                "goal": (meta.get("task") or name)[:120],
                "robot": "unitree_g1_dex1",
                "scene": "efe_world",
                "task_type": "efe_bigym2",
                "world": {
                    "mjcf_path": world_rel,
                    "qpos_path": f"assets/bigym2/worlds/{name}.qpos.npy",
                    "qvel_path": f"assets/bigym2/worlds/{name}.qvel.npy",
                    "meta_path": f"assets/bigym2/worlds/{name}.meta.json",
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
                "bigym2": {
                    "task": meta.get("task", ""),
                    "seed": meta.get("seed", 0),
                    "horizon": horizon,
                    "action_dim": meta.get("status", {}).get(
                        "action_dim", len(inst.get("layout", []))
                    ),
                    "instance_exact": bool(fidelity.get("exact")),
                    "max_joint_dev": fidelity.get("max_joint_dev"),
                },
                "success": {"type": "bigym2_verdict"},
                "max_episode_steps": horizon,
                "efe": {
                    "fidelity": "spec",
                    "notes": (
                        f"世界=bigym 1.0.0 冻结实例导出（task={meta.get('task')} "
                        f"seed={meta.get('seed')}，关节重建偏差 "
                        f"{fidelity.get('max_joint_dev', 0):.1e}，场景哈希按 "
                        f"Windows onnxruntime 内核重圆——保真度见 meta."
                        f"instance_fidelity）；判据=upstream is_success（"
                        f"{horizon} 步，随 Phase 2 桥接）"
                    ),
                },
                "simulation_overrides": {},
            }
        except Reason as exc:
            pending.append(name)
            pending_reasons[name] = str(exc)
    return {
        "suite": SUITE,
        "robot": "unitree_g1_dex1",
        "scene": "efe_world",
        "source": {
            "benchmark": "BiGym 2.0",
            "repo": "mll-lab-nu/embodied-first-exam (tasks/bigym2)",
            "ref": IMAGE_REF,
            "simulator": "mujoco",
            "robot": "unitree-g1-dex1",
            "note": "世界=efe:bigym2-0.1.1 镜像内 bigym 1.0.0 组合导出"
            "（MjSpec.compile 边界捕获）；判据=upstream is_success()"
            "（verdict 桥接随 Phase 2）；Windows 内核重圆场景哈希已记录",
        },
        "pending_tasks": sorted(pending),
        "pending_reasons": pending_reasons,
        "tasks": tasks,
    }
