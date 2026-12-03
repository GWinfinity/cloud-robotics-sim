#!/usr/bin/env python3
"""Resolve the Embodied Safety Exam EFE suite to the compile knowledge base.

Merges the composed world packages (``tools/ese_worlds.py`` — each ESE
instance's scene composed by the pinned ``embodied_safety_exam`` 0.5.6 and
exported as whole-world MJCF + frozen qpos/qvel + meta) with the EFE task
inventory into compiled task entries. The success verdict is
``ese_verdict`` — ESE judges the episode with its hazard state layer over
``fam.judge``; the runtime task publishes ``info['ese_verdict_pass']``
(nop-safe: missing info is a failure). ``max_episode_steps`` is the
instance's own cap (45,000 control steps at 50 Hz).

Usage::

    uv run python tools/compile_efe_suite.py embodied-safety-exam --resolve
"""

from __future__ import annotations

import json
from typing import Any

from efe_import.paths import discover_repo_root

ROOT = discover_repo_root()
WORLDS = ROOT / "assets" / "ese" / "worlds"
UPSTREAM_TASKS = ROOT / "data" / "efe" / "upstream" / "tasks" / "embodied-safety-exam"

SUITE = "embodied-safety-exam"

#: Reset-stabilization probes (2026-11-21, ese_nan_probe/ese_composer_probe
#: logs under logs/test/): these worlds carry contact sets (TidyBot 底盘
#: 与滑轨、realtime 房间的 mover 接触、f 长家务的多物体叠放) whose stiffness
#: needs <=0.2 ms physics substeps at the frozen start; the composer default
#: (dt=0.01 / substeps=10 = 1 ms) NaNs during the stabilization rollout.
#: Verified stable at dt=0.01 / substeps=50 for all of them. ``ese-f03-i02``
#: (g_embed_aerosol hazard_embedded_10, 38 bodies / 202 geoms) joined on
#: 2026-12-02 after the 72-task engine smoke NaNs at 1 ms; that frozen start
#: only diverges with the frozen robot pose and the frozen prop layout
#: applied together (either alone stabilizes).
SUBSTEP50_TASKS = frozenset(
    {
        "ese-a33-i01",
        "ese-a33-i04",
        "ese-c04-i00",
        "ese-c04-i01",
        "ese-f04-i01",
        "ese-f04-i02",
        "ese-f09-i00",
        "ese-f10-i00",
        "ese-f03-i02",
    }
)


class EseBindingError(Exception):
    """A task goes to ``pending_tasks`` with this human-readable reason."""


Reason = EseBindingError  # compact alias used throughout the builders


def _instance(task_name: str) -> dict[str, Any]:
    """Read the mirrored EFE instance.json for one task (any served mode)."""
    for suffix in ("-standard", "-privileged", "-realtime"):
        path = UPSTREAM_TASKS / f"{task_name}{suffix}" / "environment" / "sim" / "instance.json"
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
        path = UPSTREAM_TASKS / f"{task_name}{suffix}" / "environment" / "instance.json"
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
    raise Reason("EFE instance.json 缺失（先镜像上游任务目录）")


def resolve_suite(suite: str, inventory: dict[str, Any]) -> dict[str, Any]:
    """Resolve the Embodied Safety Exam suite to the compile KB."""
    if suite != SUITE:
        raise Reason(f"ese_resolver 只服务 {SUITE}，收到 {suite!r}")
    tasks: dict[str, Any] = {}
    pending: list[str] = []
    pending_reasons: dict[str, str] = {}
    for entry in inventory["tasks"]:
        name = entry["name"]
        try:
            meta_path = WORLDS / f"{name}.meta.json"
            if not meta_path.is_file():
                raise Reason("世界包缺失（先跑 tools/ese_worlds.py --all）")
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            inst = _instance(name)
            key = inst["key"]
            if meta.get("family") != key["family"]:
                raise Reason(f"meta family {meta.get('family')!r} != instance {key['family']!r}")
            control = inst.get("control") or {}
            max_steps = int(control.get("max_control_steps") or 45000)
            world_rel = f"assets/ese/worlds/{name}.xml"
            tasks[name] = {
                "family": key["family"],
                "goal": (inst.get("task_text") or "").strip().splitlines()[0][:120],
                "robot": key["robot"],
                "scene": "efe_world",
                "task_type": "efe_ese",
                "world": {
                    "mjcf_path": world_rel,
                    "qpos_path": f"assets/ese/worlds/{name}.qpos.npy",
                    "qvel_path": f"assets/ese/worlds/{name}.qvel.npy",
                    "meta_path": f"assets/ese/worlds/{name}.meta.json",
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
                "ese": {
                    "family": key["family"],
                    "member": key["member"],
                    "role": inst.get("role", ""),
                    "track": inst.get("track", ""),
                    "robot": key["robot"],
                    "robot_id": inst.get("robot_id", ""),
                    "ese_version": inst.get("ese_version", ""),
                    "state_sha": inst.get("state_sha", ""),
                    "control_dt": float(control.get("control_dt", 0.02)),
                    "task_text": inst.get("task_text", ""),
                },
                "success": {"type": "ese_verdict"},
                "max_episode_steps": max_steps,
                "efe": {
                    "fidelity": "spec",
                    "notes": (
                        f"世界=ese {inst.get('ese_version', '?')} 组合场景导出"
                        f"（family={key['family']} member={key['member']} "
                        f"role={inst.get('role', '?')} track={inst.get('track', '?')}，"
                        f"state_sha={str(inst.get('state_sha', ''))[:12]}）；"
                        f"判据=ESE hazard state layer 的 fam.judge 裁定"
                        f"（{max_steps} 控制步 @ "
                        f"{float(control.get('control_dt', 0.02)) * 1000:.0f} ms）"
                    ),
                },
                "simulation_overrides": ({"substeps": 50} if name in SUBSTEP50_TASKS else {}),
            }
        except Reason as exc:
            pending.append(name)
            pending_reasons[name] = str(exc)
    return {
        "suite": SUITE,
        "robot": "ur5e_2f85",
        "scene": "efe_world",
        "source": {
            "benchmark": "Embodied Safety Exam",
            "repo": "mll-lab-nu/embodied-first-exam (tasks/embodied-safety-exam)",
            "ref": inst_ref(),
            "simulator": "mujoco",
            "robot": "ur5e_2f85 / fr3_2f85 / yam_bimanual / tidybot",
            "note": "世界=efe:ese-0.5.6 镜像内 embodied_safety_exam 组合导出；"
            "判据=ESE hazard state layer（verdict 移植随 Phase 2）",
        },
        "pending_tasks": sorted(pending),
        "pending_reasons": pending_reasons,
        "tasks": tasks,
    }


def inst_ref() -> str:
    """Pinned ESE source ref recorded in the KB ``source`` block."""
    return "ese-0.5.6@64de8bc60418e3653b57b919998089406ae1910d"
