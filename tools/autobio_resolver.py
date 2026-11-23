#!/usr/bin/env python3
"""Resolve the AutoBio EFE suite to the compile KB.

Merges the composed world packs (``tools/autobio_worlds.py`` — each task's
AutoBio world built on the public checkout @ 0850421 with MuJoCo 3.3.0 and
the Windows ctypes mjlab-plugin bridge, exported as whole-world MJCF +
frozen qpos/qvel + meta) with the EFE task inventory.  The success verdict
is ``autobio_verdict`` — AutoBio's per-family ``check()`` grades the live
episode and is not part of the static export; the runtime task publishes
``info['autobio_verdict_pass']`` (nop-safe: missing info is a failure).
``max_episode_steps`` is EFE's own technical cap (rcb MAX_STEPS).

Fidelity: structural.  Byte hashes cannot match on Windows (platform-level
``mj_saveModel`` bytes already diverge for plugin-free scenes), and the
mjlab plugin physics callbacks are Phase 1 approximations — both recorded
in the KB notes and meta.

Usage::

    uv run python tools/compile_efe_suite.py autobio --resolve
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
WORLDS = ROOT / "assets" / "autobio" / "worlds"
UPSTREAM_TASKS = ROOT / "data" / "efe" / "upstream" / "tasks" / "autobio"

SUITE = "autobio"

#: EFE's own technical cap (rcb_autobio.MAX_STEPS control steps).
MAX_STEPS = 600_000

#: Refs recorded in the KB ``source`` block (kept in sync with
#: ``tools/autobio_worlds.py``).
CHECKOUT_REF = "autobio-bench/AutoBio @ 08504213356cbfe9a82bcd33a43cd282945a45df"


#: EFE inventory robot name -> runtime registry name (the robot lives
#: inside the whole-world MJCF; the registry name only satisfies the
#: loader).
ROBOTS = {
    "ur5e-robotiq-2f85": "ur5e_robotiq_2f85",
    "aloha-2": "aloha_2",
    "aloha-2-arm": "aloha_2_arm",
    "ur5e-dexhand-2f85-bimanual": "ur5e_dexhand_2f85_bimanual",
}


class AutobioBindingError(Exception):
    """A task goes to ``pending_tasks`` with this human-readable reason."""


Reason = AutobioBindingError  # compact alias used throughout the builders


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
    """Resolve the autobio suite to the compile KB."""
    if suite != SUITE:
        raise Reason(f"autobio_resolver 只服务 {SUITE}，收到 {suite!r}")
    tasks: dict[str, Any] = {}
    pending: list[str] = []
    pending_reasons: dict[str, str] = {}
    for entry in inventory["tasks"]:
        name = entry["name"]
        try:
            meta_path = WORLDS / f"{name}.meta.json"
            if not meta_path.is_file():
                raise Reason("世界包缺失（先跑 tools/autobio_worlds.py --all）")
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            inst = _instance(name)
            if meta.get("family") != inst.get("family"):
                raise Reason(
                    f"meta family {meta.get('family')!r} != instance {inst.get('family')!r}"
                )
            world_rel = f"assets/autobio/worlds/{name}.xml"
            tasks[name] = {
                "family": meta.get("family", ""),
                "goal": (inst.get("prompt") or meta.get("family") or name)[:120],
                "robot": ROBOTS.get(
                    entry.get("robot", "ur5e-robotiq-2f85"), "ur5e_robotiq_2f85"
                ),
                "scene": "efe_world",
                "task_type": "efe_autobio",
                "world": {
                    "mjcf_path": world_rel,
                    "qpos_path": f"assets/autobio/worlds/{name}.qpos.npy",
                    "qvel_path": f"assets/autobio/worlds/{name}.qvel.npy",
                    "meta_path": f"assets/autobio/worlds/{name}.meta.json",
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
                "autobio": {
                    "family": meta.get("family", ""),
                    "seed": meta.get("seed", 0),
                    "rule": meta.get("rule", "first"),
                    "model_sha": meta.get("model_sha", ""),
                    "init_sha": meta.get("init_sha", ""),
                    "instance_ok": bool(meta.get("instance_ok")),
                    "n_action": meta.get("n_action", 0),
                    "plugin_physics": "approx",
                },
                "success": {"type": "autobio_verdict"},
                "max_episode_steps": MAX_STEPS,
                "efe": {
                    "fidelity": "spec",
                    "notes": (
                        f"世界=AutoBio @0850421 导出（family={meta.get('family')} "
                        f"seed={meta.get('seed')} rule={meta.get('rule')}）；"
                        f"mjlab 插件为 ctypes 桥近似（Phase 2 精化）；"
                        f"哈希不匹配为 Windows 平台字节差异（见 meta）；"
                        f"判据=AutoBio check()（随 Phase 2 桥接）"
                    ),
                },
                "simulation_overrides": {},
            }
        except Reason as exc:
            pending.append(name)
            pending_reasons[name] = str(exc)
    return {
        "suite": SUITE,
        "robot": "ur5e-robotiq-2f85",
        "scene": "efe_world",
        "source": {
            "benchmark": "AutoBio",
            "repo": "mll-lab-nu/embodied-first-exam (tasks/autobio)",
            "ref": CHECKOUT_REF,
            "simulator": "mujoco",
            "robot": "ur5e-robotiq-2f85 / aloha-2 / ur5e-dexhand-2f85",
            "note": "世界=AutoBio 公开检出 + Windows ctypes mjlab 桥组合导出；"
            "判据=AutoBio check()（verdict 桥接随 Phase 2）",
        },
        "pending_tasks": sorted(pending),
        "pending_reasons": pending_reasons,
        "tasks": tasks,
    }
