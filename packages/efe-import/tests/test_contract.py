"""TaskIR contract tests (no consumer runtime required)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from efe_import.contract import TaskIR, task_irs_from_kb  # noqa: E402


def test_static_tabletop_maps_to_predicate_dsl() -> None:
    ir = TaskIR.from_legacy(
        "metaworldplus",
        "reach",
        {
            "robot": "sawyer",
            "scene": "efe_tabletop",
            "task_type": "efe_static",
            "max_episode_steps": 500,
            "success": {"type": "ee_near", "params": {"threshold": 0.05}},
            "efe": {"fidelity": "spec"},
        },
    )
    assert ir.task["archetype"] == "predicate"
    assert ir.world["strategy"] == "tabletop"
    assert ir.judge["mode"] == "dsl"
    assert ir.robot["mode"] == "external"
    assert ir.validate() == []


def test_frozen_world_maps_to_verdict_judge() -> None:
    ir = TaskIR.from_legacy(
        "kinder",
        "task",
        {
            "robot": "tidybot",
            "scene": "efe_world",
            "task_type": "efe_kinder",
            "max_episode_steps": 100,
            "world": {"mjcf_path": "assets/kinder/worlds/task.xml"},
            "success": {"type": "kinder_verdict"},
            "efe": {"fidelity": "spec"},
        },
    )
    assert ir.task["archetype"] == "frozen_state"
    assert ir.world["strategy"] == "dump_stack"
    assert ir.judge["mode"] == "native"
    assert ir.robot["mode"] == "embedded"
    assert ir.validate() == []


def test_controller_and_vendor_judge() -> None:
    ir = TaskIR.from_legacy(
        "robodojo",
        "task",
        {
            "robot": "robodojo_baked",
            "scene": "efe_world",
            "task_type": "efe_robodojo",
            "max_episode_steps": 100,
            "success": {"type": "robodojo_verdict"},
        },
    )
    assert ir.task["archetype"] == "controller"
    assert ir.robot["mode"] == "baked"
    assert ir.judge["mode"] == "vendor"


def test_invalid_enum_is_reported() -> None:
    ir = TaskIR.from_legacy("suite", "task", {"success": {"type": "x"}})
    ir.world["strategy"] = "teleport"
    assert any("world strategy" in error for error in ir.validate())


def test_kb_conversion_is_sorted_by_task_name() -> None:
    kb = {
        "source": {"simulator": "mujoco"},
        "tasks": {
            "b": {"scene": "efe_tabletop", "task_type": "efe_static"},
            "a": {"scene": "efe_tabletop", "task_type": "efe_static"},
        },
    }
    irs = task_irs_from_kb("suite", kb)
    assert [ir.id for ir in irs] == ["suite/a", "suite/b"]
