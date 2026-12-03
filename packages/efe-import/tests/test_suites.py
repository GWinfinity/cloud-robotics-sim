"""Suite policies must cover every compile KB and agree with task counts."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
os.environ.setdefault("EFE_IMPORT_REPO_ROOT", str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from efe_import.adapters import exporter_for_suite, judge_for, robot_for  # noqa: E402
from efe_import.adapters.sources import adapter_for  # noqa: E402
from efe_import.suites import load_all_specs  # noqa: E402


def test_every_compile_kb_has_one_policy() -> None:
    compile_dir = REPO_ROOT / "data" / "efe" / "compile"
    kb_names = {path.stem for path in compile_dir.glob("*.yaml") if not path.name.endswith(".predicates.yaml")}
    assert set(load_all_specs()) == kb_names


def test_expected_task_counts_match_the_knowledge_bases() -> None:
    for suite, spec in load_all_specs().items():
        kb = yaml.safe_load((REPO_ROOT / "data" / "efe" / "compile" / f"{suite}.yaml").read_text(encoding="utf-8"))
        assert len(kb.get("tasks") or {}) == spec.expected_tasks, suite


def test_each_policy_builds_all_adapter_boundaries() -> None:
    for suite, spec in load_all_specs().items():
        assert adapter_for(suite, spec) is not None
        assert exporter_for_suite(suite).strategy == spec.world_strategy
        assert judge_for(spec).mode == spec.judge_mode
        assert robot_for(spec).mode == spec.robot_mode
