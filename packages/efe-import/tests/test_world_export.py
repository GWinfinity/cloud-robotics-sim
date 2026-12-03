"""The four world strategies stay declarative and side-effect free until run."""

from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
os.environ.setdefault("EFE_IMPORT_REPO_ROOT", str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from efe_import.adapters.worlds import WorldExportRequest, exporter_for_suite  # noqa: E402
from efe_import.suites import load_suite_spec  # noqa: E402


def test_tabletop_needs_no_world_artifact() -> None:
    spec = load_suite_spec("metaworldplus")
    request = WorldExportRequest("metaworldplus", spec, REPO_ROOT, ("task",))
    assert exporter_for_suite("metaworldplus").plan(request) == []


def test_robocasa_plan_includes_the_suite_selector() -> None:
    spec = load_suite_spec("robocasa-gr1")
    request = WorldExportRequest("robocasa-gr1", spec, REPO_ROOT, ("task",), python=Path("python"))
    command = exporter_for_suite("robocasa-gr1").plan(request)[0]
    assert command.argv[-4:] == ("--suite", "robocasa-gr1", "--task", "task")


def test_ambench_plan_uses_the_family_flag() -> None:
    spec = load_suite_spec("ambench")
    request = WorldExportRequest(
        "ambench",
        spec,
        REPO_ROOT,
        ("ambench-cabinet-pick-place-fahexa-i00",),
        python=Path("python"),
    )
    command = exporter_for_suite("ambench").plan(request)[0]
    assert command.argv[-2:] == ("--family", "cabinet_pick_place")
