"""Regression tests for the ported RoboWits seed suite (data validation).

Cold-start track of docs/ROBOWITS_GAP_ANALYSIS.md: five seed tasks ported
from the MIT-licensed UMass-Embodied-AGI/RoboWits task definitions (Genesis
1.3.1, bimanual) onto this stack's schema v2 (Genesis 1.4.6, single-arm
franka, empty_room). These tests keep the port honest without any network
or GPU access:

* every task YAML referenced by the suite exists and parses as schema v2,
* the suite compiles under the family/metric-invariant gates,
* every compiled v1 config is accepted by the real task_loader
  (the same entry point the evaluation stack consumes),
* provenance discipline (source, MIT license, metric proxy note) holds, so
  a task silently losing its porting metadata fails here.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from cloud_robotics_sim.core.reasoning_task import (  # noqa: E402
    REASONING_CATEGORIES,
    load_reasoning_task,
)
from cloud_robotics_sim.core.task_loader import parse_task_spec  # noqa: E402
from tools.compile_reasoning_tasks import compile_suite  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
SUITE_PATH = REPO_ROOT / "data" / "suites" / "robowits_ported_smoke.yaml"
TASK_DIR = REPO_ROOT / "data" / "reasoning_tasks" / "robowits"

EXPECTED_SEEDS = {
    "align_blocks": ("geometry", 2),
    "stack_cubes": ("assembly", 3),
    "dominos": ("geometry", 2),
    "hold_cup": ("material", 4),
    "water_into_mug": ("material", 5),
}


def _suite_task_paths() -> list[Path]:
    """Resolve every task path the ported suite declares."""
    data = yaml.safe_load(SUITE_PATH.read_text(encoding="utf-8"))
    assert data.get("version") == 2, "ported suite must be a schema v2 suite"
    entries = data.get("tasks")
    assert isinstance(entries, list) and entries, "suite must list task files"
    return [(SUITE_PATH.parent / entry).resolve() for entry in entries]


def test_suite_covers_all_ported_seeds():
    """Suite references and task directory must agree exactly (no drift)."""
    paths = _suite_task_paths()
    on_disk = {p.name for p in TASK_DIR.glob("*.yaml")}
    referenced = {p.name for p in paths}
    assert referenced == on_disk, (
        f"suite/task-dir drift: suite references {sorted(referenced)} "
        f"but directory holds {sorted(on_disk)}"
    )
    assert referenced == {f"{seed}.yaml" for seed in EXPECTED_SEEDS}


@pytest.mark.parametrize("seed", sorted(EXPECTED_SEEDS))
def test_ported_seed_schema_and_metadata(seed: str):
    """Each ported seed keeps schema validity and its porting metadata."""
    spec = load_reasoning_task(TASK_DIR / f"{seed}.yaml")
    category, difficulty = EXPECTED_SEEDS[seed]
    assert spec.is_seed(), f"{seed}: ported tasks must be family seeds"
    assert spec.category == category
    assert spec.category in REASONING_CATEGORIES
    assert 1 <= spec.difficulty <= 5
    assert spec.difficulty == difficulty
    assert spec.instruction.strip()
    assert spec.solutions, f"{seed}: intended solution path must be recorded"
    provenance = spec.provenance
    assert provenance.get("source", "").startswith(
        "robowits/"
    ), f"{seed}: missing RoboWits source registry id"
    assert "MIT" in provenance.get(
        "source_license", ""
    ), f"{seed}: MIT license attribution must travel with the port"
    assert provenance.get(
        "metric_note"
    ), f"{seed}: config-level proxy metrics must carry an upgrade note"
    # Coordinate convention: ports drop the RoboWits 0.76 m table height, so
    # objects rest on the empty_room ground plane (z <= ~0.2), not mid-air.
    resting = [o for o in spec.objects if not o.static]
    assert resting and all(o.position[2] <= 0.2 for o in resting), (
        f"{seed}: non-static objects must sit on the empty_room ground "
        f"(did the z - 0.76 translation get lost?)"
    )


def test_ported_suite_compiles_to_valid_v1(tmp_path: Path):
    """Compiled v1 configs must pass the real loader unchanged."""
    written = compile_suite(SUITE_PATH, tmp_path)
    assert {p.stem for p in written} == set(EXPECTED_SEEDS)
    for path in written:
        compiled = yaml.safe_load(path.read_text(encoding="utf-8"))
        spec = parse_task_spec(compiled, source=str(path))
        assert spec.name == path.stem
        assert compiled["simulation"]["device"] == "cpu"
        assert compiled["simulation"]["headless"] is True
        # The compiled config must carry every non-distractor object the
        # schema v2 task declared (roles collapse, geometry survives).
        source_spec = load_reasoning_task(TASK_DIR / f"{path.stem}.yaml")
        compiled_names = {o["name"] for o in compiled["assets"]["task_relevant"]}
        for obj in source_spec.objects:
            if obj.role == "distractor":
                continue
            assert (
                obj.name in compiled_names
            ), f"{path.stem}: object {obj.name!r} lost in compilation"
