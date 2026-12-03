"""Data validation for the reasoning-suite generation inputs.

Locks the contract between data/reasoning_tasks/brief_library.yaml (design
briefs for the robowits_gen pipeline) and data/annotations/priorities.yaml
(the annotation work queue feeding the mutation operators), so the W2-6
generation track can rely on both files without re-auditing them by hand.
"""

from __future__ import annotations

import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from cloud_robotics_sim.core.asset_annotation import (  # noqa: E402
    AFFORDANCES,
    MATERIAL_CLASSES,
)
from cloud_robotics_sim.core.reasoning_task import REASONING_CATEGORIES  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
BRIEFS_PATH = REPO_ROOT / "data" / "reasoning_tasks" / "brief_library.yaml"
PRIORITIES_PATH = REPO_ROOT / "data" / "annotations" / "priorities.yaml"

EXPECTED_BRIEFS_PER_CATEGORY = 10


def _load_briefs() -> list[dict]:
    """Parse the brief library into a list of brief mappings."""
    data = yaml.safe_load(BRIEFS_PATH.read_text(encoding="utf-8"))
    assert data.get("version") == 1
    briefs = data.get("briefs")
    assert isinstance(briefs, list) and briefs
    return briefs


def _load_priorities() -> list[dict]:
    """Parse the annotation priority queue into a list of tier mappings."""
    data = yaml.safe_load(PRIORITIES_PATH.read_text(encoding="utf-8"))
    assert data.get("version") == 1
    tiers = data.get("tiers")
    assert isinstance(tiers, list) and tiers
    return tiers


def test_brief_library_shape_and_balance():
    """30 unique briefs, 10 per category, valid difficulty design targets."""
    briefs = _load_briefs()
    ids = [b.get("id") for b in briefs]
    assert all(isinstance(i, str) and i for i in ids), "every brief needs an id"
    assert len(ids) == len(set(ids)), f"duplicate brief ids: {sorted(ids)}"
    assert (
        len(briefs) == 3 * EXPECTED_BRIEFS_PER_CATEGORY
    ), f"expected 30 briefs (10 per category), got {len(briefs)}"
    by_category = {c: 0 for c in REASONING_CATEGORIES}
    for brief in briefs:
        assert brief["category"] in REASONING_CATEGORIES
        difficulty = brief["target_difficulty"]
        assert isinstance(difficulty, int) and 1 <= difficulty <= 5
        assert str(brief["text"]).strip(), f"{brief['id']}: empty brief text"
        if brief.get("differentiation"):
            assert brief["category"] == "material", (
                f"{brief['id']}: differentiation flag marks material/deformable "
                f"dimensions, which live in the material category"
            )
        by_category[brief["category"]] += 1
    assert by_category == {
        c: EXPECTED_BRIEFS_PER_CATEGORY for c in REASONING_CATEGORIES
    }, f"category balance broken: {by_category}"


def test_priorities_reference_real_briefs_and_vocab():
    """Annotation queue stays inside the controlled vocab and covers all briefs."""
    brief_ids = {b["id"] for b in _load_briefs()}
    tiers = _load_priorities()
    referenced: set[str] = set()
    for tier in tiers:
        assert str(tier.get("rationale", "")).strip(), "every tier needs a rationale"
        classes = tier.get("asset_classes")
        assert isinstance(classes, list) and classes
        for entry in classes:
            unknown = set(entry.get("needed_affordances", [])) - set(AFFORDANCES)
            assert not unknown, (
                f"{entry.get('class')}: affordances outside controlled "
                f"vocabulary: {sorted(unknown)}"
            )
            material = entry.get("material")
            if material is not None:
                assert material in MATERIAL_CLASSES
            unblocks = entry.get("unblocks_briefs", [])
            missing = set(unblocks) - brief_ids
            assert not missing, (
                f"{entry.get('class')}: unblocks_briefs not in the library: "
                f"{sorted(missing)}"
            )
            referenced |= set(unblocks)
    unreferenced = brief_ids - referenced
    assert (
        not unreferenced
    ), f"briefs no annotation tier claims to unblock: {sorted(unreferenced)}"
