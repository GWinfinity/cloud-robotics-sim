"""Tests for the asset affordance annotation layer (core/asset_annotation.py)."""

from pathlib import Path

import pytest

from cloud_robotics_sim.core.asset_annotation import (
    AFFORDANCES,
    AnnotationLibrary,
    AssetAnnotation,
    FunctionalPart,
    dump_annotation_library,
    load_annotation_library,
    parse_annotation,
)
from cloud_robotics_sim.core.config_loader import ConfigError

LIB_YAML = """
version: 1
annotations:
  - asset: spoon_long
    description: Long spoon with a small head
    bbox: [0.02, 0.02, 0.30]
    material: rigid
    affordances: [graspable, insertable]
    parts:
      - name: head
        kind: head
        center: [0.0, 0.0, 0.15]
        size: [0.02, 0.02, 0.04]
  - asset: board_wood
    description: Flat wooden board
    bbox: [0.30, 0.15, 0.01]
    material: rigid
    affordances: [graspable, leverable]
  - asset: sponge
    description: Soft sponge
    bbox: [0.10, 0.06, 0.03]
    material: soft
    affordances: [graspable]
  - asset: jug_glass
    description: Glass jug with narrow opening
    bbox: [0.12, 0.12, 0.20]
    material: rigid
    affordances: [graspable, containable, pourable]
    opening_size: [0.04, 0.04]
    capacity: 0.001
"""


@pytest.fixture
def library(tmp_path: Path) -> AnnotationLibrary:
    """AnnotationLibrary loaded from the example YAML."""
    path = tmp_path / "annotations.yaml"
    path.write_text(LIB_YAML, encoding="utf-8")
    return load_annotation_library(path)


class TestParse:
    """Annotation mapping validation."""

    def test_valid(self):
        annotation = parse_annotation(
            {
                "asset": "cup",
                "material": "rigid",
                "affordances": ["graspable", "containable"],
                "parts": [{"name": "handle", "kind": "handle"}],
            },
            "annotations[0]",
        )
        assert annotation.affords("graspable", "containable")
        assert not annotation.affords("pourable")
        assert annotation.parts[0].kind == "handle"

    def test_unknown_affordance_rejected(self):
        with pytest.raises(ConfigError, match="unknown values"):
            parse_annotation({"asset": "x", "affordances": ["teleportable"]}, "a[0]")

    def test_unknown_material_rejected(self):
        with pytest.raises(ConfigError, match="material must be one of"):
            parse_annotation({"asset": "x", "material": "plasma"}, "a[0]")

    def test_unknown_part_kind_rejected(self):
        with pytest.raises(ConfigError, match="kind must be one of"):
            parse_annotation(
                {"asset": "x", "parts": [{"name": "p", "kind": "wing"}]}, "a[0]"
            )

    def test_missing_asset_rejected(self):
        with pytest.raises(ConfigError, match="asset is required"):
            parse_annotation({"material": "rigid"}, "a[0]")

    def test_negative_bbox_rejected(self):
        with pytest.raises(ConfigError, match="non-negative"):
            parse_annotation({"asset": "x", "bbox": [1.0, -2.0, 0.0]}, "a[0]")


class TestLibrary:
    """AnnotationLibrary loading and selection."""

    def test_load_and_select(self, library: AnnotationLibrary):
        graspable = library.select(affordances=("graspable",))
        assert {a.asset for a in graspable} == {
            "spoon_long",
            "board_wood",
            "sponge",
            "jug_glass",
        }
        levers = library.select(affordances=("leverable",))
        assert [a.asset for a in levers] == ["board_wood"]
        soft = library.select(material="soft")
        assert [a.asset for a in soft] == ["sponge"]

    def test_select_with_exclude(self, library: AnnotationLibrary):
        rest = library.select(exclude=("sponge", "board_wood", "jug_glass"))
        assert [a.asset for a in rest] == ["spoon_long"]

    def test_get_unknown_asset_lists_available(self, library: AnnotationLibrary):
        with pytest.raises(KeyError, match="available"):
            library.get("hoverboard")

    def test_duplicate_asset_rejected(self, tmp_path: Path):
        path = tmp_path / "dup.yaml"
        path.write_text("annotations:\n  - asset: a\n  - asset: a\n", encoding="utf-8")
        with pytest.raises(ConfigError, match="duplicate asset"):
            load_annotation_library(path)

    def test_round_trip(self, tmp_path: Path, library: AnnotationLibrary):
        target = tmp_path / "out.yaml"
        dump_annotation_library(library, target)
        reloaded = load_annotation_library(target)
        assert {a.asset for a in reloaded} == {a.asset for a in library}
        assert reloaded.get("jug_glass").opening_size == (0.04, 0.04)


class TestControlledVocab:
    """Affordance vocabulary pinning."""

    def test_affordance_vocabulary(self):
        # The vocabulary is part of the review surface: pin it.
        assert set(AFFORDANCES) == {
            "graspable",
            "containable",
            "pourable",
            "leverable",
            "stackable",
            "rollable",
            "insertable",
            "pressable",
            "buoyant",
            "anchorable",
        }

    def test_affords_requires_all(self):
        annotation = AssetAnnotation(asset="x", affordances=frozenset({"graspable"}))
        assert not annotation.affords("graspable", "pourable")

    def test_part_serialization(self):
        part = FunctionalPart(name="lid", kind="lid", center=(0, 0, 1), size=(1, 1, 1))
        assert part.to_dict()["kind"] == "lid"
