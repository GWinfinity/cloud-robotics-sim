"""Tests for the reasoning-centric task schema v2 (core/reasoning_task.py)."""

from pathlib import Path

import pytest

from cloud_robotics_sim.core.config_loader import ConfigError
from cloud_robotics_sim.core.reasoning_task import (
    check_family_metric_invariant,
    dump_reasoning_task,
    family_mutation_counts,
    family_tree,
    load_reasoning_task,
    parse_reasoning_task,
)
from cloud_robotics_sim.core.task_loader import parse_task_spec

VALID_SEED = {
    "version": 2,
    "id": "retrieve_cube",
    "instruction": "Retrieve the cube from the container and place it on the green area.",
    "category": "geometry",
    "difficulty": 2,
    "objects": [
        {
            "name": "cube",
            "role": "target",
            "shape_type": "box",
            "size": [0.04, 0.04, 0.04],
            "position": [0.5, 0.0, 0.8],
        },
        {
            "name": "container",
            "role": "container",
            "shape_type": "box",
            "size": [0.12, 0.12, 0.18],
            "position": [0.5, 0.0, 0.9],
        },
        {
            "name": "goal_area",
            "role": "goal_region",
            "shape_type": "box",
            "size": [0.15, 0.15, 0.01],
            "position": [0.7, 0.2, 0.01],
        },
    ],
    "success": {
        "type": "distance_threshold",
        "params": {
            "object": "cube",
            "target_position": [0.7, 0.2, 0.05],
            "threshold": 0.05,
        },
    },
    "evaluation": {"seeds": [0, 1], "episodes_per_seed": 1},
}


def _mutation_dict(parent: str, family: str, mut_type: str) -> dict:
    data = {
        **VALID_SEED,
        "id": f"{parent}_{mut_type}1",
        "family_id": family,
        "mutation": {"parent": parent, "type": mut_type, "rationale": "test"},
        "objects": [
            *VALID_SEED["objects"],
            {
                "name": f"{mut_type}_object",
                "role": "distractor",
                "shape_type": "box",
                "size": [0.05, 0.05, 0.05],
                "position": [0.3, -0.2, 0.05],
            },
        ],
    }
    return data


class TestParse:
    """Schema parsing and validation."""

    def test_valid_seed(self):
        spec = parse_reasoning_task(VALID_SEED)
        assert spec.is_seed()
        assert spec.family_id == "retrieve_cube"
        assert spec.difficulty == 2
        assert len(spec.objects) == 3

    def test_seed_defaults_family_to_id(self):
        data = {k: v for k, v in VALID_SEED.items() if k != "family_id"}
        spec = parse_reasoning_task(data)
        assert spec.family_id == spec.id

    def test_bad_id_rejected(self):
        with pytest.raises(ConfigError, match="id must match"):
            parse_reasoning_task({**VALID_SEED, "id": "Bad ID!"})

    def test_empty_instruction_rejected(self):
        with pytest.raises(ConfigError, match="instruction is required"):
            parse_reasoning_task({**VALID_SEED, "instruction": "  "})

    def test_bad_category_rejected(self):
        with pytest.raises(ConfigError, match="category must be one of"):
            parse_reasoning_task({**VALID_SEED, "category": "physics"})

    @pytest.mark.parametrize("difficulty", [0, 6, 2.5, "hard"])
    def test_bad_difficulty_rejected(self, difficulty):
        with pytest.raises(ConfigError, match="difficulty must be an integer"):
            parse_reasoning_task({**VALID_SEED, "difficulty": difficulty})

    def test_duplicate_object_names_rejected(self):
        data = {
            **VALID_SEED,
            "objects": [VALID_SEED["objects"][0], VALID_SEED["objects"][0]],
        }
        with pytest.raises(ConfigError, match="duplicate object name"):
            parse_reasoning_task(data)

    def test_missing_goal_object_rejected(self):
        data = {
            **VALID_SEED,
            "objects": [
                {**VALID_SEED["objects"][1], "name": "container2"},
            ],
        }
        with pytest.raises(ConfigError, match="target' or 'goal_region"):
            parse_reasoning_task(data)

    def test_bad_role_rejected(self):
        obj = {**VALID_SEED["objects"][0], "role": "sidekick"}
        with pytest.raises(ConfigError, match="role must be one of"):
            parse_reasoning_task({**VALID_SEED, "objects": [obj]})

    def test_bad_material_rejected(self):
        obj = {**VALID_SEED["objects"][0], "material": "plasma"}
        with pytest.raises(ConfigError, match="material must be one of"):
            parse_reasoning_task({**VALID_SEED, "objects": [obj]})

    def test_bad_success_block_rejected(self):
        with pytest.raises(ConfigError, match="invalid success block"):
            parse_reasoning_task(
                {**VALID_SEED, "success": {"type": "telepathy", "params": {}}}
            )

    def test_mutation_requires_family(self):
        data = _mutation_dict("retrieve_cube", "", "add")
        data["family_id"] = ""
        with pytest.raises(ConfigError, match="family_id is required"):
            parse_reasoning_task(data)

    def test_seed_mutation_type_rejected(self):
        data = {
            **VALID_SEED,
            "mutation": {"parent": "x", "type": "seed"},
        }
        with pytest.raises(ConfigError, match="mutation.type must be one of"):
            parse_reasoning_task(data)

    def test_seed_family_id_must_equal_id(self):
        with pytest.raises(ConfigError, match="family_id == id"):
            parse_reasoning_task({**VALID_SEED, "family_id": "other_family"})

    def test_problems_aggregated(self):
        with pytest.raises(ConfigError) as exc_info:
            parse_reasoning_task({"id": "x"})
        message = str(exc_info.value)
        assert "instruction" in message
        assert "category" in message


class TestCompile:
    """Compilation to schema v1 configs."""

    def test_compiles_to_valid_v1_config(self):
        spec = parse_reasoning_task(VALID_SEED)
        compiled = spec.to_task_config_dict()
        v1 = parse_task_spec(compiled, source="compiled")
        assert v1.name == "retrieve_cube"
        assert v1.scene_name == "empty_room"

    def test_distractor_roles_route_to_v1_distractors(self):
        spec = parse_reasoning_task(
            _mutation_dict("retrieve_cube", "retrieve_cube", "add")
        )
        compiled = spec.to_task_config_dict()
        distractor_names = [
            entry["name"] for entry in compiled["assets"]["distractors"]
        ]
        relevant_names = [
            entry["name"] for entry in compiled["assets"]["task_relevant"]
        ]
        assert distractor_names == ["add_object"]
        assert "cube" in relevant_names
        assert "container" in relevant_names

    def test_success_block_carried_verbatim(self):
        spec = parse_reasoning_task(
            _mutation_dict("retrieve_cube", "retrieve_cube", "trap")
        )
        assert compiled_success_equal(spec)

    def test_object_role_stored_in_properties(self):
        spec = parse_reasoning_task(VALID_SEED)
        compiled = spec.to_task_config_dict()
        container = compiled["assets"]["task_relevant"][1]
        assert container["properties"]["role"] == "container"


def compiled_success_equal(spec) -> bool:
    """True when the compiled v1 config keeps the spec success block."""
    compiled = spec.to_task_config_dict()
    return compiled["success"] == spec.success


class TestRoundTrip:
    """YAML round-tripping."""

    def test_dump_and_load(self, tmp_path: Path):
        spec = parse_reasoning_task(
            _mutation_dict("retrieve_cube", "retrieve_cube", "pivot")
        )
        target = tmp_path / "task.yaml"
        dump_reasoning_task(spec, target)
        loaded = load_reasoning_task(target)
        assert loaded.to_dict() == spec.to_dict()


class TestFamilies:
    """Family tree and metric invariant."""

    def _family(self) -> dict:
        seed = parse_reasoning_task(VALID_SEED)
        pivot = parse_reasoning_task(
            _mutation_dict("retrieve_cube", "retrieve_cube", "pivot")
        )
        trap = parse_reasoning_task(_mutation_dict(pivot.id, "retrieve_cube", "trap"))
        return {"retrieve_cube": seed, pivot.id: pivot, trap.id: trap}

    def test_family_tree_groups_by_family(self):
        specs = self._family()
        tree = family_tree(specs)
        assert set(tree) == {"retrieve_cube"}
        assert len(tree["retrieve_cube"]) == 3

    def test_family_tree_rejects_orphans(self):
        specs = self._family()
        del specs["retrieve_cube"]
        with pytest.raises(ConfigError, match="has no seed"):
            family_tree(specs)

    def test_metric_invariant_holds(self):
        specs = self._family()
        check_family_metric_invariant(specs)  # no raise

    def test_metric_invariant_violation_detected(self):
        specs = self._family()
        mutant = specs["retrieve_cube_pivot1"]
        mutant.success = {
            "type": "distance_threshold",
            "params": {
                "object": "cube",
                "target_position": [0.0, 0.0, 0.0],
                "threshold": 0.99,
            },
        }
        with pytest.raises(ConfigError, match="changes the family success block"):
            check_family_metric_invariant(specs)

    def test_mutation_counts(self):
        specs = self._family()
        tree = family_tree(specs)
        counts = family_mutation_counts(tree["retrieve_cube"])
        assert counts == {"pivot": 1, "trap": 1, "add": 0}
