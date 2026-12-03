"""Tests for the structured mutation operators (core/task_mutation.py)."""

from typing import Any

import numpy as np
import pytest

from cloud_robotics_sim.core.asset_annotation import (
    AnnotationLibrary,
    AssetAnnotation,
)
from cloud_robotics_sim.core.config_loader import ConfigError
from cloud_robotics_sim.core.reasoning_task import ReasoningTaskSpec, TaskObject
from cloud_robotics_sim.core.task_mutation import (
    MAX_STRATEGY_REPEATS,
    MutationError,
    MutationTree,
    add,
    apply_mutation,
    pivot,
    trap,
)


def _seed() -> ReasoningTaskSpec:
    return ReasoningTaskSpec(
        id="retrieve_cube",
        instruction="Retrieve the cube from the container onto the green area.",
        category="geometry",
        difficulty=2,
        objects=[
            TaskObject(
                name="cube",
                role="target",
                size=(0.04, 0.04, 0.04),
                position=(0.5, 0.0, 0.85),
            ),
            TaskObject(
                name="container",
                role="container",
                size=(0.12, 0.12, 0.18),
                position=(0.5, 0.0, 0.85),
            ),
        ],
        success={
            "type": "distance_threshold",
            "params": {
                "object": "cube",
                "target_position": [0.7, 0.2, 0.05],
                "threshold": 0.05,
            },
        },
        solutions=["lift container, pour cube out, place cube on goal"],
    )


def _library() -> AnnotationLibrary:
    return AnnotationLibrary(
        {
            "spoon_long": AssetAnnotation(
                asset="spoon_long",
                bbox=(0.02, 0.02, 0.30),
                material="rigid",
                affordances=frozenset({"graspable", "insertable"}),
            ),
            "board_wood": AssetAnnotation(
                asset="board_wood",
                bbox=(0.30, 0.15, 0.01),
                material="rigid",
                affordances=frozenset({"graspable", "leverable"}),
            ),
            "sponge": AssetAnnotation(
                asset="sponge",
                bbox=(0.10, 0.06, 0.03),
                material="soft",
                affordances=frozenset({"graspable"}),
            ),
        }
    )


class TestPivot:
    """pivot operator behavior."""

    def test_blocks_and_enables(self):
        child = pivot(
            _seed(),
            _library(),
            new_id="retrieve_cube_pivot1",
            block_object="container",
            enabler_asset="spoon_long",
        )
        assert child.mutation is not None
        assert child.mutation.mutation_type == "pivot"
        assert child.mutation.parent_id == "retrieve_cube"
        container = next(o for o in child.objects if o.name == "container")
        assert container.static is True
        assert container.attributes["blocked_by"] == "pivot"
        enabler = next(o for o in child.objects if o.name == "spoon_long")
        assert enabler.role == "tool"
        assert child.blocked_solutions == ["pinned container to the table"]
        assert child.enabled_solutions == ["use spoon_long"]
        assert child.difficulty == 3

    def test_remove_blocked(self):
        child = pivot(
            _seed(),
            _library(),
            new_id="retrieve_cube_pivot2",
            block_object="container",
            remove_blocked=True,
        )
        assert "container" not in {o.name for o in child.objects}
        assert any("removed container" in s for s in child.blocked_solutions)

    def test_instruction_and_metric_unchanged(self):
        parent = _seed()
        child = pivot(
            parent,
            _library(),
            new_id="retrieve_cube_pivot1",
            block_object="container",
        )
        assert child.instruction == parent.instruction
        assert child.success == parent.success
        assert child.family_id == parent.family_id
        # Parent is untouched (operators are pure).
        assert next(o for o in parent.objects if o.name == "container").static is False

    def test_no_blockable_object(self):
        seed = _seed()
        seed.objects = [o for o in seed.objects if o.role == "target"]
        with pytest.raises(MutationError, match="no blockable object"):
            pivot(seed, _library(), new_id="x_pivot1")

    def test_already_static_rejected(self):
        seed = _seed()
        seed.objects[1].static = True
        with pytest.raises(MutationError, match="already static"):
            pivot(seed, _library(), new_id="x_pivot1", block_object="container")

    def test_default_selections_deterministic_with_rng(self):
        rng = np.random.default_rng(7)
        child = pivot(_seed(), _library(), new_id="retrieve_cube_pivot1", rng=rng)
        assert any(o.role == "tool" for o in child.objects)

    def test_compiles_to_valid_v1(self):
        from cloud_robotics_sim.core.task_loader import parse_task_spec

        child = pivot(
            _seed(),
            _library(),
            new_id="retrieve_cube_pivot1",
            block_object="container",
        )
        parse_task_spec(child.to_task_config_dict(), source="compiled pivot")


class TestTrap:
    """trap operator mechanisms."""

    @pytest.mark.parametrize(
        "mechanism,check",
        [
            ("oversized", lambda o: o.scale == 1.6),
            ("fixed", lambda o: o.static is True),
            ("out_of_reach", lambda o: o.position[0] > 1.0),
            ("wrong_material", lambda o: o.material == "soft"),
        ],
    )
    def test_mechanisms(self, mechanism: str, check: Any):
        child = trap(
            _seed(),
            _library(),
            new_id="retrieve_cube_trap1",
            mechanism=mechanism,
            trap_asset="board_wood",
        )
        trap_obj = next(o for o in child.objects if o.role == "trap")
        assert trap_obj.attributes["trap_mechanism"] == mechanism
        assert check(trap_obj)
        assert child.difficulty == 3

    def test_lookalike_default_prefers_shared_affordances(self):
        # spoon_long shares no affordance with the scene (container has none
        # annotated), so the lookalike pool is empty and we fall back to any
        # graspable asset; with a scene tool annotated, the lookalike wins.
        seed = _seed()
        seed.objects.append(
            TaskObject(
                name="lever",
                role="tool",
                attributes={"affordances": ["leverable"]},
            )
        )
        child = trap(
            seed,
            _library(),
            new_id="retrieve_cube_trap1",
            mechanism="fixed",
            rng=np.random.default_rng(0),
        )
        trap_obj = next(o for o in child.objects if o.role == "trap")
        assert trap_obj.attributes["asset"] == "board_wood"

    def test_unknown_mechanism_rejected(self):
        with pytest.raises(MutationError, match="mechanism must be one of"):
            trap(
                _seed(),
                _library(),
                new_id="x_trap1",
                mechanism="haunted",
            )


class TestAdd:
    """add operator clutter behavior."""

    def test_adds_distractors(self):
        child = add(
            _seed(),
            new_id="retrieve_cube_add1",
            n=2,
            rng=np.random.default_rng(1),
        )
        distractors = [o for o in child.objects if o.role == "distractor"]
        assert len(distractors) == 2
        # Within workspace bounds.
        for obj in distractors:
            assert 0.21 <= obj.position[0] <= 1.00
            assert -0.69 <= obj.position[1] <= 0.69

    def test_clutter_of_three_raises_difficulty(self):
        child = add(
            _seed(),
            new_id="retrieve_cube_add1",
            n=3,
            rng=np.random.default_rng(1),
        )
        assert child.difficulty == 3
        light = add(_seed(), new_id="retrieve_cube_add2", n=1)
        assert light.difficulty == 2

    def test_named_assets(self):
        child = add(
            _seed(),
            _library(),
            new_id="retrieve_cube_add1",
            n=1,
            distractor_assets=("sponge",),
        )
        names = {o.name for o in child.objects}
        assert "sponge" in names

    def test_zero_rejected(self):
        with pytest.raises(MutationError, match="n >= 1"):
            add(_seed(), new_id="x_add1", n=0)


class TestDispatch:
    """apply_mutation dispatch."""

    def test_apply_by_name(self):
        child = apply_mutation("add", _seed(), new_id="retrieve_cube_add1", n=1)
        assert child.mutation is not None
        assert child.mutation.mutation_type == "add"

    def test_unknown_op(self):
        with pytest.raises(MutationError, match="unknown mutation op"):
            apply_mutation("teleport", _seed(), new_id="x")


class TestMutationTree:
    """MutationTree guards and invariants."""

    def _tree(self) -> MutationTree:
        return MutationTree(_seed())

    def test_add_and_next_id(self):
        tree = self._tree()
        child = pivot(
            tree.get("retrieve_cube"),
            _library(),
            new_id=tree.next_id("retrieve_cube", "pivot"),
            block_object="container",
        )
        tree.add(child)
        assert "retrieve_cube_pivot1" in tree
        assert tree.strategy_counts("retrieve_cube") == {"pivot": 1}

    def test_strategy_repetition_guard(self):
        tree = self._tree()
        for index in range(MAX_STRATEGY_REPEATS):
            child = add(
                tree.get("retrieve_cube"),
                new_id=tree.next_id("retrieve_cube", "add"),
                n=1,
            )
            tree.add(child)
        assert not tree.can_apply("retrieve_cube", "add")
        greedy = add(tree.get("retrieve_cube"), new_id="retrieve_cube_add99", n=1)
        with pytest.raises(MutationError, match="already applied"):
            tree.add(greedy)

    def test_parent_must_exist(self):
        tree = self._tree()
        orphan = add(_seed(), new_id="ghost_add1", n=1)
        orphan.mutation.parent_id = "ghost"  # type: ignore[union-attr]
        with pytest.raises(MutationError, match="not in tree"):
            tree.add(orphan)

    def test_metric_invariant_checked_on_insert(self):
        tree = self._tree()
        child = add(
            tree.get("retrieve_cube"),
            new_id=tree.next_id("retrieve_cube", "add"),
            n=1,
        )
        child.success = {"type": "distance_threshold", "params": {}}
        with pytest.raises(ConfigError, match="family success block"):
            tree.add(child)

    def test_chained_mutations(self):
        tree = self._tree()
        p1 = pivot(
            tree.get("retrieve_cube"),
            _library(),
            new_id=tree.next_id("retrieve_cube", "pivot"),
            block_object="container",
        )
        tree.add(p1)
        t1 = trap(
            tree.get(p1.id),
            _library(),
            new_id=tree.next_id(p1.id, "trap"),
            mechanism="wrong_material",
        )
        tree.add(t1)
        grouped = tree.by_mutation_type()
        assert len(grouped["seed"]) == 1
        assert len(grouped["pivot"]) == 1
        assert len(grouped["trap"]) == 1
        assert t1.mutation.parent_id == p1.id
        assert t1.family_id == "retrieve_cube"
