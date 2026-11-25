"""Offline unit tests for the RoboDojo verdict bridge (Phase 2a).

Covers the judge mechanics on hand-written specs against a mutable static
shim — staging/pop semantics, or/and nesting, failure-query latching,
``update_object_state`` re-baselining, ``$func_parser_method`` markers, the
virtual support arm, and the nop-safe task fallback. No engine, no asset
mirror, no network: the end-to-end engine coverage lives in
``tests/efe/test_robodojo_smoke.py`` and the frozen-state gate in
``tests/efe/test_robodojo_nop.py``.
"""

from __future__ import annotations

import numpy as np
import pytest

from cloud_robotics_sim.runtime.robodojo_judge import (
    RobodojoJudge,
    RobodojoJudgeError,
    ShimLayoutManager,
    ShimRobot,
    ShimRobotManager,
    deserialize_check_item,
    serialize_check_item,
    virtual_support_arm,
)


class _StaticWorld:
    """Mutable label->pose world behind the shim providers."""

    def __init__(self, poses: dict[str, tuple[list, list]]):
        self.poses = {
            k: (np.asarray(p, dtype=float), np.asarray(q, dtype=float))
            for k, (p, q) in poses.items()
        }
        self.ee = {
            "left_arm": np.array([0.1, -0.2, 0.9, 1.0, 0.0, 0.0, 0.0]),
            "right_arm": np.array([-0.1, -0.2, 0.9, 1.0, 0.0, 0.0, 0.0]),
        }
        self.gripper = {
            "left_arm": np.array([0.044, 0.044]),
            "right_arm": np.array([0.044, 0.044]),
        }

    def set_pos(self, label: str, pos: list) -> None:
        _, quat = self.poses[label]
        self.poses[label] = (np.asarray(pos, dtype=float), quat)

    def build_judge(self, spec: dict) -> RobodojoJudge:
        objects = {
            label: {
                "inst_name": label,
                "type": "rigid",
                "metadata": {},
                "record": {"inst_name": label, "label": label},
            }
            for label in self.poses
        }
        layout = ShimLayoutManager(objects, lambda inst: self.poses[inst])
        robots = [
            ShimRobot("left_arm", "left_link6", [-0.01, 0.044]),
            ShimRobot("right_arm", "right_link6", [-0.01, 0.044]),
            virtual_support_arm(),
        ]
        manager = ShimRobotManager(
            robots,
            lambda arm: self.ee.get(arm, np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])),
            lambda arm: self.gripper.get(arm, np.zeros(2)),
        )
        return RobodojoJudge(spec, layout, manager)


def _spec(stages: list, queries: list | None = None) -> dict:
    return {
        "version": 1,
        "task": "unit",
        "stages": stages,
        "queries": queries or [],
    }


def _lift(label: str, z: float = 0.007) -> dict:
    return {"func": "is_lift", "args": {"label": label, "z_threshold": z}}


def _not_lift(label: str, z: float = 0.007) -> dict:
    return {"func": "is_not_lift", "args": {"label": label, "z_threshold": z}}


def _back_to_origin() -> dict:
    return {
        "func": "all_robot_back_to_origin",
        "args": {"pos_threshold": 0.15, "rot_threshold": 20},
    }


_CUBE_POSES = {
    "cube0": ([0.0, 0.0, 0.01], [1.0, 0.0, 0.0, 0.0]),
    "cube1": ([0.05, 0.0, 0.01], [1.0, 0.0, 0.0, 0.0]),
}


class TestStaging:
    """Stage lists pop strictly in order, all checks at one boundary."""

    def test_stages_pop_in_order(self) -> None:
        world = _StaticWorld(_CUBE_POSES)
        judge = world.build_judge(
            _spec(
                [
                    [_lift("cube0")],  # stage 0: lift cube0
                    [_lift("cube1")],  # stage 1: then lift cube1
                ]
            )
        )
        judge.start_episode()
        assert judge.step() is False
        world.set_pos("cube1", [0.05, 0.0, 0.05])  # stage 1 first: no effect
        assert judge.step() is False
        world.set_pos("cube0", [0.0, 0.0, 0.05])  # stage 0 pops
        assert judge.step() is False  # stage 1 evaluates from the next boundary
        assert judge.step() is True  # both lifted now (stage 1 holds)

    def test_stage_checks_share_one_boundary(self) -> None:
        world = _StaticWorld(_CUBE_POSES)
        judge = world.build_judge(_spec([[_lift("cube0"), _lift("cube1")]]))
        judge.start_episode()
        world.set_pos("cube0", [0.0, 0.0, 0.05])
        assert judge.step() is False  # cube1 still down: AND fails
        world.set_pos("cube1", [0.05, 0.0, 0.05])
        assert judge.step() is True


class TestCheckNesting:
    """Nested check lists alternate or/and exactly like check_once."""

    def test_or_group(self) -> None:
        world = _StaticWorld(_CUBE_POSES)
        judge = world.build_judge(_spec([[{"list": [_lift("cube0"), _lift("cube1")]}]]))
        judge.start_episode()
        world.set_pos("cube1", [0.05, 0.0, 0.05])
        assert judge.step() is True  # either branch suffices

    def test_and_inside_or(self) -> None:
        world = _StaticWorld(_CUBE_POSES)
        judge = world.build_judge(
            _spec(
                [
                    [
                        {
                            "list": [
                                {"list": [_lift("cube0"), _lift("cube1")]},
                                _lift("cube1"),
                            ]
                        }
                    ]
                ]
            )
        )
        judge.start_episode()
        world.set_pos("cube0", [0.0, 0.0, 0.05])
        assert judge.step() is False  # and-group fails (cube1 down), single fails
        world.set_pos("cube1", [0.05, 0.0, 0.05])
        assert judge.step() is True


class TestFailureQueries:
    """Failure queries latch over-aim and gate under-aim."""

    def test_query_over_aim_latches_failure(self) -> None:
        world = _StaticWorld(_CUBE_POSES)
        judge = world.build_judge(
            _spec(
                [[_not_lift("cube0")]], queries=[{"checks": [_lift("cube0")], "aim": 0}]
            )
        )
        judge.start_episode()
        world.set_pos("cube0", [0.0, 0.0, 0.05])
        assert judge.step() is False
        assert judge.env_failed is True
        world.set_pos("cube0", [0.0, 0.0, 0.01])  # put it back: stays failed
        assert judge.step() is False

    def test_query_under_aim_blocks_success(self) -> None:
        world = _StaticWorld(_CUBE_POSES)
        judge = world.build_judge(
            _spec(
                [[_not_lift("cube0")]], queries=[{"checks": [_lift("cube0")], "aim": 1}]
            )
        )
        judge.start_episode()
        assert judge.step() is False  # counter 0 != aim 1
        world.set_pos("cube0", [0.0, 0.0, 0.05])
        assert judge.step() is True  # counter 1 == aim 1, stage holds


class TestUpdateObjectState:
    """update_object_state re-baselines relative predicates."""

    def test_rebaseline_mid_stage(self) -> None:
        # Upstream pattern (play_xylophone): update_object_state closes a
        # stage so the NEXT stage's relative predicates measure from the
        # re-baselined pose.
        world = _StaticWorld(_CUBE_POSES)
        judge = world.build_judge(
            _spec(
                [
                    [
                        {
                            "func": "is_moved",
                            "args": {
                                "label": "cube0",
                                "dis_threshold": 0.03,
                                "update": False,
                            },
                        },
                        {"func": "update_object_state", "args": {"label": "cube0"}},
                    ],
                    [
                        {
                            "func": "is_moved",
                            "args": {
                                "label": "cube0",
                                "dis_threshold": 0.03,
                                "update": False,
                            },
                        }
                    ],
                ]
            )
        )
        judge.start_episode()
        world.set_pos("cube0", [0.05, 0.0, 0.01])  # 0.05 > 0.03 from init
        assert judge.step() is False  # stage 0 pops, stage 1 starts next boundary
        world.set_pos("cube0", [0.07, 0.0, 0.01])  # 0.02 from rebaseline: no
        assert judge.step() is False
        world.set_pos("cube0", [0.09, 0.0, 0.01])  # 0.04 from rebaseline: yes
        assert judge.step() is True


class TestFuncParserMethodMarker:
    """$func_parser_method markers bind to the runtime func_parser."""

    def test_select_label_by_zmin_binds_and_evaluates(self) -> None:
        world = _StaticWorld(_CUBE_POSES)
        world.set_pos("cube1", [0.05, 0.0, 0.03])  # cube1 higher -> zmin is cube0
        spec = _spec(
            [
                [
                    {
                        "func": "is_axis_up",
                        "args": {
                            "label": {"$func_parser_method": "select_label_by_zmin"},
                            "label_args": {"label_list": ["cube0", "cube1"]},
                            "axis": [0, 0, 1],
                            "threshold": 7,
                        },
                    }
                ]
            ]
        )
        judge = world.build_judge(spec)
        judge.start_episode()
        assert judge.step() is True  # both cubes identity-rotated: axis up

    def test_marker_without_func_parser_raises(self) -> None:
        with pytest.raises(RobodojoJudgeError, match="func_parser"):
            deserialize_check_item(
                {"func": "is_axis_up", "args": {"label": {"$func_parser_method": "x"}}}
            )


class TestVirtualSupportArm:
    """The origin-pinned support arm never counts as moved."""

    def test_support_arm_pinned_at_origin(self) -> None:
        world = _StaticWorld(_CUBE_POSES)
        judge = world.build_judge(
            _spec(
                [
                    [
                        {
                            "func": "is_robot_back_to_origin",
                            "args": {
                                "arm_tag": "support_arm0",
                                "pos_threshold": 0.3,
                                "rot_threshold": 30,
                            },
                        },
                        {
                            "func": "is_robot_not_back_to_origin",
                            "args": {
                                "arm_tag": "support_arm0",
                                "pos_threshold": 0.3,
                                "rot_threshold": 30,
                            },
                        },
                    ]
                ]
            )
        )
        judge.start_episode()
        # back_to_origin holds (pinned), not_back fails -> AND false forever.
        assert judge.step() is False
        judge2 = world.build_judge(
            _spec(
                [
                    [
                        {
                            "func": "is_robot_back_to_origin",
                            "args": {
                                "arm_tag": "support_arm0",
                                "pos_threshold": 0.3,
                                "rot_threshold": 30,
                            },
                        }
                    ]
                ]
            )
        )
        judge2.start_episode()
        assert judge2.step() is True


class TestSerialization:
    """Spec (de)serialization round-trips and rejects bad input."""

    def test_roundtrip_nested(self) -> None:
        item = (
            "is_axis_up",
            {
                "label": "bowl0",
                "axis": [0, 0, 1],
                "threshold": np.float64(7.0),
                "label_args": None,
                "extra": np.array([1.0, 2.0]),
            },
        )
        data = serialize_check_item(item)
        assert data["args"]["threshold"] == 7.0
        assert data["args"]["extra"] == [1.0, 2.0]
        back = deserialize_check_item(data)
        assert back[0] == "is_axis_up"
        assert back[1]["axis"] == [0, 0, 1]

    def test_roundtrip_list_nesting(self) -> None:
        item = [("is_lift", {"label": "a"}), [("is_lift", {"label": "b"})]]
        back = deserialize_check_item(serialize_check_item(item))
        assert isinstance(back, list) and isinstance(back[1], list)
        assert back[0] == ("is_lift", {"label": "a"})

    def test_callable_rejected(self) -> None:
        with pytest.raises(RobodojoJudgeError, match="callable"):
            serialize_check_item(("is_lift", {"label": lambda: "a"}))

    def test_version_mismatch_rejected(self) -> None:
        world = _StaticWorld(_CUBE_POSES)
        with pytest.raises(RobodojoJudgeError, match="version"):
            world.build_judge({"version": 99, "stages": [], "queries": []})


class TestTaskFallback:
    """Spec-less tasks keep the nop-safe constant False verdict."""

    def test_task_without_judge_block_stays_nop_safe(self) -> None:
        from cloud_robotics_sim.core.task import TaskConfig
        from cloud_robotics_sim.runtime.efe import EfeRobodojoTask

        class _World:
            def set_qpos(self, qpos):
                pass

            def set_qvel(self, qvel):
                pass

        class _Scene:
            entities = {"world": _World()}

        task = EfeRobodojoTask(
            TaskConfig(name="efe", max_episode_steps=5),
            world={},
            robodojo={"task": "unit"},
        )
        info = task.reset(_Scene(), None, 0)
        assert info["robodojo_verdict_pass"] is False
        _, _, _, info = task.step(_Scene(), None, np.zeros(14))
        assert info["robodojo_verdict_pass"] is False
