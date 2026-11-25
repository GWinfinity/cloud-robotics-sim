"""Offline unit tests for the RoboLab verdict bridge (Phase 2).

Covers the 14 transcribed conditionals and the ``RobolabWorldState`` contact
semantics against a fake world entity (scriptable qpos/qvel/contacts) — no
engine, no asset mirror, no network. The end-to-end engine coverage lives in
the robolab smoke/nop gates.
"""

from __future__ import annotations

import numpy as np
import pytest

from cloud_robotics_sim.runtime.robolab_judge import (
    RobolabJudge,
    RobolabJudgeError,
    RobolabWorldState,
    predicates,
)


def _box_hull(lo: list[float], hi: list[float], open_top: bool) -> dict:
    """Axis-aligned box hull in the exporter's baked format."""
    lo_a, hi_a = np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)
    vertices = [
        [x, y, z]
        for x in (lo_a[0], hi_a[0])
        for y in (lo_a[1], hi_a[1])
        for z in (lo_a[2], hi_a[2])
    ]
    planes = [
        [-1.0, 0.0, 0.0, float(lo_a[0])],
        [1.0, 0.0, 0.0, float(-hi_a[0])],
        [0.0, -1.0, 0.0, float(lo_a[1])],
        [0.0, 1.0, 0.0, float(-hi_a[1])],
        [0.0, 0.0, -1.0, float(lo_a[2])],
        [0.0, 0.0, 1.0, float(-hi_a[2])],
    ]
    open_planes = [p for p in planes if p[:3] != [0.0, 0.0, 1.0]]
    return {
        "vertices": vertices,
        "centroid": ((lo_a + hi_a) / 2.0).tolist(),
        "planes_full": planes,
        "planes_open_top": open_planes if open_top else planes,
    }


_CUBE_HULL = _box_hull([-0.01, -0.01, -0.01], [0.01, 0.01, 0.01], open_top=False)
# Bowl: 0.1 x 0.1 x 0.08 open-top box whose local origin is its bottom centre.
_BOWL_HULL = _box_hull([-0.05, -0.05, 0.0], [0.05, 0.05, 0.08], open_top=True)


class _FakeWorld:
    """Mutable world entity behind ``RobolabWorldState``.

    qpos follows the exporter layout (object free blocks only — the robot's
    13 joints are irrelevant to these tests and omitted). Contacts are
    scriptable rows of (link_a_name, link_b_name, force_on_a).
    """

    LINKS = ["table", "left_inner_finger", "obj_cube", "obj_cube2", "obj_bowl"]

    def __init__(self) -> None:
        self.poses: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self.velocities: dict[str, np.ndarray] = {}
        self.contacts: list[tuple[str, str, np.ndarray]] = []
        self.robot_pose = (
            np.zeros(3),
            np.array([1.0, 0.0, 0.0, 0.0]),
        )

    # -- entity API used by RobolabWorldState --
    def link_names(self) -> list[str]:
        return list(self.LINKS)

    def get_link_pos(self, name: str) -> np.ndarray:
        assert name == "robot"
        return self.robot_pose[0]

    def get_link_quat(self, name: str) -> np.ndarray:
        assert name == "robot"
        return self.robot_pose[1]

    def get_qpos(self) -> np.ndarray:
        parts: list[float] = []
        for label in ("cube", "cube2", "bowl"):
            pos, quat = self.poses[label]
            parts.extend(pos.tolist())
            parts.extend(quat.tolist())
        return np.asarray(parts, dtype=np.float64)

    def get_qvel(self) -> np.ndarray:
        parts: list[float] = []
        for label in ("cube", "cube2", "bowl"):
            parts.extend(self.velocities.get(label, np.zeros(6)).tolist())
        return np.asarray(parts, dtype=np.float64)

    def get_self_contacts(self) -> dict:
        if not self.contacts:
            return {}
        la, lb, fa, fb = [], [], [], []
        for a, b, force in self.contacts:
            la.append(self.LINKS.index(a))
            lb.append(self.LINKS.index(b))
            fa.append(np.asarray(force, dtype=np.float64))
            fb.append(-np.asarray(force, dtype=np.float64))
        return {
            "link_a": np.asarray(la),
            "link_b": np.asarray(lb),
            "force_a": np.asarray(fa).reshape(-1, 3),
            "force_b": np.asarray(fb).reshape(-1, 3),
        }

    # -- test helpers --
    def set_pose(self, label: str, pos: list, quat: list | None = None) -> None:
        self.poses[label] = (
            np.asarray(pos, dtype=np.float64),
            np.asarray(
                quat if quat is not None else [1.0, 0.0, 0.0, 0.0], dtype=np.float64
            ),
        )

    def add_contact(self, a: str, b: str, force: list) -> None:
        self.contacts.append((a, b, np.asarray(force, dtype=np.float64)))


def _meta() -> dict:
    return {
        "objects": {
            "table": {
                "body": "table",
                "free": False,
                "bbox": {"min": [-0.5, -0.5, -0.05], "max": [0.5, 0.5, 0.0]},
            },
            "cube": {"body": "obj_cube", "free": True, "hull": _CUBE_HULL},
            "cube2": {"body": "obj_cube2", "free": True, "hull": _CUBE_HULL},
            "bowl": {"body": "obj_bowl", "free": True, "hull": _BOWL_HULL},
        },
        "qpos_names": [
            f"{label}.{field}.{axis}"
            for label in ("cube", "cube2", "bowl")
            for field, axes in (("pos", "xyz"), ("quat", "wxyz"))
            for axis in axes
        ],
    }


@pytest.fixture()
def world() -> _FakeWorld:
    """A fake world with cube/cube2 on the table and a bowl at the origin."""
    w = _FakeWorld()
    w.set_pose("cube", [0.2, 0.0, 0.011])
    w.set_pose("cube2", [-0.2, 0.0, 0.011])
    w.set_pose("bowl", [0.0, 0.0, 0.0])
    return w


@pytest.fixture()
def state(world: _FakeWorld) -> RobolabWorldState:
    """The world state under test (exporter-meta-shaped)."""
    return RobolabWorldState(world, _meta())


# ----------------------------------------------------------------------
# containment
# ----------------------------------------------------------------------


def test_in_container_open_top(state: RobolabWorldState, world: _FakeWorld) -> None:
    """Open-top containment: cavity and above-rim count, outside does not."""
    assert not predicates.object_in_container(state, "cube", "bowl")
    world.set_pose("cube", [0.0, 0.0, 0.02])  # centroid inside the bowl cavity
    assert predicates.object_in_container(state, "cube", "bowl")
    # Open top: above the rim still counts (unbounded +z), matching upstream.
    world.set_pose("cube", [0.0, 0.0, 0.2])
    assert predicates.object_in_container(state, "cube", "bowl")


def test_in_container_flipped_fails(
    state: RobolabWorldState, world: _FakeWorld
) -> None:
    """A flipped container fails objects resting on its closed bottom."""
    world.set_pose("cube", [0.0, 0.0, 0.02])
    assert predicates.object_in_container(state, "cube", "bowl")
    # Container flipped upside down: its closed bottom now faces up, so an
    # object resting on it (local z < 0) is outside; the open side faces down.
    world.set_pose("bowl", [0.0, 0.0, 0.1], quat=[0.0, 1.0, 0.0, 0.0])
    world.set_pose("cube", [0.0, 0.0, 0.15])  # on top of the flipped bottom
    assert not predicates.object_in_container(state, "cube", "bowl")


def test_outside_of_is_complement(state: RobolabWorldState, world: _FakeWorld) -> None:
    """object_outside_of negates the open-top containment test."""
    assert predicates.object_outside_of(state, "cube", "bowl")
    world.set_pose("cube", [0.0, 0.0, 0.02])
    assert not predicates.object_outside_of(state, "cube", "bowl")


def test_inside_uses_open_top(state: RobolabWorldState, world: _FakeWorld) -> None:
    """object_inside uses the same open-top hull test."""
    world.set_pose("cube", [0.0, 0.0, 0.04])
    assert predicates.object_inside(state, "cube", "bowl")


def test_gripper_detached_blocks_success(
    state: RobolabWorldState, world: _FakeWorld
) -> None:
    """A gripper contact defeats require_gripper_detached."""
    world.set_pose("cube", [0.0, 0.0, 0.02])
    world.add_contact("obj_cube", "left_inner_finger", [0.5, 0.0, 0.0])
    assert not predicates.object_in_container(
        state, "cube", "bowl", require_gripper_detached=True
    )
    world.contacts.clear()
    assert predicates.object_in_container(
        state, "cube", "bowl", require_gripper_detached=True
    )


def test_logical_any(state: RobolabWorldState, world: _FakeWorld) -> None:
    """logical="any" passes with one contained object; "all" needs both."""
    world.set_pose("cube", [0.0, 0.0, 0.02])
    assert predicates.object_in_container(
        state, ["cube", "cube2"], "bowl", logical="any"
    )
    assert not predicates.object_in_container(
        state, ["cube", "cube2"], "bowl", logical="all"
    )


# ----------------------------------------------------------------------
# support / stacking
# ----------------------------------------------------------------------


def test_on_top_force_cone(state: RobolabWorldState, world: _FakeWorld) -> None:
    """Support needs an upward in-cone contact force of magnitude."""
    assert not predicates.object_on_top(state, "cube", "table")  # no contact force
    world.add_contact("obj_cube", "table", [0.0, 0.0, 0.5])
    assert predicates.object_on_top(state, "cube", "table")
    world.contacts.clear()
    world.add_contact("obj_cube", "table", [0.0, 0.0, -0.5])  # pulled down
    assert not predicates.object_on_top(state, "cube", "table")
    world.contacts.clear()
    world.add_contact("obj_cube", "table", [0.6, 0.0, 0.3])  # outside 45° cone
    assert not predicates.object_on_top(state, "cube", "table")


def test_on_top_needs_footprint(state: RobolabWorldState, world: _FakeWorld) -> None:
    """Support also requires the centroid inside the surface footprint."""
    world.set_pose("cube", [2.0, 0.0, 0.011])  # off the table footprint
    world.add_contact("obj_cube", "table", [0.0, 0.0, 0.5])
    assert not predicates.object_on_top(state, "cube", "table")


def test_outside_of_and_on_surface(state: RobolabWorldState, world: _FakeWorld) -> None:
    """Outside the bowl and supported on the table."""
    world.add_contact("obj_cube", "table", [0.0, 0.0, 0.5])
    assert predicates.object_outside_of_and_on_surface(state, "cube", "bowl", "table")


def test_stacked(state: RobolabWorldState, world: _FakeWorld) -> None:
    """Stacking checks contact plus relative height, ordered or not."""
    world.set_pose("cube", [0.0, 0.0, 0.03])
    world.set_pose("cube2", [0.0, 0.0, 0.01])
    world.add_contact("obj_cube", "obj_cube2", [0.0, 0.0, 0.4])
    assert predicates.stacked(state, ["cube2", "cube"], order="bottom_to_top")
    assert predicates.stacked(state, ["cube", "cube2"], order="top_to_bottom")
    assert not predicates.stacked(state, ["cube", "cube2"], order="bottom_to_top")
    assert predicates.stacked(state, ["cube", "cube2"])  # order-agnostic z sort


def test_stacked_requires_contact(state: RobolabWorldState, world: _FakeWorld) -> None:
    """Stacking without contact fails."""
    world.set_pose("cube", [0.0, 0.0, 0.03])
    world.set_pose("cube2", [0.0, 0.0, 0.01])
    assert not predicates.stacked(state, ["cube2", "cube"], order="bottom_to_top")


# ----------------------------------------------------------------------
# directional / alignment
# ----------------------------------------------------------------------


def test_directional_cone(state: RobolabWorldState, world: _FakeWorld) -> None:
    """Directional checks use the 45-degree cone in the xy plane."""
    # cube at x=+0.2 relative to cube2 at x=-0.2 (robot frame == world here).
    assert predicates.object_behind(state, "cube", "cube2")  # +x is "behind" upstream
    assert predicates.object_in_front_of(state, "cube2", "cube")
    world.set_pose("cube", [-0.2, 0.3, 0.011])
    assert predicates.object_left_of(state, "cube", "cube2")
    assert predicates.object_right_of(state, "cube2", "cube")
    # Outside the 45° cone: mostly +x with a small +y offset is not "left".
    world.set_pose("cube", [0.3, 0.05, 0.011])
    assert not predicates.object_left_of(state, "cube", "cube2")


def test_directional_implies_level(state: RobolabWorldState, world: _FakeWorld) -> None:
    """Directional checks imply z-level when no contact/detach is required."""
    world.set_pose("cube", [-0.2, 0.3, 0.5])  # left but far above
    assert not predicates.object_left_of(state, "cube", "cube2")
    world.set_pose("cube", [-0.2, 0.3, 0.05])  # within z tolerance 0.1
    assert predicates.object_left_of(state, "cube", "cube2")


def test_directional_robot_frame(state: RobolabWorldState, world: _FakeWorld) -> None:
    """Directional checks run in the robot base frame."""
    # Robot yawed 90° about z: world +x becomes robot -y.
    s = np.sin(np.pi / 4)
    c = np.cos(np.pi / 4)
    world.robot_pose = (np.zeros(3), np.array([c, 0.0, 0.0, s]))
    world.set_pose("cube", [0.3, 0.0, 0.011])
    # In the robot frame the cube is at -y → right_of.
    assert predicates.object_right_of(state, "cube", "cube2")
    assert not predicates.object_left_of(state, "cube", "cube2")


def test_on_center(state: RobolabWorldState, world: _FakeWorld) -> None:
    """On-center is an XY centroid alignment within tolerance."""
    world.set_pose("cube", [0.005, -0.005, 0.011])
    assert predicates.object_on_center(state, "cube", "bowl", tolerance=0.01)
    world.set_pose("cube", [0.05, 0.0, 0.011])
    assert not predicates.object_on_center(state, "cube", "bowl", tolerance=0.01)


def test_upright(state: RobolabWorldState, world: _FakeWorld) -> None:
    """Upright compares the local up axis against world up."""
    assert predicates.object_upright(state, "cube")
    s = np.sin(np.pi / 4)
    c = np.cos(np.pi / 4)
    world.set_pose("cube", [0.2, 0.0, 0.011], quat=[c, s, 0.0, 0.0])  # 90° about x
    assert not predicates.object_upright(state, "cube")


# ----------------------------------------------------------------------
# picked up / grabbed
# ----------------------------------------------------------------------


def test_picked_up(state: RobolabWorldState, world: _FakeWorld) -> None:
    """Picked-up = grabbed and lifted z_margin above the surface."""
    assert not predicates.object_picked_up(state, "cube", "table")
    world.add_contact("obj_cube", "left_inner_finger", [0.3, 0.0, 0.0])
    assert not predicates.object_picked_up(
        state, "cube", "table"
    )  # grabbed, not lifted
    world.set_pose("cube", [0.2, 0.0, 0.2])  # lifted above table top + 0.05
    assert predicates.object_picked_up(state, "cube", "table")
    world.contacts.clear()
    assert not predicates.object_picked_up(state, "cube", "table")  # released


# ----------------------------------------------------------------------
# stateful ordering
# ----------------------------------------------------------------------


def test_placed_in_order_latches(state: RobolabWorldState, world: _FakeWorld) -> None:
    """In-order placement passes when first placements are ordered."""
    world.add_contact("obj_cube", "obj_bowl", [0.0, 0.0, 0.3])
    world.add_contact("obj_cube2", "obj_bowl", [0.0, 0.0, 0.3])

    # Place cube first (step 0), then cube2 (step 1): order satisfied.
    world.set_pose("cube", [0.0, 0.0, 0.02])
    assert not predicates.objects_placed_in_container_in_order(
        state, ["cube", "cube2"], "bowl"
    )
    state.advance_step()
    world.set_pose("cube2", [0.0, 0.0, 0.03])
    assert predicates.objects_placed_in_container_in_order(
        state, ["cube", "cube2"], "bowl"
    )


def test_placed_in_order_wrong_first(
    state: RobolabWorldState, world: _FakeWorld
) -> None:
    """A wrong first placement latches and cannot be recovered."""
    world.add_contact("obj_cube", "obj_bowl", [0.0, 0.0, 0.3])
    world.add_contact("obj_cube2", "obj_bowl", [0.0, 0.0, 0.3])

    # cube2 placed first latches the wrong order; removing it cannot unlatch.
    world.set_pose("cube2", [0.0, 0.0, 0.02])
    predicates.objects_placed_in_container_in_order(state, ["cube", "cube2"], "bowl")
    state.advance_step()
    world.set_pose("cube2", [0.5, 0.5, 0.011])  # knocked back out
    world.set_pose("cube", [0.0, 0.0, 0.02])
    state.advance_step()
    world.set_pose("cube2", [0.0, 0.0, 0.03])
    assert not predicates.objects_placed_in_container_in_order(
        state, ["cube", "cube2"], "bowl", strict=True
    )


# ----------------------------------------------------------------------
# world state mechanics
# ----------------------------------------------------------------------


def test_contact_force_direction(state: RobolabWorldState, world: _FakeWorld) -> None:
    """Contact force is the net force on body1 from body2."""
    world.add_contact("obj_cube", "table", [0.0, 0.0, 0.5])
    force = state.get_contact_force("cube", "table")
    np.testing.assert_allclose(force, [0.0, 0.0, 0.5])
    # Reversed query sees the reaction force.
    force_rev = state.get_contact_force("table", "cube")
    np.testing.assert_allclose(force_rev, [0.0, 0.0, -0.5])


def test_in_contact_threshold(state: RobolabWorldState, world: _FakeWorld) -> None:
    """Contact requires a net-force axis above the threshold."""
    world.add_contact("obj_cube", "table", [0.05, 0.0, 0.05])
    assert not state.in_contact("cube", "table", 0.1)
    world.contacts.clear()
    world.add_contact("obj_cube", "table", [0.0, 0.0, 0.2])
    assert state.in_contact("cube", "table", 0.1)


def test_gripper_alias_resolves(state: RobolabWorldState, world: _FakeWorld) -> None:
    """The ``gripper`` alias resolves to the left_inner_finger link."""
    world.add_contact("obj_cube", "left_inner_finger", [0.4, 0.0, 0.0])
    assert state.in_contact("cube", "gripper", 0.1)
    assert predicates.object_grabbed(state, "cube")
    assert not predicates.object_dropped(state, "cube")


def test_velocity_and_stationary(state: RobolabWorldState, world: _FakeWorld) -> None:
    """Stationary reads the free-body qvel block."""
    assert predicates.stationary(state, "cube")
    world.velocities["cube"] = np.array([0.2, 0.0, 0.0, 0.0, 0.0, 0.0])
    assert not predicates.stationary(state, "cube")


def test_judge_dispatch(state: RobolabWorldState, world: _FakeWorld) -> None:
    """The judge dispatches the spec func and counts steps."""
    judge = RobolabJudge(
        {
            "version": 1,
            "func": "object_in_container",
            "params": {"object": "cube", "container": "bowl"},
        },
        state,
    )
    judge.start_episode()
    assert not judge.evaluate()
    world.set_pose("cube", [0.0, 0.0, 0.02])
    assert judge.evaluate()
    assert state.episode_step == 2


def test_judge_rejects_bad_spec(state: RobolabWorldState) -> None:
    """Bad specs and unknown funcs raise RobolabJudgeError."""
    with pytest.raises(RobolabJudgeError):
        RobolabJudge({"version": 99, "func": "object_in_container"}, state)
    with pytest.raises(RobolabJudgeError):
        RobolabJudge({"version": 1}, state)
    judge = RobolabJudge({"version": 1, "func": "nope"}, state)
    with pytest.raises(RobolabJudgeError):
        judge.evaluate()


def test_dispatch_normalizes_choose_k(
    state: RobolabWorldState, world: _FakeWorld
) -> None:
    """Specs pass upstream's ``K`` kwarg (choose-count); dispatch maps it."""
    from cloud_robotics_sim.runtime.robolab_judge.predicates import dispatch

    world.set_pose("cube", [0.0, 0.0, 0.02])
    result = dispatch(
        state,
        "object_in_container",
        {"object": ["cube", "cube2"], "container": "bowl", "logical": "choose", "K": 1},
    )
    assert result is True
