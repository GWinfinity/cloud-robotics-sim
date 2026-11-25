"""Offline unit tests for the YAMLab verdict bridge (Phase 2).

Covers the staged state machine (pick/place and pick/handover/hang) and the
grasp semantics against a fake world entity — no engine, no asset mirror, no
network. The end-to-end engine coverage lives in the yamlab smoke gate.
"""

from __future__ import annotations

import numpy as np
import pytest

from cloud_robotics_sim.runtime.yamlab_judge import (
    YamlabJudge,
    YamlabJudgeError,
    YamlabWorldState,
)

POT_PARAMS = {
    "table_z": 0.7517,
    "pot_height": 0.13838,
    "cooktop_height": 0.06735,
    "pot_rest_z": 0.82589,
    "pick_lift_m": 0.05,
    "pick_steps": 3,
    "place_xy_tol_m": 0.23357,
    "place_z_tol_m": 0.02,
    "upright_tol_rad": 0.2,
    "place_steps": 4,
}

MUG_PARAMS = {
    "table_z": 0.7517,
    "mug_height": 0.07673,
    "mug_rest_z": 0.79507,
    "pick_lift_m": 0.05,
    "pick_steps": 3,
    "handover_lift_m": 0.05,
    "handover_steps": 4,
    "hang_xy_tol_m": 0.11404,
    "hang_min_z": 0.84007,
    "hang_z_stability_m": 0.03,
    "hang_steps": 4,
}


class _FakeWorld:
    """Mutable world entity behind ``YamlabWorldState``.

    qpos follows the exporter layout: 16 robot joints, then per-object free
    blocks with xyzw quats. Contacts are scriptable rows of
    (link_a_name, link_b_name, force_on_a).
    """

    LINKS = [
        "left_left_finger",
        "left_right_finger",
        "right_left_finger",
        "right_right_finger",
        "pot",
        "cooktop",
        "mug",
        "mug_tree",
    ]

    def __init__(self, objects: list[str]) -> None:
        self.objects = objects
        self.poses: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self.contacts: list[tuple[str, str, np.ndarray]] = []

    # -- entity API used by YamlabWorldState --
    def link_names(self) -> list[str]:
        return list(self.LINKS)

    def get_qpos(self) -> np.ndarray:
        parts: list[float] = [0.0] * 16
        for label in self.objects:
            pos, quat_wxyz = self.poses[label]
            parts.extend(pos.tolist())
            w, x, y, z = quat_wxyz
            parts.extend([x, y, z, w])  # exporter stores xyzw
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

    def grasp(self, arm: str, target: str, force: float = 0.5) -> None:
        """Both fingers of ``arm`` press ``target`` with ``force`` newtons."""
        fingers = {
            "left": ("left_left_finger", "left_right_finger"),
            "right": ("right_left_finger", "right_right_finger"),
        }[arm]
        for finger in fingers:
            self.contacts.append((finger, target, np.array([0.0, 0.0, force])))

    def release(self) -> None:
        self.contacts.clear()


def _meta(objects: list[str]) -> dict:
    return {
        "qpos_names": [
            f"{arm}/{joint}"
            for arm in ("left", "right")
            for joint in (
                "joint1",
                "joint2",
                "joint3",
                "joint4",
                "joint5",
                "joint6",
                "left_finger",
                "right_finger",
            )
        ]
        + [
            f"{label}.{field}.{axis}"
            for label in objects
            for field, axes in (("pos", "xyz"), ("quat", "xyzw"))
            for axis in axes
        ],
    }


def _pot_judge() -> tuple[YamlabJudge, _FakeWorld]:
    world = _FakeWorld(["cooktop", "pot"])
    world.set_pose("cooktop", [0.3, 0.0, 0.785], [1.0, 0.0, 0.0, 0.0])
    world.set_pose("pot", [0.0, 0.0, POT_PARAMS["pot_rest_z"]])
    spec = {
        "version": 1,
        "task": "put_pot_on_cooktop",
        "stages": ["pick", "place"],
        "success_params": POT_PARAMS,
    }
    return YamlabJudge(spec, YamlabWorldState(world, _meta(["cooktop", "pot"]))), world


def _mug_judge() -> tuple[YamlabJudge, _FakeWorld]:
    world = _FakeWorld(["mug", "mug_tree"])
    world.set_pose("mug_tree", [0.2, 0.1, 0.9])
    world.set_pose("mug", [0.0, 0.0, MUG_PARAMS["mug_rest_z"]])
    spec = {
        "version": 1,
        "task": "hang_mug_on_tree",
        "stages": ["pick", "handover", "hang"],
        "success_params": MUG_PARAMS,
    }
    return YamlabJudge(spec, YamlabWorldState(world, _meta(["mug", "mug_tree"]))), world


# ----------------------------------------------------------------------
# grasp semantics
# ----------------------------------------------------------------------


def test_grasp_needs_both_fingers() -> None:
    """One finger touching (or a sub-threshold force) is not a grasp."""
    state_world = _FakeWorld(["pot"])
    state_world.set_pose("pot", [0.0, 0.0, 0.8])
    state = YamlabWorldState(state_world, _meta(["pot"]))
    state_world.contacts.append(("left_left_finger", "pot", np.array([0.0, 0.0, 0.5])))
    assert not state.is_grasping("left", "pot")
    state_world.contacts.append(
        ("left_right_finger", "pot", np.array([0.0, 0.0, 0.05]))
    )
    assert not state.is_grasping("left", "pot")  # second finger below 0.1 N
    state_world.contacts.clear()
    state_world.grasp("left", "pot")
    assert state.is_grasping("left", "pot")
    assert not state.is_grasping("right", "pot")


# ----------------------------------------------------------------------
# put_pot_on_cooktop
# ----------------------------------------------------------------------


def test_pot_pick_requires_lift_and_both_grasps() -> None:
    """Pick latches after pick_steps of lift + both-arm grasp."""
    judge, world = _pot_judge()
    world.grasp("left", "pot")
    world.grasp("right", "pot")
    for _ in range(5):
        assert judge.evaluate() is False  # grasping but not lifted
    world.set_pose("pot", [0.0, 0.0, POT_PARAMS["pot_rest_z"] + 0.06])
    for _ in range(POT_PARAMS["pick_steps"] - 1):
        assert judge.evaluate() is False
    assert judge.stages["pick"] is False
    judge.evaluate()
    assert judge.stages["pick"] is True


def test_pot_pick_counter_resets_on_interruption() -> None:
    """A dropped grasp mid-count restarts the consecutive counter."""
    judge, world = _pot_judge()
    world.set_pose("pot", [0.0, 0.0, POT_PARAMS["pot_rest_z"] + 0.06])
    world.grasp("left", "pot")
    world.grasp("right", "pot")
    judge.evaluate()
    judge.evaluate()
    world.release()  # one step without contact
    judge.evaluate()
    world.grasp("left", "pot")
    world.grasp("right", "pot")
    for _ in range(POT_PARAMS["pick_steps"] - 1):
        judge.evaluate()
    assert judge.stages["pick"] is False  # only pick_steps-1 fresh steps
    judge.evaluate()
    assert judge.stages["pick"] is True


def test_pot_place_gated_and_full_sequence() -> None:
    """Place counts only after pick latches; full sequence succeeds."""
    judge, world = _pot_judge()
    # Place-like state without pick: never counts.
    world.set_pose(
        "pot",
        [
            0.3,
            0.0,
            0.785 + POT_PARAMS["cooktop_height"] / 2 + POT_PARAMS["pot_height"] / 2,
        ],
    )
    for _ in range(POT_PARAMS["place_steps"] + 2):
        assert judge.evaluate() is False
    assert judge.stages == {"pick": False, "place": False}

    # Pick, then place.
    world.set_pose("pot", [0.0, 0.0, POT_PARAMS["pot_rest_z"] + 0.06])
    world.grasp("left", "pot")
    world.grasp("right", "pot")
    for _ in range(POT_PARAMS["pick_steps"]):
        judge.evaluate()
    assert judge.stages["pick"] is True
    world.release()
    world.set_pose(
        "pot",
        [
            0.3,
            0.0,
            0.785 + POT_PARAMS["cooktop_height"] / 2 + POT_PARAMS["pot_height"] / 2,
        ],
    )
    for _ in range(POT_PARAMS["place_steps"] - 1):
        assert judge.evaluate() is False
    assert judge.evaluate() is True  # all stages latched


def test_pot_place_requires_release_and_upright() -> None:
    """A grasping gripper or a tipped pot defeats the place check."""
    judge, world = _pot_judge()
    judge._latched["pick"] = True  # isolate the place stage
    stacked_z = 0.785 + POT_PARAMS["cooktop_height"] / 2 + POT_PARAMS["pot_height"] / 2
    world.set_pose("pot", [0.3, 0.0, stacked_z])
    world.grasp("left", "pot")
    for _ in range(POT_PARAMS["place_steps"] + 1):
        assert judge.evaluate() is False  # left gripper still attached
    world.release()
    s = np.sin(0.3 / 2)
    c = np.cos(0.3 / 2)
    world.set_pose("pot", [0.3, 0.0, stacked_z], quat=[c, s, 0.0, 0.0])  # 0.3 rad tip
    for _ in range(POT_PARAMS["place_steps"] + 1):
        assert judge.evaluate() is False  # beyond upright_tol_rad 0.2
    world.set_pose("pot", [0.3, 0.0, stacked_z])
    for _ in range(POT_PARAMS["place_steps"]):
        judge.evaluate()
    assert judge.stages["place"] is True


# ----------------------------------------------------------------------
# hang_mug_on_tree
# ----------------------------------------------------------------------


def _mug_through_pick(judge: YamlabJudge, world: _FakeWorld) -> None:
    world.set_pose("mug", [0.0, 0.0, MUG_PARAMS["mug_rest_z"] + 0.06])
    world.grasp("left", "mug")
    for _ in range(MUG_PARAMS["pick_steps"]):
        judge.evaluate()
    assert judge.stages["pick"] is True


def _mug_through_handover(judge: YamlabJudge, world: _FakeWorld) -> None:
    world.release()
    world.grasp("right", "mug")
    for _ in range(MUG_PARAMS["handover_steps"]):
        judge.evaluate()
    assert judge.stages["handover"] is True


def test_mug_pick_needs_left_grasp() -> None:
    """Right-arm grasp does not count for the left-arm pick stage."""
    judge, world = _mug_judge()
    world.set_pose("mug", [0.0, 0.0, MUG_PARAMS["mug_rest_z"] + 0.06])
    world.grasp("right", "mug")
    for _ in range(MUG_PARAMS["pick_steps"] + 2):
        assert judge.evaluate() is False
    world.release()
    world.grasp("left", "mug")
    for _ in range(MUG_PARAMS["pick_steps"]):
        judge.evaluate()
    assert judge.stages["pick"] is True


def test_mug_handover_gated_and_semantics() -> None:
    """Handover: right grasps, mug stays up, left released; gated by pick."""
    judge, world = _mug_judge()
    # Right grasp + elevated without pick latch: never counts.
    world.set_pose("mug", [0.0, 0.0, MUG_PARAMS["mug_rest_z"] + 0.06])
    world.grasp("right", "mug")
    for _ in range(MUG_PARAMS["handover_steps"] + 2):
        assert judge.evaluate() is False
    assert judge.stages["handover"] is False

    _mug_through_pick(judge, world)
    # Left still grasping while right grasps: not a handover yet.
    world.grasp("right", "mug")
    for _ in range(MUG_PARAMS["handover_steps"] + 1):
        assert judge.evaluate() is False
    # Left releases: handover proceeds.
    world.contacts = [c for c in world.contacts if not c[0].startswith("left_")]
    for _ in range(MUG_PARAMS["handover_steps"] - 1):
        assert judge.evaluate() is False
    judge.evaluate()
    assert judge.stages["handover"] is True


def test_mug_hang_full_sequence_and_stability() -> None:
    """Hang: at the tree, high, released, z-stable for hang_steps."""
    judge, world = _mug_judge()
    _mug_through_pick(judge, world)
    _mug_through_handover(judge, world)
    world.release()
    # At the tree, above hang_min_z.
    world.set_pose("mug", [0.2, 0.1, MUG_PARAMS["hang_min_z"] + 0.02])
    for _ in range(MUG_PARAMS["hang_steps"] - 1):
        assert judge.evaluate() is False
    assert judge.evaluate() is True  # all stages latched


def test_mug_hang_z_drift_resets() -> None:
    """Z drift beyond the stability band restarts the hang counter."""
    judge, world = _mug_judge()
    _mug_through_pick(judge, world)
    _mug_through_handover(judge, world)
    world.release()
    world.set_pose("mug", [0.2, 0.1, MUG_PARAMS["hang_min_z"] + 0.02])
    judge.evaluate()
    judge.evaluate()
    # Drift 4 cm — beyond hang_z_stability_m 0.03: counter restarts.
    world.set_pose("mug", [0.2, 0.1, MUG_PARAMS["hang_min_z"] + 0.06])
    judge.evaluate()  # the drifted frame itself resets the counter
    for _ in range(MUG_PARAMS["hang_steps"] - 1):
        assert judge.evaluate() is False
    assert judge.stages["hang"] is False
    judge.evaluate()
    assert judge.stages["hang"] is True


def test_mug_hang_requires_release() -> None:
    """A gripper still on the mug defeats the hang check."""
    judge, world = _mug_judge()
    _mug_through_pick(judge, world)
    _mug_through_handover(judge, world)
    world.set_pose("mug", [0.2, 0.1, MUG_PARAMS["hang_min_z"] + 0.02])
    # right gripper still attached (from the handover grasp)
    for _ in range(MUG_PARAMS["hang_steps"] + 1):
        assert judge.evaluate() is False
    world.release()
    for _ in range(MUG_PARAMS["hang_steps"]):
        judge.evaluate()
    assert judge.stages["hang"] is True


# ----------------------------------------------------------------------
# spec validation
# ----------------------------------------------------------------------


def test_judge_rejects_bad_spec() -> None:
    """Bad versions, unknown tasks and missing params raise."""
    world = _FakeWorld(["mug", "mug_tree"])
    world.set_pose("mug", [0.0, 0.0, 0.8])
    world.set_pose("mug_tree", [0.2, 0.1, 0.9])
    state = YamlabWorldState(world, _meta(["mug", "mug_tree"]))
    with pytest.raises(YamlabJudgeError):
        YamlabJudge({"version": 99, "task": "hang_mug_on_tree"}, state)
    with pytest.raises(YamlabJudgeError):
        YamlabJudge({"version": 1, "task": "nope"}, state)
    with pytest.raises(YamlabJudgeError):
        YamlabJudge({"version": 1, "task": "hang_mug_on_tree"}, state)
