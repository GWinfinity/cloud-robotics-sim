"""Unit tests for the RoboARC placement ports (no engine).

Covers the topogym GoalRegion verdict logic the engine smoke cannot reach
in CI: contains (border margin + z window), system_side (separator plane),
the quiet clause, and the stable-duration confirmation window in
``EfeRaTask.step`` — all on a hand-set stub world.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

QUAT = np.array([1.0, 0.0, 0.0, 0.0])


class _StubWorld:
    """Poses/velocities by link name; contacts always empty."""

    def __init__(self, poses: dict[str, tuple], lin=None, ang=None):
        self._poses = poses
        self._lin = lin or {}
        self._ang = ang or {}

    def link_names(self) -> list[str]:
        return list(self._poses)

    def get_link_pos(self, name: str) -> np.ndarray:
        return np.asarray(self._poses[name][0], dtype=float)

    def get_link_quat(self, name: str) -> np.ndarray:
        return np.asarray(self._poses[name][1], dtype=float)

    def get_qpos(self) -> np.ndarray:
        return np.zeros(3)

    def get_self_contacts(self) -> dict:
        return {"geom_a": [], "geom_b": [], "link_a": [], "link_b": []}

    def _resolve_entity(self):
        world = self

        class _E:
            links = [SimpleNamespace(name=n) for n in world._poses]

            def get_links_vel(self, links_idx_local=None, envs_idx=None, ref=None):
                idx = (
                    links_idx_local
                    if links_idx_local is not None
                    else range(len(self.links))
                )
                return np.array(
                    [world._lin.get(self.links[i].name, [0, 0, 0]) for i in idx]
                )

            def get_links_ang(self, links_idx_local=None, envs_idx=None):
                idx = (
                    links_idx_local
                    if links_idx_local is not None
                    else range(len(self.links))
                )
                return np.array(
                    [world._ang.get(self.links[i].name, [0, 0, 0]) for i in idx]
                )

        return _E()


def _scene(poses, lin=None, ang=None):
    return SimpleNamespace(entities={"world": _StubWorld(poses, lin, ang)})


def _ra(vertices_target=None, vertices_remainder=None) -> dict:
    return {
        "family": "interlocked-claws",
        "control_hz": 40,
        "placement": {
            "target": "piece_0",
            "remainder": ["piece_1"],
            "part_vertices": {
                "piece_0": vertices_target
                or [[sx * 0.05, sy * 0.05, 0.0] for sx in (-1, 1) for sy in (-1, 1)],
                "piece_1": vertices_remainder or [[0.0, 0.1, 0.0]],
            },
            "goal_region": {
                "center_xy_m": [0.0, 0.3],
                "half_size_m": [0.1, 0.1],
                "table_height_m": 0.92,
                "placement_height_m": 0.2,
                "separator_normal_xy": [0.0, 1.0],
                "separator_offset_m": 0.105,
                "separation_margin_m": 0.02,
                "boundary_margin_m": 0.001,
                "penetration_tolerance_m": 0.001,
            },
            "linear_limit_m_s": 0.001,
            "angular_limit_rad_s": 0.02,
            "stable_duration_s": 0.5,
        },
    }


def _task(ra):
    from cloud_robotics_sim.core.task import TaskConfig
    from cloud_robotics_sim.runtime.efe import EfeRaTask

    return EfeRaTask(TaskConfig(name="efe", max_episode_steps=1000), world={}, ra=ra)


def test_region_contains_margin_and_z() -> None:
    """Border margin and the [table, table+height] z window both bind."""
    task = _task(_ra())
    region = task._ra["placement"]["goal_region"]
    assert task._region_contains(region, [[0.0, 0.3, 0.95]]) is True
    # outside the xy box
    assert task._region_contains(region, [[0.3, 0.3, 0.95]]) is False
    # inside xy but 1 mm across the shrunken border
    edge = 0.1 - 0.001 + 2e-3
    assert task._region_contains(region, [[edge, 0.3, 0.95]]) is False
    # below the table tolerance
    assert task._region_contains(region, [[0.0, 0.3, 0.918]]) is False
    # above the placement height
    assert task._region_contains(region, [[0.0, 0.3, 1.13]]) is False


def test_region_system_side() -> None:
    """The separator plane admits only the system side."""
    task = _task(_ra())
    region = task._ra["placement"]["goal_region"]
    assert task._region_system_side(region, [[0.0, 0.1, 0.95]]) is True
    assert task._region_system_side(region, [[0.0, 0.3, 0.95]]) is False


def test_predicate_requires_quiet() -> None:
    """A moving target fails the quiet clause even when fully placed."""
    ra = _ra()
    task = _task(ra)
    placed = {
        "piece_0": (np.array([0.0, 0.3, 0.95]), QUAT),
        "piece_1": (np.array([0.0, 0.0, 0.95]), QUAT),
    }
    still = _scene(placed)
    task.reset(still, None, 0)
    assert task._predicate(still) is True
    moving = _scene(placed, lin={"piece_0": [0.01, 0, 0]})
    task.reset(moving, None, 0)
    assert task._predicate(moving) is False


def test_stable_window_counts_consecutive_steps() -> None:
    """0.5 s at 40 Hz -> 20 consecutive predicate-true control steps."""
    task = _task(_ra())
    placed = {
        "piece_0": (np.array([0.0, 0.3, 0.95]), QUAT),
        "piece_1": (np.array([0.0, 0.0, 0.95]), QUAT),
    }
    scene = _scene(placed)
    task.reset(scene, None, 0)
    info = None
    for step in range(19):
        _, _, _, info = task.step(scene, None, np.zeros(14))
        assert info["ra"]["success"] is False
    _, _, _, info = task.step(scene, None, np.zeros(14))
    assert info["ra"]["success"] is True
    assert info["ra"]["stable_steps"] == 20


# --------------------------------------------------------------------------- cast-coil

def _coil_ra() -> dict:
    verts = [[sx * 0.03, sy * 0.03, sz * 0.03] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
    return {
        "family": "cast-coil",
        "control_hz": 40,
        "coil": {
            "pieces": ["coil_gold", "coil_silver"],
            "local_vertices": {"coil_gold": verts, "coil_silver": verts},
            "table_height_m": 0.46,
            "objective": "assemble",
            "pos_tol_m": 0.001,
            "rot_tol_rad": 0.02,
            "table_clearance_m": 0.003,
            "released_force_n": 0.05,
            "quiet_linear_m_s": 0.001,
            "quiet_angular_rad_s": 0.02,
        },
    }


def _coil_scene(separation_m: float, moving: bool = False):
    base = np.array([0.0, 0.0, 0.49])
    silver = base + np.array([separation_m, 0.0, 0.0])
    poses = {
        "coil_gold": (base, QUAT),
        "coil_silver": (silver, QUAT),
    }
    lin = {"coil_gold": [0.002, 0, 0], "coil_silver": [0, 0, 0]} if moving else None
    return _scene(poses, lin=lin)


def test_cast_coil_assembly_verdict() -> None:
    """Aligned quiet released pieces pass; offset or moving pieces fail."""
    task = _task(_coil_ra())
    apart = _coil_scene(0.05)
    task.reset(apart, None, 0)
    assert task._predicate(apart) is False
    aligned = _coil_scene(0.0005)
    task.reset(aligned, None, 0)
    assert task._predicate(aligned) is True
    moving = _coil_scene(0.0005, moving=True)
    task.reset(moving, None, 0)
    assert task._predicate(moving) is False


def test_cast_coil_release_needs_contact_evidence() -> None:
    """A robot-held piece (contact force above the release threshold) fails."""
    ra = _coil_ra()
    task = _task(ra)
    aligned = _coil_scene(0.0005)
    task.reset(aligned, None, 0)
    assert task._predicate(aligned) is True
    world = aligned.entities["world"]
    # inject a robot<->gold contact pair (left/waist robot link)
    held_poses = {**world._poses, "left/waist": (np.zeros(3), QUAT)}

    class _ContactWorld(type(world)):
        def get_self_contacts(self):
            names = self.link_names()
            return {
                "link_a": np.array([[names.index("left/waist")]]),
                "link_b": np.array([[names.index("coil_gold")]]),
                "force_a": np.ones((1, 3)),
                "force_b": np.ones((1, 3)),
                "geom_a": np.zeros((1, 1), dtype=int),
                "geom_b": np.zeros((1, 1), dtype=int),
            }

    scene = SimpleNamespace(entities={"world": _ContactWorld(held_poses, world._lin, world._ang)})
    task.reset(scene, None, 0)
    assert task._predicate(scene) is False


# --------------------------------------------------------------------------- lock-picking

def _lock_ra() -> dict:
    return {
        "family": "lock-picking",
        "control_hz": 40,
        "joints": [
            {"name": "lock_disc_0::disc_hinge", "qposadr": 0},
            {"name": "lock_disc_1::disc_hinge", "qposadr": 1},
        ],
        "lock": {
            "key_body": "lock_key",
            "disc_count": 2,
            "geometry": {
                "first_x": 0.0,
                "center_y": -0.26,
                "axis_z": 1.105,
                "pitch": 0.12,
                "grip_offset": 0.285,
                "disc_radius": 0.08,
                "disc_thickness": 0.01,
                "bore_radius": 0.0075,
                "slot_radius": 0.045,
                "slot_half_deg": 8.0,
                "tab_radius": 0.036,
                "tab_half_deg": 4.0,
                "tab_thickness": 0.005,
                "shaft_radius": 0.0065,
                "slots": [[0.0], [0.0]],
                "initial_disc_deg": [0.0, 0.0],
                "initial_key_deg": 0.0,
                "endpoint_deg": 0.0,
            },
            "rotor_stops": [
                {"bounds_deg": [-29.0, 24.0]},
                {"bounds_deg": [-29.0, 4.0]},
            ],
            "terminal": {
                "rotor_tolerance_deg": 0.5,
                "insertion_margin_m": 0.001,
                "shaft_contact_tolerance_m": 1e-05,
            },
            "table_height_m": 0.92,
            "stable_duration_s": 0.5,
        },
    }


def _lock_scene(key_x: float, disc0_deg: float = 0.0, disc1_deg: float = 0.0):
    poses = {
        "lock_key": (np.array([key_x, -0.26, 1.105]), QUAT),
        "lock_disc_0": (np.zeros(3), QUAT),
        "lock_disc_1": (np.zeros(3), QUAT),
    }

    class _QWorld(_StubWorld):
        def get_qpos(self):
            return np.radians([disc0_deg, disc1_deg])

    return SimpleNamespace(entities={"world": _QWorld(poses)})


def test_lock_insertion_verdict() -> None:
    """A key whose leading tab clears the last plate passes; a resting key fails."""
    task = _task(_lock_ra())
    rest = _lock_scene(0.0)
    task.reset(rest, None, 0)
    assert task._predicate(rest) is False
    # Tab back = x - tab_thickness/2*|axis_x| - tab_radius*norm(rot[0,1:])
    # must clear disc_x(2)+t/2+margin = 0.246 -> x >= 0.2485
    inserted = _lock_scene(0.249)
    task.reset(inserted, None, 0)
    assert task._predicate(inserted) is True


def test_lock_rotor_bounds_enforced() -> None:
    """A rotor angle outside its stop bounds fails even with a fully inserted key."""
    task = _task(_lock_ra())
    bad = _lock_scene(0.249, disc0_deg=30.0)
    task.reset(bad, None, 0)
    assert task._predicate(bad) is False
