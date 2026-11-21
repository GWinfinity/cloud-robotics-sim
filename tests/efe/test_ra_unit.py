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
from typing import Any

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
    verts = [
        [sx * 0.03, sy * 0.03, sz * 0.03]
        for sx in (-1, 1)
        for sy in (-1, 1)
        for sz in (-1, 1)
    ]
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

    scene = SimpleNamespace(
        entities={"world": _ContactWorld(held_poses, world._lin, world._ang)}
    )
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


# ---------------------------------------------------------------------------
# buzz-wire-3d traversal (topogym BuzzWireTask.evaluate_transition port)
# ---------------------------------------------------------------------------

#: wand quaternion whose body z-axis (ring normal) points along +x.
RING_QUAT_X = np.array([np.cos(np.pi / 4), 0.0, np.sin(np.pi / 4), 0.0])


def _buzz_rail() -> list[list[float]]:
    """Straight 1 m rail tilted in x (x = 0.05 y) so the ring plane pierces it."""
    return [[0.05 * k * 0.01, k * 0.01, 0.0] for k in range(101)]


def _buzz_ra() -> dict:
    return {
        "family": "buzz-wire-3d",
        "control_hz": 40,
        "buzz": {
            "wand_body": "wand",
            "rail": _buzz_rail(),
            "aperture_m": 0.01,
            "table_height_m": -1.0,  # synthetic rail lives at z=0
            "base_elevation_m": 0.125,
            "layout": {
                "loop_radius_m": 0.0154,
                "loop_tube_radius_m": 0.00126,
                "wire_radius_m": 0.00147,
                "stem_length_m": 0.01596,
                "grip_half_thickness_m": 0.0035,
                "base_size_m": [0.5201, 0.3689, 0.0175],
            },
            "terminal": {
                "finish_position_tolerance_m": 0.005,
                "finish_angle_tolerance_deg": 10.0,
                "maximum_speed_m_s": 0.001,
                "maximum_angular_speed_rad_s": 0.02,
                "start_route_tolerance_m": 0.01,
                "route_progress_tolerance_m": 0.003,
            },
            "stable_duration_s": 1.0,
        },
    }


def _buzz_scene(wand_pos, quat=None, contacts=()):
    poses = {
        "wand": (
            np.asarray(wand_pos, dtype=float),
            quat if quat is not None else RING_QUAT_X,
        ),
        "wire": (np.zeros(3), QUAT),
        "wire_base": (np.zeros(3), QUAT),
        "panda_link": (np.zeros(3), QUAT),
    }
    names = list(poses)

    class _CWorld(_StubWorld):
        def get_self_contacts(self):
            return {
                "geom_a": [],
                "geom_b": [],
                "link_a": [names.index(a) for a, _ in contacts],
                "link_b": [names.index(b) for _, b in contacts],
            }

    return SimpleNamespace(entities={"world": _CWorld(poses)})


def _walk_y(task, ys) -> None:
    """Advance the wand along the test rail one y position per control step."""
    for k, y in enumerate(ys):
        scene = _buzz_scene([0.05 * y, y, 0.0])
        if k == 0:
            task.reset(scene, None, 0)
        task._predicate(scene)


def _mat_to_quat(m: np.ndarray) -> np.ndarray:
    """Rotation matrix -> (w, x, y, z), for composing finish-pose quaternions."""
    t = float(np.trace(m))
    if t > 0:
        s = np.sqrt(t + 1.0) * 2.0
        return np.array(
            [
                0.25 * s,
                (m[2, 1] - m[1, 2]) / s,
                (m[0, 2] - m[2, 0]) / s,
                (m[1, 0] - m[0, 1]) / s,
            ]
        )
    i = int(np.argmax(np.diag(m)))
    j, k = (i + 1) % 3, (i + 2) % 3
    s = np.sqrt(1.0 + m[i, i] - m[j, j] - m[k, k]) * 2.0
    q = np.zeros(4)
    q[0] = (m[k, j] - m[j, k]) / s
    q[i + 1] = 0.25 * s
    q[j + 1] = (m[j, i] + m[i, j]) / s
    q[k + 1] = (m[k, i] + m[i, k]) / s
    return q


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product of two (w, x, y, z) quaternions."""
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ]
    )


def test_aperture_crossings_clean_hit_and_miss() -> None:
    """One pierce through the ring disk hits; a pierce outside the disk misses."""
    from cloud_robotics_sim.runtime.efe import EfeRaTask

    rail = np.array(
        [[-1.0, 0.0, -1.0], [-0.5, 0.0, -0.5], [0.5, 0.0, 0.5], [1.0, 0.0, 1.0]]
    )
    hits, ambiguous = EfeRaTask._aperture_crossings(
        rail, np.zeros(3), np.array([1.0, 0, 0]), 0.75
    )
    assert ambiguous is False
    assert len(hits) == 1
    assert abs(hits[0]["material_coordinate"] - 1.5) < 1e-9
    # offset center: the pierce point lands outside the aperture disk
    hits, ambiguous = EfeRaTask._aperture_crossings(
        rail, np.array([0.0, 0.5, 0.0]), np.array([1.0, 0, 0]), 0.1
    )
    assert hits == [] and ambiguous is False


def test_aperture_crossings_coplanar_vertex_is_ambiguous() -> None:
    """A rail vertex sitting in the disk on the plane makes the sample ambiguous."""
    from cloud_robotics_sim.runtime.efe import EfeRaTask

    rail = np.array([[-1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    hits, ambiguous = EfeRaTask._aperture_crossings(
        rail, np.zeros(3), np.array([0.0, 0.0, 1.0]), 0.5
    )
    assert ambiguous is True


def test_buzz_touching_wire_fails() -> None:
    """Wand x wire contact is the immediate wire_touched failure."""
    task = _task(_buzz_ra())
    scene = _buzz_scene([0.025, 0.5, 0.0], contacts=[("wand", "wire")])
    task.reset(scene, None, 0)
    assert task._predicate(scene) is False


def test_buzz_traversal_then_deck_finish() -> None:
    """Cursor advances start->end; the deck finish pose then completes."""
    ra = _buzz_ra()
    task = _task(ra)
    # start just inside the 10 mm start tolerance, then walk in 5 cm steps;
    # the last sample lands between rail vertices 99 and 100 (cursor >= L-1cm)
    ys = [0.005] + [0.005 + 0.05 * k for k in range(1, 20)] + [0.995]
    for k, y in enumerate(ys):
        scene = _buzz_scene([0.05 * y, y, 0.0])
        if k == 0:
            task.reset(scene, None, 0)
        assert task._predicate(scene) is False
        assert task._buzz_state["started"] is True
    assert task._buzz_state["traversal_complete"] is True
    # finish: rest pose on the deck, supported by wire_base, no robot contact
    end_p, end_r = task._buzz_finish_pose(ra["buzz"])
    end_quat = _mat_to_quat(end_r)
    scene = _buzz_scene(end_p, quat=end_quat, contacts=[("wand", "wire_base")])
    assert task._predicate(scene) is True


def _buzz_rail_parallel_pass() -> list[list[float]]:
    """Rail whose second half returns beside the first (x offset +0.02).

    A wand threaded on the first pass sits 20 mm off the returning pass —
    the ring plane pierces the neighbour, not the threaded wire.
    """
    rail = [[0.05 * k * 0.01, k * 0.01, 0.0] for k in range(51)]
    rail += [[0.05 * y + 0.02, y, 0.0] for y in (0.5 - 0.01 * j for j in range(1, 51))]
    return rail


def test_buzz_branch_jump_resets_start() -> None:
    """A pierce jump beyond 2x body movement loses started (maze ambiguity)."""
    ra = _buzz_ra()
    ra["buzz"]["rail"] = _buzz_rail_parallel_pass()
    task = _task(ra)
    # walk the first pass to mid-route: cursor ~0.455, started
    ys = [0.005] + [0.005 + 0.05 * k for k in range(1, 10)]
    _walk_y(task, ys)
    assert task._buzz_state["started"] is True
    # teleport 20 mm onto the returning pass: body moves 20 mm but the only
    # pierce is the neighbour wire at material ~0.55 -> gate fails
    jump = _buzz_scene([0.05 * 0.455 + 0.02, 0.455, 0.0])
    assert task._predicate(jump) is False
    assert task._buzz_state["started"] is False
    assert task._buzz_state["traversal_complete"] is False


def test_buzz_wrong_finish_orientation_fails() -> None:
    """A finish pose 90 deg off the rest pose (both half-turn branches) fails."""
    ra = _buzz_ra()
    task = _task(ra)
    ys = [0.005] + [0.005 + 0.05 * k for k in range(1, 20)] + [0.995]
    _walk_y(task, ys)
    assert task._buzz_state["traversal_complete"] is True
    end_p, end_r = task._buzz_finish_pose(ra["buzz"])
    end_quat = _mat_to_quat(end_r)
    q90 = np.array([np.cos(np.pi / 4), 0.0, 0.0, np.sin(np.pi / 4)])
    bad = _quat_mul(q90, end_quat)
    scene = _buzz_scene(end_p, quat=bad, contacts=[("wand", "wire_base")])
    assert task._predicate(scene) is False


# ---------------------------------------------------------------------------
# fiber-bundling ordered passage (topogym FiberBundlingTask port)
# ---------------------------------------------------------------------------

#: Link quaternion mapping body x-axis to +z (the stub's passage direction).
FIBER_QUAT_Z = np.array([np.cos(np.pi / 4), 0.0, -np.sin(np.pi / 4), 0.0])


def _fiber_ra(strands: int = 2, segs: int = 3) -> dict:
    return {
        "family": "fiber-bundling",
        "control_hz": 40,
        "fiber": {
            "bundle_prefix": "fiber_bundle",
            "strand_count": strands,
            "strand_segments": segs,
            "station_length_m": 0.01,
            "fiber_radius_m": 0.0012,
            "trunk_count": 1,
            "trunk_step_m": 0.04,
            "trunk_radius_m": 0.012,
            "ring_center_m": [0.0, 0.0, 0.0],
            "ring_quat_wxyz": [1.0, 0.0, 0.0, 0.0],
            "ring_tube_radius_m": 0.004,
            "minimum_aperture_radius_m": 0.01348,
            "table_height_m": -1.0,  # stub bundle lives at z=0
            "terminal": {"maximum_bend_deg": 60.0},
            "stable_duration_s": 0.5,
        },
    }


def _fiber_scene(z: float, contacts=(), bend_kink: bool = False) -> Any:
    """Bundle with the tip leading: stations tip-first at z, z-1cm, ..., z-3cm.

    Link ``fiber_XX_00`` is the root-side capsule (upstream chain runs
    root->tip along body x), so its origin sits deepest.
    """
    ra = _fiber_ra()
    segs = ra["fiber"]["strand_segments"]
    poses = {}
    for s in range(ra["fiber"]["strand_count"]):
        for j in range(segs):
            pos = np.array([0.0, 0.0, z - 0.01 * (segs - j)])
            if bend_kink and s == 0 and j == 1:
                pos = pos + np.array([0.0, 0.02, 0.0])
            poses[f"fiber_bundle::fiber_{s:02d}_{j:02d}"] = (pos, FIBER_QUAT_Z)
    poses["fiber_bundle::trunk_00"] = (np.array([0.0, 0.0, z]), FIBER_QUAT_Z)
    poses["left_finger"] = (np.array([1.0, 1.0, 1.0]), QUAT)
    poses["right_finger"] = (np.array([1.0, -1.0, 1.0]), QUAT)
    names = list(poses)

    class _CWorld(_StubWorld):
        def get_self_contacts(self):
            return {
                "geom_a": [],
                "geom_b": [],
                "link_a": [names.index(a) for a, _ in contacts],
                "link_b": [names.index(b) for _, b in contacts],
            }

    return SimpleNamespace(entities={"world": _CWorld(poses)})


def test_advance_passage_tip_first_then_root() -> None:
    """The tip station leads; a root-first crossing gets no credit."""
    from cloud_robotics_sim.runtime.efe import EfeRaTask

    hist = EfeRaTask._passage_initial(
        np.array([[0, 0, -0.02], [0, 0, -0.04], [0, 0, -0.06]])
    )
    radius, half = 0.01748, 0.0052
    # root station jumps both planes alone: order violated, no credit
    done, hist, info = EfeRaTask._advance_passage(
        np.array([[0, 0, -0.02], [0, 0, -0.04], [0, 0, 0.02]]),
        hist,
        np.zeros(3),
        np.array([0.0, 0.0, 1.0]),
        radius,
        half,
    )
    assert done is False and info["ordered_this_tick"] is False
    assert np.all(hist["stages"] == 0)
    # tip alone passes both planes: tip credited, others untouched
    hist = EfeRaTask._passage_initial(
        np.array([[0, 0, -0.02], [0, 0, -0.04], [0, 0, -0.06]])
    )
    done, hist, info = EfeRaTask._advance_passage(
        np.array([[0, 0, 0.02], [0, 0, -0.04], [0, 0, -0.06]]),
        hist,
        np.zeros(3),
        np.array([0.0, 0.0, 1.0]),
        radius,
        half,
    )
    assert done is False
    assert list(hist["stages"]) == [2, 0, 0]


def test_fiber_full_passage_succeeds() -> None:
    """Walk the whole bundle past the ring: predicate completes at the end."""
    task = _task(_fiber_ra())
    zs = [-0.10 + 0.01 * k for k in range(21)]
    for k, z in enumerate(zs):
        scene = _fiber_scene(z)
        if k == 0:
            task.reset(scene, None, 0)
        pred = task._predicate(scene)
        if z < 0.03:
            assert pred is False
    assert task._predicate(_fiber_scene(zs[-1])) is True


def test_fiber_gripper_contact_fails() -> None:
    """Gripper x strand contact fails immediately, even before the ring."""
    task = _task(_fiber_ra())
    scene = _fiber_scene(-0.1, contacts=[("left_finger", "fiber_bundle::fiber_00_00")])
    task.reset(scene, None, 0)
    assert task._predicate(scene) is False


def test_fiber_bend_limit_fails() -> None:
    """A >60 deg kink keeps the predicate False even after full passage."""
    task = _task(_fiber_ra())
    zs = [-0.10 + 0.01 * k for k in range(21)]
    for k, z in enumerate(zs):
        scene = _fiber_scene(z)
        if k == 0:
            task.reset(scene, None, 0)
        task._predicate(scene)
    kinked = _fiber_scene(zs[-1], bend_kink=True)
    assert task._predicate(kinked) is False
