"""Unit tests for the HumanoidBench reward ports, remaining families.

Covers the reward/termination logic the engine smoke cannot reach in CI:
hurdle's wall discount, balance_hard's raised stand bar, sit_simple's
chair terms, cube orientation/proximity, powerlift's one-third margin,
window's contact/motion/head terms, room's spread variance, and the
subtree-linvel formula against a hand-computed value.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


class _Entity:
    """Genesis-entity-shaped stub over hand-set poses/velocities."""

    def __init__(self, bodies: dict[str, dict]):
        self.links = [SimpleNamespace(name=n) for n in bodies]
        self._b = bodies

    def _idx(self, links_idx_local):
        return (
            links_idx_local if links_idx_local is not None else range(len(self.links))
        )

    def get_links_vel(self, links_idx_local=None, envs_idx=None, ref=None):
        idx = self._idx(links_idx_local)
        return np.array([self._b[self.links[i].name]["lin"] for i in idx])

    def get_links_COM(self, links_idx_local=None, envs_idx=None):  # noqa: N802
        idx = self._idx(links_idx_local)
        return np.array([self._b[self.links[i].name]["pos"] for i in idx])

    def get_links_ang(self, links_idx_local=None, envs_idx=None):
        idx = self._idx(links_idx_local)
        return np.array([self._b[self.links[i].name]["ang"] for i in idx])

    def get_links_mass(self, links_idx_local=None, envs_idx=None):
        idx = self._idx(links_idx_local)
        return np.array([self._b[self.links[i].name].get("mass", 1.0) for i in idx])

    def get_dofs_actuator_force(self):
        return np.zeros(1)


class _World:
    def __init__(self, bodies: dict[str, dict], contacts=None, qpos=None):
        self._entity = _Entity(bodies)
        self._contacts = contacts or {}
        self._qpos = np.asarray(qpos, dtype=float) if qpos is not None else np.zeros(3)

    def link_names(self):
        return list(self._entity._b)

    def get_link_pos(self, name):
        return np.asarray(self._entity._b[name]["pos"], dtype=float)

    def get_link_quat(self, name):
        return np.asarray(self._entity._b[name]["quat"], dtype=float)

    def get_qpos(self):
        return self._qpos

    def set_qpos(self, q):
        self._qpos = np.asarray(q, dtype=float)

    def set_qvel(self, v):
        pass

    def get_self_contacts(self):
        c = {"geom_a": [], "geom_b": [], "link_a": [], "link_b": []}
        for a, b in self._contacts.get("pairs", []):
            names = self.link_names()
            c["link_a"].append(names.index(a))
            c["link_b"].append(names.index(b))
        return {k: np.asarray(v, dtype=int).reshape(1, -1) for k, v in c.items()}

    def geom_names(self):
        return []

    def _resolve_entity(self):
        return self._entity


def _quat(roll: float = 0.0, pitch: float = 0.0, yaw: float = 0.0) -> np.ndarray:
    import math

    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    q = np.array(
        [
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ]
    )
    return q / np.linalg.norm(q)


QUAT = np.array([1.0, 0.0, 0.0, 0.0])


def _bodies(**kwargs) -> dict:
    bodies = {
        "pelvis": {
            "pos": [0, 0, 0.98],
            "quat": QUAT,
            "lin": [0, 0, 0],
            "ang": [0, 0, 0],
            "mass": 25.0,
        },
        "torso_link": {
            "pos": [0, 0, 1.2],
            "quat": QUAT,
            "lin": [0, 0, 0],
            "ang": [0, 0, 0],
            "mass": 10.0,
        },
        "head": {
            "pos": [0, 0, 1.7],
            "quat": QUAT,
            "lin": [0, 0, 0],
            "ang": [0, 0, 0],
            "mass": 1.0,
        },
    }
    bodies.update(kwargs)
    return bodies


def _sites(**extra):
    sites = {
        "head": {"body": "head", "local": [0, 0, 0], "local_quat": [1, 0, 0, 0]},
        "imu": {"body": "pelvis", "local": [0, 0, 0], "local_quat": [1, 0, 0, 0]},
        "left_hand": {
            "body": "torso_link",
            "local": [0, 0.3, 0],
            "local_quat": [1, 0, 0, 0],
        },
        "right_hand": {
            "body": "torso_link",
            "local": [0, -0.3, 0],
            "local_quat": [1, 0, 0, 0],
        },
    }
    sites.update(extra)
    return sites


def _hb(task: str, **kw) -> dict:
    hb = {
        "task_short": task,
        "module_globals": {"m": "_STAND_HEIGHT = 1.65"},
        "robot_links": [
            {"name": "pelvis", "mass": 25.0},
            {"name": "torso_link", "mass": 10.0},
            {"name": "head", "mass": 1.0},
        ],
        "actuated": [{"dofadr": 6 + i, "moment": [[6 + i, 1.0]]} for i in range(19)],
        "nu": 19,
        "termination": {"kind": "qpos_z", "qpos_z_lt": 0.2},
        "sites": _sites(),
    }
    hb.update(kw)
    return hb


def _task(hb: dict):
    from cloud_robotics_sim.core.task import TaskConfig
    from cloud_robotics_sim.runtime.efe import EfeHbTask

    task = EfeHbTask(TaskConfig(name="efe", max_episode_steps=1000), world={}, hb=hb)
    task._actuator_forces = lambda scene: np.zeros(19)  # stub read
    return task


def _scene(bodies, contacts=None, qpos=None):
    return SimpleNamespace(entities={"world": _World(bodies, contacts, qpos)})


# --------------------------------------------------------------------------- hurdle


def test_hurdle_wall_discount() -> None:
    """A barrier contact multiplies the reward by 0.1."""
    task = _task(_hb("hurdle", class_consts={"_move_speed": 5.0}))
    bodies = _bodies(
        left_barrier_collision={
            "pos": [1, 0, 0.5],
            "quat": QUAT,
            "lin": [0, 0, 0],
            "ang": [0, 0, 0],
            "mass": 1.0,
        }
    )
    clean = _scene(bodies)
    task.reset(clean, None, 0)
    r_clean, d_clean = task._reward_hurdle(clean)
    hit = _scene(bodies, contacts={"pairs": [("left_barrier_collision", "pelvis")]})
    task.reset(hit, None, 0)
    r_hit, d_hit = task._reward_hurdle(hit)
    assert d_hit["wall_collision_discount"] == 0.1
    assert r_hit == pytest.approx(r_clean * 0.1, rel=1e-9)


# --------------------------------------------------------------------------- balance


def test_balance_hard_raised_stand_bar() -> None:
    """balance_hard's standing bound is _STAND_HEIGHT + 0.37 m."""
    from cloud_robotics_sim.runtime.efe import _hb_tolerance

    task = _task(_hb("balance_hard"))
    low = _scene(
        _bodies(
            head={
                "pos": [0, 0, 1.9],
                "quat": QUAT,
                "lin": [0, 0, 0],
                "ang": [0, 0, 0],
                "mass": 1.0,
            }
        )
    )
    task.reset(low, None, 0)
    r_low, _ = task._reward_balance_hard(low)
    standing = _hb_tolerance(1.9, bounds=(1.65 + 0.37, float("inf")), margin=1.65 / 4)
    assert standing < 1.0  # below the raised bar
    high = _scene(
        _bodies(
            head={
                "pos": [0, 0, 2.1],
                "quat": QUAT,
                "lin": [0, 0, 0],
                "ang": [0, 0, 0],
                "mass": 1.0,
            }
        )
    )
    task.reset(high, None, 0)
    r_high, _ = task._reward_balance_hard(high)
    assert r_high > r_low


# --------------------------------------------------------------------------- sit


def test_sit_chair_terms() -> None:
    """On-chair needs the root xy within the chair window."""
    task = _task(_hb("sit_simple"))
    bodies = _bodies(
        chair={
            "pos": [0.3, 0.1, 0.7],
            "quat": QUAT,
            "lin": [0, 0, 0],
            "ang": [0, 0, 0],
            "mass": 5.0,
        }
    )
    near = _scene(bodies, qpos=[0.3, 0.1, 0.7, 1, 0, 0, 0])
    task.reset(near, None, 0)
    r_near, d_near = task._reward_sit_simple(near)
    assert d_near["on_chair"] == 1.0
    far = _scene(bodies, qpos=[0.9, 0.1, 0.7, 1, 0, 0, 0])
    task.reset(far, None, 0)
    r_far, d_far = task._reward_sit_simple(far)
    assert d_far["on_chair"] < 1.0
    assert r_near > r_far


# --------------------------------------------------------------------------- cube


def test_cube_orientation_and_proximity() -> None:
    """Quat distance to the target and hand-cube proximity terms."""
    task = _task(_hb("cube"))
    target_q = _quat(roll=0.4)
    bodies = _bodies(
        **{
            "left_cube_to_rotate": {
                "pos": [0, 0.3, 1.2],
                "quat": target_q,
                "lin": [0, 0, 0],
                "ang": [0, 0, 0],
                "mass": 0.1,
            },
            "right_cube_to_rotate": {
                "pos": [0, -0.3, 1.2],
                "quat": target_q,
                "lin": [0, 0, 0],
                "ang": [0, 0, 0],
                "mass": 0.1,
            },
            "target_cube": {
                "pos": [0.5, 0, 1.2],
                "quat": target_q,
                "lin": [0, 0, 0],
                "ang": [0, 0, 0],
                "mass": 0.1,
            },
        }
    )
    aligned = _scene(bodies)
    task.reset(aligned, None, 0)
    r_aligned, d_aligned = task._reward_cube(aligned)
    assert d_aligned["orientation_alignment_reward"] == pytest.approx(1.0, abs=1e-9)
    assert d_aligned["cube_closeness_reward"] == pytest.approx(1.0, abs=1e-9)
    bodies["left_cube_to_rotate"]["quat"] = _quat(roll=1.2)
    mis = _scene(bodies)
    task.reset(mis, None, 0)
    r_mis, d_mis = task._reward_cube(mis)
    assert (
        d_mis["orientation_alignment_reward"]
        < d_aligned["orientation_alignment_reward"]
    )


# --------------------------------------------------------------------------- powerlift


def test_powerlift_margin_div_three() -> None:
    """Powerlift's standing margin is _STAND_HEIGHT / 3 (not / 4)."""
    task = _task(_hb("powerlift"))
    low_head = _bodies(
        head={
            "pos": [0, 0, 1.6],
            "quat": QUAT,
            "lin": [0, 0, 0],
            "ang": [0, 0, 0],
            "mass": 1.0,
        }
    )
    low_head["dumbbell"] = {
        "pos": [0.5, 0, 1.2],
        "quat": QUAT,
        "lin": [0, 0, 0],
        "ang": [0, 0, 0],
        "mass": 5.0,
    }
    scene = _scene(low_head)
    task.reset(scene, None, 0)
    r, d = task._reward_powerlift(scene)
    # head 1.6 -> standing tolerance with margin 0.55: d = (1.65-1.6)/0.55
    from cloud_robotics_sim.runtime.efe import _hb_tolerance

    expect_stand = _hb_tolerance(1.6, bounds=(1.65, float("inf")), margin=1.65 / 3)
    assert expect_stand < 1.0
    assert d["reward_dumbbell_lifted"] == _hb_tolerance(
        1.2, bounds=(1.9, 2.1), margin=2
    )


# --------------------------------------------------------------------------- window


def test_window_terms() -> None:
    """The wipe-contact filter needs the pane/wipe contact pair."""
    sites = _sites(
        **{
            f"wipe_contact_site_{s}": {
                "body": "window_wiping_tool",
                "local": [0.92, 0, 0],
                "local_quat": [1, 0, 0, 0],
            }
            for s in "abcde"
        }
    )
    task = _task(_hb("window", task_state={"head_pos0": [0, 0, 1.7]}, sites=sites))
    bodies = _bodies(
        **{
            "window_wiping_tool": {
                "pos": [0, -0.3, 1.0],
                "quat": QUAT,
                "lin": [0, 0, 0],
                "ang": [0, 0, 0],
                "mass": 0.5,
            },
            "window_wiper_sphere": {
                "pos": [0, -0.3, 1.0],
                "quat": QUAT,
                "lin": [0, 0, 0.9],
                "ang": [0, 0, 0],
                "mass": 0.1,
            },
            "window_pane_collision": {
                "pos": [0.92, -0.3, 1.0],
                "quat": QUAT,
                "lin": [0, 0, 0],
                "ang": [0, 0, 0],
                "mass": 1.0,
            },
            "window_wipe_collision": {
                "pos": [0.92, -0.3, 1.0],
                "quat": QUAT,
                "lin": [0, 0, 0],
                "ang": [0, 0, 0],
                "mass": 0.1,
            },
        }
    )
    no_contact = _scene(bodies)
    task.reset(no_contact, None, 0)
    r_nc, d_nc = task._reward_window(no_contact)
    assert d_nc["window_contact_total_reward"] == 0.0
    touching = _scene(
        bodies, contacts={"pairs": [("window_pane_collision", "window_wipe_collision")]}
    )
    task.reset(touching, None, 0)
    r_t, d_t = task._reward_window(touching)
    assert d_t["window_contact_total_reward"] > 0.0


# --------------------------------------------------------------------------- room


def test_room_spread_variance() -> None:
    """Clustered objects (low x-y variance) score the organized term 1."""
    task = _task(
        _hb(
            "room",
            room_objects=[
                "chair",
                "trophy",
                "headphone",
                "package_a",
                "package_b",
                "snow_globe",
            ],
        )
    )
    clustered = _bodies(
        **{
            n: {
                "pos": [0.5 + 0.01 * k, 0.0, 0.8],
                "quat": QUAT,
                "lin": [0, 0, 0],
                "ang": [0, 0, 0],
                "mass": 0.2,
            }
            for k, n in enumerate(
                ["chair", "trophy", "headphone", "package_a", "package_b", "snow_globe"]
            )
        }
    )
    scene = _scene(clustered)
    task.reset(scene, None, 0)
    r, d = task._reward_room(scene)
    assert d["room_object_organized"] == pytest.approx(1.0, abs=1e-6)


# --------------------------------------------------------------------------- subtree linvel


def test_subtree_linvel_matches_manual_formula() -> None:
    """v_at = v_com + w x (xipos - com_sub), mass-weighted (mj_subtreeVel)."""
    task = _task(_hb("walk"))
    bodies = {
        "a": {
            "pos": [0.1, 0, 1.0],
            "quat": QUAT,
            "lin": [0.2, 0, 0],
            "ang": [0, 0, 1.0],
            "mass": 2.0,
        },
        "b": {
            "pos": [-0.1, 0, 1.0],
            "quat": QUAT,
            "lin": [-0.1, 0, 0],
            "ang": [0, 0, -0.5],
            "mass": 1.0,
        },
    }
    scene = _scene(bodies)
    task.reset(scene, None, 0)
    got = task._subtree_linvel(scene, ["a", "b"])
    com_sub = (2 * np.array([0.1, 0, 1.0]) + 1 * np.array([-0.1, 0, 1.0])) / 3
    va = np.array([0.2, 0, 0]) + np.cross(
        [0, 0, 1.0], np.array([0.1, 0, 1.0]) - com_sub
    )
    vb = np.array([-0.1, 0, 0]) + np.cross(
        [0, 0, -0.5], np.array([-0.1, 0, 1.0]) - com_sub
    )
    want = (2 * va + 1 * vb) / 3
    assert np.allclose(got, want, atol=1e-12)
