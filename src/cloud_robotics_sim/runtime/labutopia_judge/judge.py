"""LabUtopia family success rules, ported verbatim from the EFE tooling.

Source of record: ``rcb_labutopia.py`` (EFE tasks/labutopia, 27 identical
copies mirrored at ``.efe_stage/efe-git/tasks/labutopia/``), classes
``PickRule`` … ``HeatLiquidRule`` — themselves step-for-step copies of
LabUtopia's controller ``_check_success`` / ``_check_phase_success`` /
``is_success`` (Rui-li023/LabUtopia @ 8df7278, MIT).

Semantics preserved:
* a rule is evaluated after every control step (60 Hz, one physics step per
  control step in LabUtopia);
* ``_held`` counts CONSECUTIVE true evaluations, 60 needed (HOLD_STEPS = 1 s);
* ``start()`` reads the references at the frozen initial state (the rules'
  ``z0`` / ``h0`` / anchors), exactly like LabUtopia's controllers do at their
  first step;
* pour's timer adds 0.012 per held step until 1.0 (84 steps = 1.4 s);
* shake counts five >= 0.05 m horizontal moves, then 60 steps within 0.01 m.

The world reads go through the :class:`LabutopiaWorldState` protocol —
``centre``/``origin``/``hand``/``size``/``quat`` — implemented by the runtime
task over the Genesis entities (see runtime/efe.py ``EfeLabutopiaTask``).
"""

from __future__ import annotations

import math
from typing import Any, Protocol

import numpy as np

HOLD_STEPS = 60  # LabUtopia's REQUIRED_SUCCESS_STEPS


class LabutopiaWorldState(Protocol):
    """The reads the rules need (world frame, metres / wxyz quats)."""

    def centre(self, path: str) -> np.ndarray: ...  # bbox centre of an object
    def origin(self, path: str) -> np.ndarray: ...  # a prim frame's position
    def hand(self) -> np.ndarray: ...  # the point between the fingertips (TCP)
    def size(self, path: str) -> np.ndarray: ...  # world-aligned bbox extent
    def quat(self, path: str) -> np.ndarray: ...  # a prim's wxyz orientation


def pour_threshold(item_name: str | None, source_size: np.ndarray) -> float:
    """LabUtopia's ``TaskUtils.get_pour_threshold`` (utils/task_utils.py),
    ported verbatim: half the container's height minus a per-item offset.
    """
    if item_name is None:
        return float(source_size[2]) / 2
    offset = {
        "conical_bottle02": 0.03,
        "conical_bottle03": 0.07,
        "conical_bottle04": 0.08,
        "beaker2": 0.02,
        "graduated_cylinder_01": 0.0,
        "graduated_cylinder_02": 0.0,
        "graduated_cylinder_03": 0.0,
        "graduated_cylinder_04": 0.0,
        "volume_flask": 0.05,
        "beaker": 0.02,
    }
    lowered = item_name.lower()
    for key in offset:
        if key in lowered:
            return float(source_size[2]) / 2 - offset[key]
    return float(source_size[2]) / 2


class LabutopiaRuleError(Exception):
    """A rule is asked for a read the world cannot provide (data defect)."""


class Rule:
    """Base: `start()` at the frozen state, `update()` after every step."""

    text = ""

    def __init__(self, world: LabutopiaWorldState, task: dict[str, Any]):
        self.world = world
        self.task = (
            task  # the family's object table (from the frozen instance's rule_values)
        )
        self.hold = 0
        self.phase = ""

    def _held(self, ok: bool) -> bool:
        self.hold = self.hold + 1 if ok else 0
        return self.hold >= HOLD_STEPS

    def start(self) -> None:
        raise NotImplementedError

    def update(self) -> bool:
        raise NotImplementedError

    def values(self) -> dict:
        return {}

    def state(self) -> dict:
        return {"phase": self.phase, "hold": int(self.hold)}


class PickRule(Rule):
    """The object's centre more than 0.1 m above where it started, 60 steps."""

    text = "the object's centre is more than 0.10 m above where it started, for 60 consecutive control steps (1 s)"

    def start(self) -> None:
        self.obj = self.task["object"]
        self.z0 = float(self.world.centre(self.obj)[2])

    def values(self) -> dict:
        return {
            "object": self.obj,
            "lift_m": float(self.world.centre(self.obj)[2]) - self.z0,
        }

    def update(self) -> bool:
        return self._held(float(self.world.centre(self.obj)[2]) > self.z0 + 0.1)


class PressRule(Rule):
    """The target button's moving part beyond x = 0.405 m, 60 steps."""

    text = "the target button's cap is pushed in beyond x = 0.405 m (it starts at x = 0.40), for 60 consecutive control steps (1 s)"

    def start(self) -> None:
        self.button = self.task["button"]

    def values(self) -> dict:
        return {"button": self.button, "x_m": float(self.world.origin(self.button)[0])}

    def update(self) -> bool:
        return self._held(float(self.world.origin(self.button)[0]) > 0.405)


class OpenRule(Rule):
    """Handle's centre > 0.12 m from start AND hand > 0.04 m from it, 60 steps."""

    text = (
        "the handle's centre is more than 0.12 m from where it started and the hand is more than 0.04 m from the "
        "handle's centre (the handle is released), for 60 consecutive control steps (1 s)"
    )
    MOVE, AWAY = 0.12, 0.04

    def start(self) -> None:
        self.handle = self.task["handle"]
        self.h0 = self.world.centre(self.handle)

    def values(self) -> dict:
        h = self.world.centre(self.handle)
        return {
            "handle": self.handle,
            "moved_m": float(np.linalg.norm(h - self.h0)),
            "hand_to_handle_m": float(np.linalg.norm(self.world.hand() - h)),
        }

    def _cond(self) -> bool:
        h = self.world.centre(self.handle)
        return bool(
            np.linalg.norm(h - self.h0) > self.MOVE
            and np.linalg.norm(self.world.hand() - h) > self.AWAY
        )

    def update(self) -> bool:
        return self._held(self._cond())


class OpenCloseRule(Rule):
    """Drawer: open (>0.13 m, hand away, 60 steps), then close (>0.13 m from
    the open reference, nearer to start than at the reference, hand away, 60).
    """

    text = (
        "first the handle's centre is more than 0.13 m from where it started with the hand more than 0.04 m from "
        "it, for 60 consecutive control steps (opened and released); then, measured from where the handle is at "
        "that moment, the handle is more than 0.13 m from there and nearer to where it started than it was, with "
        "the hand more than 0.04 m from it, for 60 consecutive control steps (closed and released)"
    )

    def start(self) -> None:
        self.handle = self.task["handle"]
        self.h0 = self.world.centre(self.handle)
        self.ref = self.h0
        self.phase = "open"

    def values(self) -> dict:
        h = self.world.centre(self.handle)
        return {
            "handle": self.handle,
            "phase": self.phase,
            "moved_m": float(np.linalg.norm(h - self.ref)),
            "from_start_m": float(np.linalg.norm(h - self.h0)),
            "hand_to_handle_m": float(np.linalg.norm(self.world.hand() - h)),
        }

    def update(self) -> bool:
        h = self.world.centre(self.handle)
        ok = bool(
            np.linalg.norm(h - self.ref) > 0.13
            and np.linalg.norm(self.world.hand() - h) > 0.04
        )
        if self.phase == "open":
            if self._held(ok):
                self.phase, self.hold, self.ref = "close", 0, h
            return False
        return self._held(
            ok
            and bool(np.linalg.norm(h - self.h0) < np.linalg.norm(self.ref - self.h0))
        )


class PlaceRule(Rule):
    """Lift > 0.1 m; then within 0.05 m horizontally of the target and 0.05 m
    of the initial height, hand > 0.05 m away, 60 steps.
    """

    text = (
        "the object's centre has been more than 0.10 m above where it started; after that it is within 0.05 m "
        "(horizontally) of the target's centre and within 0.05 m of its initial height, with the hand more than "
        "0.05 m from the object's centre (released), for 60 consecutive control steps (1 s)"
    )

    def start(self) -> None:
        self.obj, self.target = self.task["object"], self.task["target"]
        self.z0 = float(self.world.centre(self.obj)[2])
        self.phase = "pick"

    def values(self) -> dict:
        c, t = self.world.centre(self.obj), self.world.centre(self.target)
        return {
            "object": self.obj,
            "target": self.target,
            "phase": self.phase,
            "lift_m": float(c[2] - self.z0),
            "horizontal_distance_m": float(np.linalg.norm(c[:2] - t[:2])),
            "hand_to_object_m": float(np.linalg.norm(self.world.hand() - c)),
        }

    def update(self) -> bool:
        c = self.world.centre(self.obj)
        if self.phase == "pick":
            if c[2] > self.z0 + 0.1:
                self.phase = "place"
            return False
        t = self.world.centre(self.target)
        return self._held(
            bool(
                np.linalg.norm(c[:2] - t[:2]) < 0.05
                and abs(c[2] - self.z0) < 0.05
                and np.linalg.norm(self.world.hand() - c) > 0.05
            )
        )


class PourRule(Rule):
    """Lift > 0.12 m; then, only while within the pour distance of the target
    (horizontally): turned > 50 deg, back within 30 deg, then > 0.05 m above
    start for 84 steps (timer += 0.012).
    """

    text = (
        "the container's centre has been more than 0.12 m above where it started; then, counted only while its "
        "centre is within the pour distance of the target container's centre (horizontally), it has been turned "
        "more than 50 degrees, then brought back to within 30 degrees of its orientation before the turn, and then "
        "stays more than 0.05 m above where it started for 84 control steps (1.4 s)"
    )

    def start(self) -> None:
        self.obj, self.target = self.task["container"], self.task["target"]
        self.name = self.obj.split("/")[-1]
        self.z0 = float(self.world.centre(self.obj)[2])
        self.phase = "pick"
        self.q0: np.ndarray | None = None
        self.poured = False
        self.returned = False
        self.timer = 0.0

    def _quat(self) -> np.ndarray:
        """The container's live orientation as [x, y, z, w] (LabUtopia's
        ``get_transform_quat`` default order, which scipy's ``R.from_quat``
        takes; the world-state reader returns Genesis-native wxyz).
        """
        wxyz = np.asarray(self.world.quat(self.obj + "/mesh"), dtype=np.float64)
        return wxyz[[1, 2, 3, 0]]

    def _reach(self) -> float:
        return float(pour_threshold(self.name, self.world.size(self.obj)) + 0.05)

    @staticmethod
    def _angle_deg(q0: np.ndarray, q: np.ndarray) -> float:
        """Angle of q0^-1 * q in degrees; quats are [x, y, z, w] (scipy order),
        mirroring TaskUtils.check_rotation_angle exactly.
        """
        if np.dot(q0, q) < 0:
            q = -q
        x0, y0, z0, w0 = q0
        x1, y1, z1, w1 = q
        # conj(q0) * q
        w = w0 * w1 + x0 * x1 + y0 * y1 + z0 * z1
        x = w0 * x1 - x0 * w1 - y0 * z1 + z0 * y1
        y = w0 * y1 + x0 * z1 - y0 * w1 - z0 * x1
        z = w0 * z1 - x0 * y1 + y0 * x1 - z0 * w1
        n = math.sqrt(w * w + x * x + y * y + z * z) or 1.0
        return math.degrees(2.0 * math.acos(max(-1.0, min(1.0, w / n))))

    def values(self) -> dict:
        c, t, q = (
            self.world.centre(self.obj),
            self.world.centre(self.target),
            self._quat(),
        )
        q0 = q if self.q0 is None else self.q0
        return {
            "container": self.obj,
            "target": self.target,
            "phase": self.phase,
            "lift_m": float(c[2] - self.z0),
            "horizontal_distance_m": float(np.linalg.norm(c[:2] - t[:2])),
            "pour_distance_m": self._reach(),
            "turned_deg": self._angle_deg(q0, q),
            "poured": bool(self.poured),
            "returned": bool(self.returned),
            "timer": round(self.timer, 3),
        }

    def state(self) -> dict:
        return {
            "phase": self.phase,
            "poured": bool(self.poured),
            "returned": bool(self.returned),
            "timer": round(self.timer, 6),
            "q0": None if self.q0 is None else [float(v) for v in self.q0],
        }

    def update(self) -> bool:
        c = self.world.centre(self.obj)
        if self.phase == "pick":
            if c[2] > self.z0 + 0.12:
                self.phase = "pour"
            return False
        q = self._quat()
        if self.q0 is None:
            self.q0 = q
            return False
        if np.linalg.norm(c[:2] - self.world.centre(self.target)[:2]) > self._reach():
            return False
        if not self.poured:
            self.poured = bool(self._angle_deg(self.q0, q) > 50)
            return False
        if not self.returned:
            if not self._angle_deg(self.q0, q) > 30:
                self.returned, self.timer = True, 0.0
            return False
        if c[2] > self.z0 + 0.05:
            self.timer += 0.012
            return self.timer >= 1.0
        return False


class ShakeRule(Rule):
    """Only while >= 0.05 m above start: five >= 0.05 m horizontal moves from
    the count's anchor; then 60 steps within 0.01 m in x and y.
    """

    text = (
        "counted only while the beaker's centre is at least 0.05 m above where it started: five times in a row "
        "the centre moves 0.05 m or more (horizontally) from where it was when that count began; after the fifth, "
        "the centre stays within 0.01 m in x and in y over 60 control steps (1 s)"
    )

    def start(self) -> None:
        self.obj = self.task["beaker"]
        self.z0 = float(self.world.centre(self.obj)[2])
        self.count = 0
        self.anchor: np.ndarray | None = None
        self.window: list[np.ndarray] = []

    def values(self) -> dict:
        c = self.world.centre(self.obj)
        return {
            "beaker": self.obj,
            "lift_m": float(c[2] - self.z0),
            "moves_counted": int(self.count),
            "still_steps": len(self.window),
        }

    def state(self) -> dict:
        return {
            "count": int(self.count),
            "anchor": None if self.anchor is None else [float(v) for v in self.anchor],
            "window": len(self.window),
            "window_sum": float(np.sum(self.window)) if self.window else 0.0,
        }

    def update(self) -> bool:
        c = self.world.centre(self.obj)
        if c[2] - self.z0 < 0.05:
            return False
        xy = np.array(c[:2], dtype=np.float64)
        if self.count < 5:
            if self.anchor is None:
                self.anchor = xy
            elif np.linalg.norm(xy - self.anchor) >= 0.05:
                self.count += 1
                self.anchor = None
            return False
        self.window.append(xy)
        if len(self.window) >= HOLD_STEPS:
            arr = np.array(self.window)
            if np.all(arr.max(axis=0) - arr.min(axis=0) <= 0.01):
                return True
            self.window.pop(0)
        return False


class HeatLiquidRule(Rule):
    """Beaker above z=0.82; then on the plate (z<=0.86, within 0.05 in x/y);
    then, with the beaker there, the button pressed (below z=0.761).
    """

    text = (
        "the beaker's centre has been above z = 0.82 m; after that the beaker is on the heater's plate (its centre "
        "at or below z = 0.86 m and within 0.05 m in x and in y of the plate's centre); and, with the beaker "
        "there, the heater's button is pressed (the button below z = 0.761 m)"
    )

    def start(self) -> None:
        self.obj, self.plate, self.button = (
            self.task["beaker"],
            self.task["plate"],
            self.task["button"],
        )
        self.phase = "pick"

    def _on_plate(self, c) -> bool:
        p = self.world.origin(self.plate)
        return bool(
            c[2] <= 0.86 and abs(c[0] - p[0]) < 0.05 and abs(c[1] - p[1]) < 0.05
        )

    def values(self) -> dict:
        c, p = self.world.centre(self.obj), self.world.origin(self.plate)
        return {
            "beaker": self.obj,
            "plate": self.plate,
            "button": self.button,
            "phase": self.phase,
            "beaker_z_m": float(c[2]),
            "dx_m": float(c[0] - p[0]),
            "dy_m": float(c[1] - p[1]),
            "button_z_m": float(self.world.origin(self.button)[2]),
        }

    def update(self) -> bool:
        c = self.world.centre(self.obj)
        if self.phase == "pick":
            if c[2] > 0.82:
                self.phase = "place"
            return False
        if self.phase == "place":
            if self._on_plate(c):
                self.phase = "press"
            return False
        return bool(self._on_plate(c) and self.world.origin(self.button)[2] < 0.761)


RULES = {
    c.__name__: c
    for c in (
        PickRule,
        PressRule,
        OpenRule,
        OpenCloseRule,
        PlaceRule,
        PourRule,
        ShakeRule,
        HeatLiquidRule,
    )
}
