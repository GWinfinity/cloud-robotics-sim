"""YAMLab episode judge: the staged success state machine (scalar).

Transcribes YAMLab's per-task ``update_stage_success`` (manager envs at
ARISE-Initiative/yamlab @ ec0455d) for the two EFE task families:

* ``put_pot_on_cooktop`` — stage 1 pick: pot lifted ``pick_lift_m`` above its
  resting height with BOTH grippers grasping, ``pick_steps`` consecutive
  control steps; stage 2 place: pot XY within ``place_xy_tol_m`` of the
  cooktop, Z within ``place_z_tol_m`` of the stacked height, upright within
  ``upright_tol_rad``, both grippers released, ``place_steps`` consecutive
  steps. Stage 2 only counts once stage 1 has latched.
* ``hang_mug_on_tree`` — stage 1 pick: mug lifted with the LEFT gripper;
  stage 2 handover: right grasping, mug still elevated, left released;
  stage 3 hang: mug XY within ``hang_xy_tol_m`` of the tree, above
  ``hang_min_z``, both released, Z stable within ``hang_z_stability_m`` of
  the first hang frame's anchor, ``hang_steps`` consecutive steps. Later
  stages only count once the previous stage has latched; stages latch.

The per-instance thresholds come from the frozen instance's
``success_params`` (embedded in the compiled task config's
``yamlab.judge`` block by the resolver).
"""

from __future__ import annotations

import math

import numpy as np

from .world_state import YamlabJudgeError, YamlabWorldState

SPEC_VERSION = 1


class YamlabJudge:
    """One task's staged-success judge (num_envs == 1)."""

    def __init__(self, spec: dict, world_state: YamlabWorldState):
        if int(spec.get("version", 0)) != SPEC_VERSION:
            raise YamlabJudgeError(
                f"judge spec version {spec.get('version')!r} != {SPEC_VERSION}"
            )
        self._task = str(spec.get("task") or "")
        if self._task not in ("put_pot_on_cooktop", "hang_mug_on_tree"):
            raise YamlabJudgeError(f"unsupported yamlab task {self._task!r}")
        self._stages = list(spec.get("stages") or [])
        self._params = dict(spec.get("success_params") or {})
        if not self._stages or not self._params:
            raise YamlabJudgeError("judge spec needs stages + success_params")
        self._world = world_state
        self.start_episode()

    def start_episode(self) -> None:
        """Clear every stage latch, counter and the hang anchor."""
        self._latched = {name: False for name in self._stages}
        self._counters = {name: 0 for name in self._stages}
        self._hang_anchor_z: float | None = None

    @property
    def stages(self) -> dict[str, bool]:
        """Current latch flags (upstream ``stages()``)."""
        return dict(self._latched)

    def evaluate(self) -> bool:
        """Advance the stage machine one control step; True when all latched."""
        if self._task == "put_pot_on_cooktop":
            self._step_pot()
        else:
            self._step_mug()
        return all(self._latched.values())

    # ------------------------------------------------------------------
    # shared pieces
    # ------------------------------------------------------------------

    def _grasping(self) -> tuple[bool, bool]:
        target = "pot" if self._task == "put_pot_on_cooktop" else "mug"
        return (
            self._world.is_grasping("left", target),
            self._world.is_grasping("right", target),
        )

    def _latch(self, stage: str, ok: bool, required: int) -> None:
        """Upstream consecutive-step counter + permanent latch."""
        if self._latched[stage]:
            return
        if ok:
            self._counters[stage] += 1
        else:
            self._counters[stage] = 0
        if self._counters[stage] >= required:
            self._latched[stage] = True

    # ------------------------------------------------------------------
    # put_pot_on_cooktop (manager update_stage_success)
    # ------------------------------------------------------------------

    def _step_pot(self) -> None:
        p = self._params
        pot_pos, pot_quat = self._world.get_pose("pot")
        cooktop_pos, _ = self._world.get_pose("cooktop")
        left, right = self._grasping()

        pick_ok = bool(
            (pot_pos[2] - float(p["pot_rest_z"])) > float(p["pick_lift_m"])
            and left
            and right
        )
        self._latch("pick", pick_ok, int(p["pick_steps"]))

        expected_z = (
            cooktop_pos[2]
            + float(p["cooktop_height"]) / 2.0
            + float(p["pot_height"]) / 2.0
        )
        w, x, y, z = (float(v) for v in pot_quat)
        z_axis_z = 1.0 - 2.0 * (x * x + y * y)
        orientation_error = math.acos(min(max(abs(z_axis_z), 0.0), 1.0))
        place_ok = bool(
            np.linalg.norm(pot_pos[:2] - cooktop_pos[:2]) < float(p["place_xy_tol_m"])
            and abs(pot_pos[2] - expected_z) < float(p["place_z_tol_m"])
            and orientation_error < float(p["upright_tol_rad"])
            and not left
            and not right
        )
        if self._latched["pick"]:
            self._latch("place", place_ok, int(p["place_steps"]))

    # ------------------------------------------------------------------
    # hang_mug_on_tree (manager update_stage_success)
    # ------------------------------------------------------------------

    def _step_mug(self) -> None:
        p = self._params
        mug_pos, _ = self._world.get_pose("mug")
        tree_pos, _ = self._world.get_pose("mug_tree")
        left, right = self._grasping()

        pick_ok = bool(
            (mug_pos[2] - float(p["mug_rest_z"])) > float(p["pick_lift_m"]) and left
        )
        self._latch("pick", pick_ok, int(p["pick_steps"]))

        if self._latched["pick"] and not self._latched["handover"]:
            handover_ok = bool(
                right
                and (mug_pos[2] - float(p["mug_rest_z"])) > float(p["handover_lift_m"])
                and not left
            )
            self._latch("handover", handover_ok, int(p["handover_steps"]))

        if self._latched["handover"] and not self._latched["hang"]:
            hang_ok = bool(
                np.linalg.norm(mug_pos[:2] - tree_pos[:2]) < float(p["hang_xy_tol_m"])
                and mug_pos[2] > float(p["hang_min_z"])
                and not left
                and not right
            )
            # Z-stability: anchor on the first frame of each hang attempt;
            # only the Z component is checked (XY drift from dangling ignored).
            if self._counters["hang"] == 0 and hang_ok:
                self._hang_anchor_z = float(mug_pos[2])
            stable = self._hang_anchor_z is not None and abs(
                float(mug_pos[2]) - self._hang_anchor_z
            ) < float(p["hang_z_stability_m"])
            increment = hang_ok and (self._counters["hang"] == 0 or stable)
            if increment:
                self._counters["hang"] += 1
            else:
                self._counters["hang"] = 0
                self._hang_anchor_z = None
            if self._counters["hang"] >= int(p["hang_steps"]):
                self._latched["hang"] = True
