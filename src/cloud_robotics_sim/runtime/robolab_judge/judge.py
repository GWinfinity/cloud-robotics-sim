"""RoboLab episode judge: the task's success DoneTerm over the live world.

One judge per episode (built at reset after the frozen state is applied).
The spec is the serialized success termination term extracted from the
upstream task class — ``{"func": "object_in_container", "params": {...}}``
(``robolab/core/task/conditionals.py``) — carried by the compiled task
config's ``robolab.judge`` block.
"""

from __future__ import annotations

from .predicates import dispatch
from .world_state import RobolabJudgeError, RobolabWorldState

SPEC_VERSION = 1


class RobolabJudge:
    """One task's success-predicate judge (num_envs == 1)."""

    def __init__(self, spec: dict, world_state: RobolabWorldState):
        if int(spec.get("version", 0)) != SPEC_VERSION:
            raise RobolabJudgeError(
                f"judge spec version {spec.get('version')!r} != {SPEC_VERSION}"
            )
        func = spec.get("func")
        if not func:
            raise RobolabJudgeError("judge spec has no func")
        self._func = str(func)
        self._params = dict(spec.get("params") or {})
        self._world = world_state

    def start_episode(self) -> None:
        """Reset predicate latches and the episode step counter."""
        self._world.reset_episode()

    def evaluate(self) -> bool:
        """Judge the current state; advances the episode step counter."""
        result = dispatch(self._world, self._func, self._params)
        self._world.advance_step()
        return result
