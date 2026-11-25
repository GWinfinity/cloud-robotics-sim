"""RoboDojo verdict bridge: serialized check plans + the runtime judge.

Compile time (``tools/robodojo_checks.py``) executes each upstream task's
``run_reward()`` verbatim against the frozen layout and serializes the
resulting ``RewardManager`` check/query lists into a judge spec (embedded in
the task YAML's ``robodojo`` block). Runtime (:class:`RobodojoJudge`) loads
that spec, replays it into a fresh vendored
:class:`~.vendor_reward_manager.RewardManager`, and evaluates it against the
live Genesis scene — the episode verdict is upstream's own ``get_reward()``
(stages all popped, no failure query over its allowed count), published as
``info['robodojo_verdict_pass']``.

Serialization is data-only: a check item is ``{"func", "args"}`` (a predicate
tuple) or ``{"list": [...]}`` (an and/or group — the vendored
``RewardManager.check_once`` implements the or/and alternation, so the nesting
is reconstructed, never interpreted). Callables cannot serialize; none of the
40 bridged tasks register one (generation fails loudly if that changes).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .shim import RobodojoJudgeError, ShimEnv, ShimLayoutManager, ShimRobotManager
from .vendor_func_parser import Func_Parser
from .vendor_reward_manager import RewardManager

SPEC_VERSION = 1


def serialize_check_item(item: Any) -> dict:
    """Predicate tuple / nested check list -> JSON-safe dict."""
    if isinstance(item, tuple):
        if (
            len(item) != 2
            or not isinstance(item[0], str)
            or not isinstance(item[1], dict)
        ):
            raise RobodojoJudgeError(f"not a predicate tuple: {item!r}")
        return {"func": item[0], "args": _json_safe(item[1])}
    if isinstance(item, list):
        return {"list": [serialize_check_item(sub) for sub in item]}
    raise RobodojoJudgeError(f"not a check item: {item!r}")


def deserialize_check_item(data: dict, func_parser: Any = None) -> Any:
    """Inverse of :func:`serialize_check_item` (tuples / lists for check_once).

    ``func_parser`` binds ``$func_parser_method`` markers (run_reward registers
    e.g. ``select_label_by_zmin`` as a runtime-resolved label); without it a
    marker is an error.
    """
    if "func" in data:
        return (data["func"], _bind_markers(dict(data.get("args") or {}), func_parser))
    if "list" in data:
        return [deserialize_check_item(sub, func_parser) for sub in data["list"]]
    raise RobodojoJudgeError(f"not a serialized check item: {data!r}")


#: Marker key for Func_Parser bound methods registered as check arguments
#: (``stack_bowls`` passes ``func_parser.select_label_by_zmin`` as ``label``;
#: the vendored ``_select_label`` calls it at evaluation time).
_FUNC_PARSER_METHOD = "$func_parser_method"


def _bind_markers(value: Any, func_parser: Any) -> Any:
    if isinstance(value, dict):
        if set(value) == {_FUNC_PARSER_METHOD}:
            if func_parser is None:
                raise RobodojoJudgeError(
                    f"{_FUNC_PARSER_METHOD} marker needs a func_parser to bind"
                )
            method = getattr(func_parser, value[_FUNC_PARSER_METHOD], None)
            if not callable(method):
                raise RobodojoJudgeError(
                    f"func_parser has no method {value[_FUNC_PARSER_METHOD]!r}"
                )
            return method
        return {k: _bind_markers(v, func_parser) for k, v in value.items()}
    if isinstance(value, list):
        return [_bind_markers(v, func_parser) for v in value]
    return value


def _json_safe(value: Any) -> Any:
    """Numpy scalars/arrays -> python natives; Func_Parser methods -> markers."""
    if callable(value):
        owner = getattr(value, "__self__", None)
        name = getattr(value, "__name__", None)
        if (
            owner is not None
            and isinstance(owner, Func_Parser)
            and isinstance(name, str)
        ):
            return {_FUNC_PARSER_METHOD: name}
        raise RobodojoJudgeError(f"callable check argument cannot serialize: {value!r}")
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return [_json_safe(v) for v in value.tolist()]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    raise RobodojoJudgeError(f"check argument not JSON-safe: {value!r}")


class RobodojoJudge:
    """One task's reward-manager episode judge (num_envs == 1).

    Built per episode at reset (after the frozen state is applied): the
    initial object poses and arm endposes captured by ``init_state`` are the
    baseline every relative predicate (``is_lift``/``is_moved``/
    ``all_robot_back_to_origin``/...) measures against, exactly as upstream's
    ``eval_env.reset`` does.
    """

    def __init__(
        self,
        spec: dict,
        layout_manager: ShimLayoutManager,
        robot_manager: ShimRobotManager,
    ):
        if int(spec.get("version", 0)) != SPEC_VERSION:
            raise RobodojoJudgeError(
                f"judge spec version {spec.get('version')!r} != {SPEC_VERSION}"
            )
        self._spec = spec
        self._rm = RewardManager(1)
        self._env = ShimEnv(layout_manager, robot_manager)
        self._rm.initialize(self._env)
        self._rm.reset()
        self._register()

    def _register(self) -> None:
        fp = self._rm.func_parser
        for stage in self._spec.get("stages") or []:
            self._rm.check([deserialize_check_item(item, fp) for item in stage])
        for query in self._spec.get("queries") or []:
            self._rm.query(
                [deserialize_check_item(item, fp) for item in query["checks"]],
                int(query["aim"]),
            )
        for trigger in self._spec.get("trigger_checks") or []:
            self._rm.trigger_check(
                [deserialize_check_item(item, fp) for item in trigger["condition"]],
                [deserialize_check_item(item, fp) for item in trigger["checks"]],
                trigger_mode=trigger["mode"],
            )
        for trigger in self._spec.get("trigger_queries") or []:
            self._rm.trigger_query(
                [deserialize_check_item(item, fp) for item in trigger["condition"]],
                [deserialize_check_item(item, fp) for item in trigger["checks"]],
                int(trigger["aim"]),
                trigger_mode=trigger["mode"],
            )

    def start_episode(self) -> None:
        """Capture the initial state baseline (upstream ``init_state``)."""
        self._rm.init_state()

    @property
    def env_failed(self) -> bool:
        """A failure query exceeded its allowed count (upstream env.success)."""
        return not bool(self._env.success[0])

    def step(self) -> bool:
        """Evaluate one action boundary; return the episode verdict.

        Mirrors upstream ``eval_env.is_episode_end``: ``reward_manager.step``
        then ``get_reward(final_check=False)``; success is reward > 1 - 1e-3
        (all stages popped, no query over/under its aim count, env not
        failed). ``final_check`` stays False — none of the 40 bridged tasks
        registers ``final_check`` lists.
        """
        self._rm.step()
        reward = self._rm.get_reward(final_check=False)
        return bool(reward[0] > 1 - 1e-3)
