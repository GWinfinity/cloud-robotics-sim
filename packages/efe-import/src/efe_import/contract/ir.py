"""The simulator-neutral TaskIR record."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from .types import ARCHETYPES, FIDELITIES, JUDGE_MODES, ROBOT_MODES, SCHEMA, WORLD_STRATEGIES

if TYPE_CHECKING:
    from ..suites.spec import SuiteSpec

_CONTROLLER_TASKS = {
    "efe_pandadyn",
    "efe_robodojo",
    "efe_robolab",
    "efe_yamlab",
    "efe_robotwin2",
}
_VENDOR_JUDGES = {"robodojo_verdict"}


def _world_strategy(record: Mapping[str, Any]) -> str:
    if record.get("world_strategy") in WORLD_STRATEGIES:
        return str(record["world_strategy"])
    scene = str(record.get("scene") or "")
    if scene in {"efe_tabletop", "efe_static"}:
        return "tabletop"
    if scene == "efe_world":
        return "dump_stack"
    return "unknown"


def _archetype(record: Mapping[str, Any]) -> str:
    task_type = str(record.get("task_type") or "efe_static")
    if task_type in _CONTROLLER_TASKS:
        return "controller"
    if task_type == "efe_static" or record.get("scene") in {"efe_tabletop", "efe_static"}:
        return "predicate"
    return "frozen_state"


def _judge_mode(record: Mapping[str, Any]) -> str:
    success = record.get("success") or {}
    kind = str(success.get("type") or "unknown") if isinstance(success, Mapping) else "unknown"
    if kind in _VENDOR_JUDGES:
        return "vendor"
    if kind.endswith("_verdict"):
        return "native"
    if kind in {"efe_judge", "subprocess_judge"}:
        return "subprocess"
    return "dsl"


def _robot_mode(record: Mapping[str, Any], archetype: str) -> str:
    if archetype == "controller":
        return "baked"
    if record.get("world"):
        return "embedded"
    if record.get("scene") in {"efe_tabletop", "efe_static"}:
        return "external"
    return "unknown"


@dataclass
class TaskIR:
    """One imported task, independent of the consumer runtime."""

    id: str
    suite: str
    source: dict[str, Any] = field(default_factory=dict)
    fidelity: str = "spec"
    world: dict[str, Any] = field(default_factory=dict)
    robot: dict[str, Any] = field(default_factory=dict)
    task: dict[str, Any] = field(default_factory=dict)
    judge: dict[str, Any] = field(default_factory=dict)
    assets: list[dict[str, Any]] = field(default_factory=list)
    provenance: dict[str, Any] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)
    schema: str = SCHEMA

    @classmethod
    def from_legacy(
        cls,
        suite: str,
        name: str,
        record: Mapping[str, Any],
        source: Mapping[str, Any] | None = None,
        spec: SuiteSpec | None = None,
    ) -> TaskIR:
        """Convert an existing compile-KB record, optionally guided by a suite policy."""
        archetype = spec.archetype if spec else _archetype(record)
        fidelity = str((record.get("efe") or {}).get("fidelity") or (spec.fidelity if spec else "spec"))
        if fidelity not in FIDELITIES:
            fidelity = "spec"
        world_block = dict(record.get("world") or {})
        world = {
            "strategy": spec.world_strategy if spec else _world_strategy(record),
            "mjcf": world_block.get("mjcf_path"),
            "qpos": world_block.get("qpos_path"),
            "qvel": world_block.get("qvel_path"),
            "meta": world_block.get("meta_path"),
            "settle_steps": world_block.get("settle_steps", 0),
        }
        robot = {
            "mode": spec.robot_mode if spec else _robot_mode(record, archetype),
            "name": record.get("robot"),
            "kwargs": dict(record.get("robot_kwargs") or {}),
        }
        task = {
            "archetype": archetype,
            "type": record.get("task_type", "efe_static"),
            "scene": record.get("scene"),
            "horizon": int(record.get("max_episode_steps", 500)),
            "reset": dict(record.get("init_distribution") or {}),
            "event": record.get("event"),
        }
        judge = {
            "mode": spec.judge_mode if spec else _judge_mode(record),
            "spec": dict(record.get("success") or {}),
        }
        provenance = {
            "source": dict(source or {}),
            "family": record.get("family"),
            "goal": record.get("goal"),
            "notes": (record.get("efe") or {}).get("notes"),
            "legacy_task_type": record.get("task_type"),
            "suite_spec": spec.suite if spec else None,
        }
        return cls(
            id=f"{suite}/{name}",
            suite=suite,
            source=dict(source or {}),
            fidelity=fidelity,
            world=world,
            robot=robot,
            task=task,
            judge=judge,
            assets=list(record.get("assets_task_relevant") or []),
            provenance=provenance,
            extra={"legacy": dict(record)},
        )

    def validate(self) -> list[str]:
        errors: list[str] = []
        if self.schema != SCHEMA:
            errors.append(f"unsupported schema {self.schema!r}")
        if not self.id or not self.suite:
            errors.append("id and suite are required")
        if not self.id.startswith(f"{self.suite}/"):
            errors.append(f"id {self.id!r} must start with {self.suite!r}/")
        if self.fidelity not in FIDELITIES:
            errors.append(f"unknown fidelity {self.fidelity!r}")
        if self.world.get("strategy") not in WORLD_STRATEGIES:
            errors.append(f"unknown world strategy {self.world.get('strategy')!r}")
        if self.task.get("archetype") not in ARCHETYPES:
            errors.append(f"unknown archetype {self.task.get('archetype')!r}")
        if self.judge.get("mode") not in JUDGE_MODES:
            errors.append(f"unknown judge mode {self.judge.get('mode')!r}")
        if self.robot.get("mode") not in ROBOT_MODES:
            errors.append(f"unknown robot mode {self.robot.get('mode')!r}")
        if self.task.get("horizon", 0) <= 0:
            errors.append("task.horizon must be positive")
        return errors

    def schema_errors(self) -> list[str]:
        from .schema import load_task_schema
        from .validate import validate_schema

        return validate_schema(self.to_dict(), load_task_schema())

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "id": self.id,
            "suite": self.suite,
            "source": self.source,
            "fidelity": self.fidelity,
            "world": self.world,
            "robot": self.robot,
            "task": self.task,
            "judge": self.judge,
            "assets": self.assets,
            "provenance": self.provenance,
            "extra": self.extra,
        }
