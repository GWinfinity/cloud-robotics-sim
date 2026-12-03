"""Declarative suite policies.

A suite YAML declares *how* a task is imported, never task content.  The
compile knowledge base remains the fact source; these files make the world,
archetype, judge and robot choices explicit and reviewable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from ..contract.types import ARCHETYPES, FIDELITIES, JUDGE_MODES, ROBOT_MODES, SUITE_SCHEMA, WORLD_STRATEGIES

_DIR = Path(__file__).resolve().parent


class SuiteSpecError(ValueError):
    """The suite policy is missing or internally inconsistent."""


@dataclass(frozen=True)
class SuiteSpec:
    suite: str
    source_adapter: str
    resolver: str
    world_exporter: str
    world_strategy: str
    archetype: str
    judge_mode: str
    robot_mode: str
    fidelity: str = "spec"
    expected_tasks: int | None = None
    notes: str = ""
    overrides: dict[str, dict[str, Any]] = field(default_factory=dict)
    schema: str = SUITE_SCHEMA

    def validate(self) -> list[str]:
        errors: list[str] = []
        if self.schema != SUITE_SCHEMA:
            errors.append(f"unsupported suite schema {self.schema!r}")
        if not self.suite:
            errors.append("suite is required")
        if self.world_strategy not in WORLD_STRATEGIES:
            errors.append(f"unknown world strategy {self.world_strategy!r}")
        if self.archetype not in ARCHETYPES:
            errors.append(f"unknown archetype {self.archetype!r}")
        if self.judge_mode not in JUDGE_MODES:
            errors.append(f"unknown judge mode {self.judge_mode!r}")
        if self.robot_mode not in ROBOT_MODES:
            errors.append(f"unknown robot mode {self.robot_mode!r}")
        if self.fidelity not in FIDELITIES:
            errors.append(f"unknown fidelity {self.fidelity!r}")
        if not self.resolver or not self.world_exporter:
            errors.append("resolver and world_exporter are required")
        if self.expected_tasks is not None and self.expected_tasks < 0:
            errors.append("expected_tasks must be non-negative")
        return errors


def _load_one(path: Path) -> SuiteSpec:
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict):
        raise SuiteSpecError(f"{path}: suite policy must be a mapping")
    spec = SuiteSpec(**{key: value for key, value in payload.items() if key in SuiteSpec.__dataclass_fields__})
    if spec.suite != path.stem:
        raise SuiteSpecError(f"{path}: suite {spec.suite!r} does not match filename")
    errors = spec.validate()
    if errors:
        raise SuiteSpecError(f"{path}: " + "; ".join(errors))
    return spec


def suite_spec_paths() -> list[Path]:
    return sorted(_DIR.glob("*.yaml"), key=lambda path: path.name)


def load_suite_spec(suite: str) -> SuiteSpec:
    path = _DIR / f"{suite}.yaml"
    if not path.is_file():
        raise SuiteSpecError(f"suite policy not found: {path}")
    return _load_one(path)


def load_all_specs() -> dict[str, SuiteSpec]:
    specs = {path.stem: _load_one(path) for path in suite_spec_paths()}
    return dict(sorted(specs.items()))
