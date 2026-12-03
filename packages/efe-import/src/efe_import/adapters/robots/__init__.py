"""Robot-mode adapter boundary."""

from __future__ import annotations

from dataclasses import dataclass

from ...suites import SuiteSpec


@dataclass(frozen=True)
class RobotAdapter:
    mode: str
    description: str


_ADAPTERS = {
    "embedded": RobotAdapter("embedded", "robot is part of the frozen world"),
    "external": RobotAdapter("external", "robot is loaded by the consumer runtime"),
    "baked": RobotAdapter("baked", "robot and controller are baked into the port"),
    "unknown": RobotAdapter("unknown", "unclassified robot source"),
}


def robot_for(spec: SuiteSpec) -> RobotAdapter:
    return _ADAPTERS[spec.robot_mode]
