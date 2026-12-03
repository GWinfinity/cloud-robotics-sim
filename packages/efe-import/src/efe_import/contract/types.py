"""Shared contract constants and enums."""

from __future__ import annotations

SCHEMA = "efe.task/v1"
BUNDLE_SCHEMA = "efe.bundle/v1"
SUITE_SCHEMA = "efe.suite/v1"
GOLDEN_SCHEMA = "efe.golden/v1"

WORLD_STRATEGIES = ("freeze_mjcf", "dump_stack", "reconstruct", "tabletop", "unknown")
ARCHETYPES = ("predicate", "frozen_state", "controller")
JUDGE_MODES = ("dsl", "native", "vendor", "subprocess")
ROBOT_MODES = ("embedded", "external", "baked", "unknown")
FIDELITIES = ("spec", "structural", "frozen")
