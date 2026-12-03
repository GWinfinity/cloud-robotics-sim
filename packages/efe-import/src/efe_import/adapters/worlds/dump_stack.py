"""Worlds captured at an upstream simulator boundary."""

from __future__ import annotations

from .base import WorldExporter, WorldExportRequest


class DumpStackExporter(WorldExporter):
    strategy = "dump_stack"

    def _suite_args(self, request: WorldExportRequest) -> list[str]:
        if request.suite.startswith("robocasa"):
            return ["--suite", request.suite]
        return []
