"""No world artifact is needed for tabletop tasks."""

from __future__ import annotations

from .base import WorldCommand, WorldExporter, WorldExportRequest


class TabletopExporter(WorldExporter):
    strategy = "tabletop"

    def plan(self, request: WorldExportRequest) -> list[WorldCommand]:
        return []
