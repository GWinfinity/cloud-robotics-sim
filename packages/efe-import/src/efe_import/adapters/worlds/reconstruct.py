"""Worlds reconstructed from mirrored assets and frozen instance facts."""

from __future__ import annotations

from .base import WorldExporter, WorldExportRequest


class ReconstructExporter(WorldExporter):
    strategy = "reconstruct"

    def _task_args(self, request: WorldExportRequest, task: str) -> list[str]:
        if request.suite == "ambench":
            family = task.removeprefix("ambench-").removesuffix("-fahexa-i00").replace("-", "_")
            return ["--family", family]
        return super()._task_args(request, task)
