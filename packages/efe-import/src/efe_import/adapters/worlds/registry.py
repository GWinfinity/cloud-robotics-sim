"""Dispatch a suite to one of the four WorldExporter subclasses."""

from __future__ import annotations

from ...suites import SuiteSpec, load_suite_spec
from .base import WorldCommand, WorldExporter, WorldExportRequest
from .dump_stack import DumpStackExporter
from .freeze_mjcf import FreezeMjcfExporter
from .reconstruct import ReconstructExporter
from .tabletop import TabletopExporter

_BY_STRATEGY: dict[str, type[WorldExporter]] = {
    "tabletop": TabletopExporter,
    "freeze_mjcf": FreezeMjcfExporter,
    "dump_stack": DumpStackExporter,
    "reconstruct": ReconstructExporter,
}


def exporter_for(spec: SuiteSpec) -> WorldExporter:
    try:
        return _BY_STRATEGY[spec.world_strategy]()
    except KeyError as exc:
        raise ValueError(f"no world exporter for strategy {spec.world_strategy!r}") from exc


def exporter_for_suite(suite: str) -> WorldExporter:
    return exporter_for(load_suite_spec(suite))


__all__ = [
    "DumpStackExporter",
    "FreezeMjcfExporter",
    "ReconstructExporter",
    "TabletopExporter",
    "WorldCommand",
    "WorldExportRequest",
    "WorldExporter",
    "exporter_for",
    "exporter_for_suite",
]
