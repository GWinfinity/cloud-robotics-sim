"""Worlds frozen directly from an upstream MJCF."""

from __future__ import annotations

from .base import WorldExporter


class FreezeMjcfExporter(WorldExporter):
    strategy = "freeze_mjcf"
