"""Import-time stub for mplib (Linux motion-planning lib, not needed for
scene build / frozen-state export; planning oracle paths raise clearly)."""

from . import planner

__all__ = ["planner"]
