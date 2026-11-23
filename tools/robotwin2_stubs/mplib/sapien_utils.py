"""mplib.sapien_utils inert stand-ins (planning world only; export never
plans, but RoboTwin constructs a planning world as a side effect)."""

from __future__ import annotations


class SapienPlanningWorld:
    def __init__(self, *args, **kwargs):
        self.scene = args[0] if args else None

    def __getattr__(self, name):
        def _noop(*args, **kwargs):
            return None

        return _noop


class SapienPlanner:
    def __init__(self, *args, **kwargs):
        pass

    def __getattr__(self, name):
        def _noop(*args, **kwargs):
            return None

        return _noop
