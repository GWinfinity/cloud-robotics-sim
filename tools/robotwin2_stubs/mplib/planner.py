"""mplib.planner stand-in: planning is not part of scene export."""

from __future__ import annotations


class MplibPlanner:
    def __init__(self, *args, **kwargs):
        raise RuntimeError(
            "mplib is a Linux motion-planning library and is not available "
            "on the Windows export host; planning oracles are out of scope "
            "for world export (scene build / replay do not need it)"
        )
