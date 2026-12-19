"""Exception base class shared by the world-authoring contract package."""

from __future__ import annotations


class WorldAuthoringError(Exception):
    """Base class for every error raised by :mod:`cloud_robotics_sim.world_authoring`.

    Subclasses live next to the module that raises them (``expr``, ``transforms``,
    ``schema``, ``ast``, ``geometry``) so that callers can catch a single base
    class at tool boundaries such as MCP envelopes.
    """
