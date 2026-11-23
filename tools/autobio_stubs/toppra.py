"""Import-time stub for toppra (AutoBio's ``topp.py`` pulls it in for the
scripted experts, which EFE strips before serving).  Everything raises at
*use* time so an accidentally-exercised expert path fails loudly instead of
silently mis-solving."""

from __future__ import annotations


class _Unused:
    def __init__(self, *args, **kwargs):
        pass


class constraint:  # noqa: N801 - mirrors the toppra namespace
    class JointVelocityConstraint(_Unused):
        pass

    class JointAccelerationConstraint(_Unused):
        pass


class interpolator:  # noqa: N801
    class AbstractGeometricPath:
        duration = 0.0

        def eval(self, t):
            raise RuntimeError("toppra stub: expert trajectory paths are unavailable")


class SplineInterpolator(_Unused):
    pass


class algorithm:  # noqa: N801
    class TOPPRA(_Unused):
        def compute_trajectory(self, *args, **kwargs):
            raise RuntimeError("toppra stub: expert trajectory solving is unavailable")
