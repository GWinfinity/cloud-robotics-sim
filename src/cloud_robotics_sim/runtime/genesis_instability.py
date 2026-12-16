"""Genesis-side reproduction of the ``rfo`` divergence predicates.

``rfo.world`` ends an Olympics attempt when MuJoCo reports ``mjWARN_BADQACC``,
when ``qpos`` stops being finite, or when the robot base moves faster than
``MAX_SPEED`` (150 m/s).  Genesis keeps no ``mjData`` diagnostics, so
:class:`GenesisInstabilityMonitor` samples the same quantities from a built
``RigidEntity`` and restates the three predicates.

The scalar predicates in :func:`check_arrays` are numpy-only so they can be
tested without a Genesis session; the monitor is the part that talks to the
engine.  Run it right after ``scene.step()``: ``get_dofs_acc`` returns the
acceleration of the step that was just integrated.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

#: ``mjMAXVAL`` from ``mjtype.h``: MuJoCo treats ``|x|`` above this as bad.
MUJOCO_MAXVAL = 1e10

#: ``rfo.world.MAX_SPEED``: a robot or prop faster than this has diverged.
RFO_MAX_SPEED = 150.0

#: The rfo exporter names the robot's free joint this way in every venue MJCF.
RFO_BASE_JOINT_NAME = "floating_base_joint"

Reason = Literal["bad_qacc", "nonfinite_qpos", "linear_speed"]


@dataclass(frozen=True)
class Instability:
    """Outcome of one divergence check.

    ``reason`` is ``None`` when the state is healthy.  ``index`` and ``value``
    identify the offending element: a dof index for ``bad_qacc`` and
    ``linear_speed``, a qpos address for ``nonfinite_qpos``.
    """

    reason: Reason | None = None
    index: int | None = None
    value: float | None = None

    @property
    def unstable(self) -> bool:
        """Whether any divergence predicate fired."""
        return self.reason is not None


def _to_numpy(value: Any, *, name: str) -> np.ndarray:
    """Convert a Genesis torch tensor or array to a flat float64 vector."""
    detach = getattr(value, "detach", None)
    if callable(detach):
        value = detach()
    cpu = getattr(value, "cpu", None)
    if callable(cpu):
        value = cpu()
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim > 1:
        if arr.shape[0] != 1:
            raise ValueError(
                f"{name} is batched over {arr.shape[0]} environments; expected one"
            )
        arr = arr[0]
    return arr.reshape(-1)


def _unwrap(entity: Any) -> Any:
    """Return the Genesis entity behind a project backend wrapper, if any."""
    return getattr(entity, "gs_entity", entity)


def bad_index(values: Any, *, limit: float = MUJOCO_MAXVAL) -> int | None:
    """Return the first index of a bad number, or ``None``.

    Mirrors ``mju_isBad``: NaN, or ``|x| > limit`` (strictly greater, so
    ``limit`` itself is accepted).  Both infinities are caught by the bound.
    """
    arr = _to_numpy(values, name="values")
    bad = np.isnan(arr) | (np.abs(arr) > limit)
    hits = np.flatnonzero(bad)
    return int(hits[0]) if hits.size else None


def first_nonfinite(values: Any) -> int | None:
    """Return the first index of a NaN or infinity, or ``None``."""
    arr = _to_numpy(values, name="values")
    hits = np.flatnonzero(~np.isfinite(arr))
    return int(hits[0]) if hits.size else None


def check_arrays(
    *,
    qacc: Any = None,
    qpos: Any = None,
    qvel: Any = None,
    lin_dofs: Any = None,
    max_speed: float = RFO_MAX_SPEED,
    limit: float = MUJOCO_MAXVAL,
) -> Instability:
    """Run the three ``rfo.world`` divergence predicates in its order.

    The predicates are ``mjWARN_BADQACC`` (bad acceleration values), a
    non-finite ``qpos``, and a linear speed above ``max_speed``.  ``qpos``
    deliberately uses finiteness rather than ``limit``: that is what the
    referee checks, while MuJoCo's own ``mj_checkPos`` uses ``mju_isBad``.

    ``qvel`` is only consulted when ``lin_dofs`` is given; pass the free-joint
    translational dofs to reproduce ``d.qvel[world._lin_dofs]``.
    """
    if qacc is not None:
        index = bad_index(qacc, limit=limit)
        if index is not None:
            value = _to_numpy(qacc, name="qacc")[index]
            return Instability("bad_qacc", index, float(value))

    if qpos is not None:
        index = first_nonfinite(qpos)
        if index is not None:
            value = _to_numpy(qpos, name="qpos")[index]
            return Instability("nonfinite_qpos", index, float(value))

    if qvel is not None and lin_dofs is not None:
        velocity = _to_numpy(qvel, name="qvel")
        dofs = np.asarray(lin_dofs, dtype=np.int64).reshape(-1)
        if dofs.size:
            if dofs.min() < 0 or dofs.max() >= velocity.size:
                raise ValueError(
                    f"lin_dofs {dofs.tolist()} out of range for {velocity.size} dofs"
                )
            speeds = np.abs(velocity[dofs])
            worst = int(np.argmax(speeds))
            if float(speeds[worst]) > max_speed:
                index = int(dofs[worst])
                return Instability("linear_speed", index, float(velocity[index]))

    return Instability()


def free_lin_dofs(entity: Any, *, joint_name: str = RFO_BASE_JOINT_NAME) -> list[int]:
    """Return the entity-local dofs of a floating base's linear motion.

    Genesis orders free-joint dofs linear-first, matching MuJoCo's ``qvel``
    layout, so the first three of the joint's dofs are the ones ``rfo`` reads.
    Falls back to the first free joint when the expected name is absent.
    """
    entity = _unwrap(entity)
    joint = next((j for j in entity.joints if j.name == joint_name), None)
    if joint is None:
        import genesis as gs  # noqa: PLC0415 -- only needed on the fallback path

        joint = next((j for j in entity.joints if j.type == gs.JOINT_TYPE.FREE), None)
    if joint is None:
        raise ValueError(
            f"no {joint_name!r} joint and no free joint on the entity "
            f"({[j.name for j in entity.joints]})"
        )
    dofs = [int(i) for i in joint.dofs_idx_local]
    if len(dofs) < 3:
        raise ValueError(
            f"joint {joint.name!r} has {len(dofs)} dofs; expected a free joint"
        )
    return dofs[:3]


class GenesisInstabilityMonitor:
    """Sample a built Genesis entity and latch the first divergence.

    ``rfo`` ends the attempt the first time a predicate fires and keeps it
    voided; it only remembers a boolean.  Keeping the first
    :class:`Instability` preserves the diagnostic reason for logging.
    """

    def __init__(
        self,
        entity: Any,
        *,
        lin_dofs: Any = None,
        joint_name: str = RFO_BASE_JOINT_NAME,
        max_speed: float = RFO_MAX_SPEED,
        limit: float = MUJOCO_MAXVAL,
    ) -> None:
        """Bind the monitor to one entity; one instance serves one episode."""
        self.entity = _unwrap(entity)
        self.lin_dofs = (
            free_lin_dofs(self.entity, joint_name=joint_name)
            if lin_dofs is None
            else [int(i) for i in np.asarray(lin_dofs).reshape(-1)]
        )
        self.max_speed = max_speed
        self.limit = limit
        self._verdict = Instability()

    @property
    def verdict(self) -> Instability:
        """The first divergence seen this episode, or a healthy verdict."""
        return self._verdict

    @property
    def unstable(self) -> bool:
        """Whether the episode has been voided by a divergence."""
        return self._verdict.unstable

    def reset(self) -> None:
        """Clear the latch at the start of an episode."""
        self._verdict = Instability()

    def check(self) -> Instability:
        """Sample the entity after a step and evaluate the predicates."""
        if self._verdict.unstable:
            return self._verdict
        acc = self.entity.get_dofs_acc()
        verdict = check_arrays(
            qacc=None if acc is None else _to_numpy(acc, name="qacc"),
            qpos=_to_numpy(self.entity.get_qpos(), name="qpos"),
            qvel=_to_numpy(self.entity.get_dofs_velocity(), name="qvel"),
            lin_dofs=self.lin_dofs,
            max_speed=self.max_speed,
            limit=self.limit,
        )
        if verdict.unstable:
            self._verdict = verdict
        return verdict
