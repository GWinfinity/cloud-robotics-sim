"""Pydantic models that make up the world-authoring data contract.

Everything that is stored, transmitted or hashed goes through these models (or
the :mod:`~cloud_robotics_sim.world_authoring.ast` tree built on top of them).
Two rules run through all of them:

* Every number that claims to come from an observation carries its source and,
  where the source demands it, the receipt that produced it.
* Every frame transform names both of its frames (``world_from_cam``); a bare
  ``pose`` or ``extrinsic`` is not accepted.

The unit of every expression field is declared once, as :class:`UnitOf`
metadata on the field, so there is no parallel table of units to keep in sync.
"""

from __future__ import annotations

import keyword
import math
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Annotated, Literal, Self

import numpy as np
from numpy.typing import ArrayLike
from pydantic import BaseModel, ConfigDict, Field, model_validator

from cloud_robotics_sim.world_authoring import transforms
from cloud_robotics_sim.world_authoring.errors import WorldAuthoringError
from cloud_robotics_sim.world_authoring.expr import (
    ANGLE,
    DIMENSIONLESS,
    LENGTH,
    MASS,
    PARAM_NAME_MAX_LENGTH,
    PARAM_NAME_PATTERN,
    RESERVED_NAMES,
    TIME,
    Dimension,
    Expr,
    ExprError,
    UnknownParameterError,
)
from cloud_robotics_sim.world_authoring.transforms import FloatArray

Finite = Annotated[float, Field(allow_inf_nan=False)]
NonNegative = Annotated[float, Field(ge=0, allow_inf_nan=False)]
Positive = Annotated[float, Field(gt=0, allow_inf_nan=False)]
ShortText = Annotated[str, Field(min_length=1, max_length=256)]
PositiveInt = Annotated[int, Field(ge=1, strict=True)]

_QUATERNION_TOLERANCE = 1e-6
_UNIT_DIGITS = 9


class ContractModel(BaseModel):
    """Base class for every world-authoring data model.

    Unknown fields are rejected and instances are frozen, so a model that
    exists has always passed its validators and cannot be edited past them.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, validate_default=True)


class Unit(StrEnum):
    """Physical unit of a parameter or of an expression field.

    Angle is tracked as its own dimension (see
    :class:`~cloud_robotics_sim.world_authoring.expr.Dimension`), which is what
    lets the unit checker reject ``length + angle`` while accepting
    ``length * sin(angle)``.
    """

    METER = "m"
    RAD = "rad"
    KG = "kg"
    SECOND = "s"
    DIMENSIONLESS = "dimensionless"

    @property
    def dimension(self) -> Dimension:
        """Dimension of this unit."""
        return _UNIT_DIMENSIONS[self]


_UNIT_DIMENSIONS: dict[Unit, Dimension] = {
    Unit.METER: LENGTH,
    Unit.RAD: ANGLE,
    Unit.KG: MASS,
    Unit.SECOND: TIME,
    Unit.DIMENSIONLESS: DIMENSIONLESS,
}


@dataclass(frozen=True)
class UnitOf:
    """Field metadata declaring the unit that an :class:`Expr` field must have."""

    unit: Unit


#: Expression fields with their unit. A vector field holds one expression per
#: component; all of them share the unit of the field.
Meters = Annotated[Expr, UnitOf(Unit.METER)]
Radians = Annotated[Expr, UnitOf(Unit.RAD)]
Unitless = Annotated[Expr, UnitOf(Unit.DIMENSIONLESS)]
ExprVec3 = tuple[Expr, Expr, Expr]
Vec3Meters = Annotated[ExprVec3, UnitOf(Unit.METER)]
Vec3Radians = Annotated[ExprVec3, UnitOf(Unit.RAD)]
Vec3Unitless = Annotated[ExprVec3, UnitOf(Unit.DIMENSIONLESS)]
PolygonMeters = Annotated[tuple[tuple[Expr, Expr], ...], UnitOf(Unit.METER)]

# Optional expression fields must keep ``None`` inside the ``Annotated``: with
# ``Annotated[Expr, Unit] | None`` the metadata belongs to the union member and
# pydantic drops it from the field, which would silently disable the unit check.
OptionalVec3Meters = Annotated[ExprVec3 | None, UnitOf(Unit.METER)]
OptionalUnitless = Annotated[Expr | None, UnitOf(Unit.DIMENSIONLESS)]


class JointType(StrEnum):
    """Kind of joint between a parent and a child part (URDF names).

    Limits are in radians for ``revolute`` and in metres for ``prismatic``;
    ``fixed`` joints have no limits, axis or actuator fields.
    """

    FIXED = "fixed"
    REVOLUTE = "revolute"
    PRISMATIC = "prismatic"


class ParamSource(StrEnum):
    """Where a parameter value comes from.

    ``measured`` and ``catalog`` values are frozen by default, ``fitted``
    values are open to optimization inside their bounds and ``assumed`` values
    are priors that are never fitted from pixels.
    """

    MEASURED = "measured"
    FITTED = "fitted"
    ASSUMED = "assumed"
    CATALOG = "catalog"


class MeasurementReceipt(ContractModel):
    """Record of one measurement-tool run that produced a parameter value.

    A ``measured`` parameter must embed one of these records and hold a constant
    equal to ``measured_value``. Schema validation checks structure and internal
    consistency, not authorship: an embedded receipt is self-contained JSON, so
    an agent-authored patch must never be allowed to supply ``source='measured'``
    or ``provenance_ref`` directly. Enforcing that belongs to the patch/workspace
    boundary together with a trusted receipt store keyed by ``receipt_id``.

    Attributes:
        kind: Always ``"measurement"``; selects the receipt type.
        receipt_id: Stable identifier of this receipt.
        observation_id: Observation (capture or view) the value was computed from.
        algorithm: Name of the measurement algorithm.
        algorithm_version: Version of the measurement algorithm.
        measured_value: Estimate produced by the measurement tool, in the
            parameter's unit.
        valid_points: Number of valid points that supported the estimate.
        mask_coverage: Fraction of the expected surface covered by the mask.
        residual: Robust residual of the estimate, in the unit of the parameter.
    """

    kind: Literal["measurement"] = "measurement"
    receipt_id: ShortText
    observation_id: ShortText
    algorithm: ShortText
    algorithm_version: ShortText
    measured_value: Finite
    valid_points: PositiveInt
    mask_coverage: Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)] | None = (
        None
    )
    residual: NonNegative


class FitReceipt(ContractModel):
    """Record of one optimizer run that fitted a parameter.

    Attributes:
        kind: Always ``"fit"``; selects the receipt type.
        receipt_id: Stable identifier of this receipt.
        optimizer: Name of the optimizer (for example ``"cem"``).
        optimizer_version: Version of the optimizer.
        initial_value: Value the optimizer started from.
        accepted_value: Value that was accepted after admission.
        loss_before: Per-view (or per-component) losses before the fit.
        loss_after: Losses after the fit, reported for the same keys.
        admission_report: Identifier of the native admission report that
            accepted the value.
    """

    kind: Literal["fit"] = "fit"
    receipt_id: ShortText
    optimizer: ShortText
    optimizer_version: ShortText
    initial_value: Finite
    accepted_value: Finite
    loss_before: Annotated[dict[str, NonNegative], Field(min_length=1)]
    loss_after: Annotated[dict[str, NonNegative], Field(min_length=1)]
    admission_report: ShortText

    @model_validator(mode="after")
    def _same_loss_keys(self) -> Self:
        if self.loss_after.keys() != self.loss_before.keys():
            raise ValueError(
                "loss_after must report the same loss components as loss_before, "
                f"got {sorted(self.loss_after)} vs {sorted(self.loss_before)}"
            )
        return self


class CatalogRef(ContractModel):
    """Reference to a manufacturer or catalog entry that backs a parameter.

    Attributes:
        kind: Always ``"catalog"``; selects the receipt type.
        catalog: Name of the catalog or datasheet.
        catalog_version: Version or date of the catalog.
        entry_id: Entry or model identifier inside the catalog.
        page: Page or section reference inside the catalog.
    """

    kind: Literal["catalog"] = "catalog"
    catalog: ShortText
    catalog_version: ShortText
    entry_id: ShortText | None = None
    page: ShortText | None = None

    @model_validator(mode="after")
    def _has_locator(self) -> Self:
        if self.entry_id is None and self.page is None:
            raise ValueError("a catalog reference needs an entry_id or a page")
        return self


Provenance = Annotated[
    MeasurementReceipt | FitReceipt | CatalogRef, Field(discriminator="kind")
]

_RECEIPT_TYPES: dict[ParamSource, type[BaseModel] | None] = {
    ParamSource.MEASURED: MeasurementReceipt,
    ParamSource.FITTED: FitReceipt,
    ParamSource.ASSUMED: None,
    ParamSource.CATALOG: CatalogRef,
}


class ParameterNameError(WorldAuthoringError):
    """A parameter name is not a valid identifier or is reserved."""


class ParameterValueError(WorldAuthoringError):
    """A parameter value violates its bounds or its declared unit."""


class ParameterCycleError(WorldAuthoringError):
    """Parameters are defined in terms of each other in a cycle."""


def check_parameter_name(name: str) -> None:
    """Check that ``name`` can be referenced from an expression.

    Raises:
        ParameterNameError: The name is not an ASCII identifier that starts
            with a letter, is too long, is a Python keyword or is a built-in
            function of the expression language.
    """
    if not PARAM_NAME_PATTERN.match(name) or len(name) > PARAM_NAME_MAX_LENGTH:
        raise ParameterNameError(
            f"invalid parameter name {name!r}: parameters must match "
            f"{PARAM_NAME_PATTERN.pattern} and be at most "
            f"{PARAM_NAME_MAX_LENGTH} characters"
        )
    if keyword.iskeyword(name):
        raise ParameterNameError(
            f"{name!r} is a Python keyword and cannot name a parameter"
        )
    if name in RESERVED_NAMES:
        raise ParameterNameError(
            f"{name!r} is a built-in function and cannot name a parameter"
        )


class ParamValue(ContractModel):
    """A named parameter: its value, unit, source and evidence.

    Attributes:
        value: The value as a constant, or as an expression over other
            parameters (a *derived* parameter such as ``door_w = cab_w - 2 * gap``).
            ``measured`` and ``fitted`` parameters must hold a constant equal to
            the value recorded in their receipt; only sources without an
            observation/fit value may use a derived expression.
        unit: Unit of ``value``. A derived expression must have this dimension.
        source: Where the value comes from. ``measured`` requires a
            :class:`MeasurementReceipt`, ``fitted`` a :class:`FitReceipt` and
            ``catalog`` a :class:`CatalogRef`; ``assumed`` must not carry one.
        bounds: Optional inclusive ``[low, high]`` bounds, in ``unit``.
        prior_sigma: Optional standard deviation of the prior, in ``unit``.
        provenance_ref: The receipt that backs ``source``, embedded so that its
            type and value consistency can be checked locally. Trusted-state
            validators accepting data from an untrusted producer must still
            verify the receipt itself against the store that issued it.
    """

    value: Expr
    unit: Unit
    source: ParamSource
    bounds: tuple[Finite, Finite] | None = None
    prior_sigma: Positive | None = None
    provenance_ref: Provenance | None = None

    @model_validator(mode="after")
    def _check_evidence(self) -> Self:
        expected = _RECEIPT_TYPES[self.source]
        receipt = self.provenance_ref
        if expected is None:
            if receipt is not None:
                raise ValueError(
                    "source='assumed' must not carry a provenance receipt, got "
                    f"{type(receipt).__name__}"
                )
        elif not isinstance(receipt, expected):
            found = "none" if receipt is None else type(receipt).__name__
            raise ValueError(
                f"source={self.source.value!r} requires a {expected.__name__} in "
                f"provenance_ref, got {found}"
            )
        constant_value: float | None = None
        if self.source in (ParamSource.MEASURED, ParamSource.FITTED):
            if not self.value.is_constant:
                raise ValueError(
                    f"source={self.source.value!r} requires a constant value "
                    f"backed by its receipt, got derived expression {str(self.value)!r}"
                )
            try:
                constant_value = self.value.evaluate({})
            except ExprError as exc:
                raise ValueError(f"constant value cannot be evaluated: {exc}") from exc
        receipt_value: float | None = None
        receipt_field = ""
        if self.source is ParamSource.MEASURED and isinstance(
            receipt, MeasurementReceipt
        ):
            receipt_value = receipt.measured_value
            receipt_field = "measured_value"
        elif self.source is ParamSource.FITTED and isinstance(receipt, FitReceipt):
            receipt_value = receipt.accepted_value
            receipt_field = "accepted_value"
        if receipt_value is not None and (
            constant_value is None
            or not math.isclose(
                constant_value, receipt_value, rel_tol=1e-9, abs_tol=1e-12
            )
        ):
            raise ValueError(
                f"{self.source.value} value {constant_value} does not match "
                f"receipt {receipt_field} {receipt_value}"
            )
        if self.bounds is not None:
            low, high = self.bounds
            if low > high:
                raise ValueError(
                    f"bounds must satisfy low <= high, got [{low}, {high}]"
                )
            if self.value.is_constant:
                value = (
                    constant_value
                    if constant_value is not None
                    else self.value.evaluate({})
                )
                if not low <= value <= high:
                    raise ValueError(
                        f"constant value {value} lies outside bounds [{low}, {high}]"
                    )
        return self


_VISITING = 1
_DONE = 2


def resolve_parameters(params: Mapping[str, ParamValue]) -> dict[str, float]:
    """Resolve every parameter of a table to a finite number.

    Parameters may be defined in terms of other parameters; they are resolved
    in dependency order.

    Args:
        params: Parameter table. Extra entries are ignored.

    Returns:
        Resolved value of every parameter, in table order.

    Raises:
        UnknownParameterError: A parameter references a name that is not in
            the table.
        ParameterCycleError: Parameters are defined in terms of each other in
            a cycle.
        ParameterValueError: A derived expression does not have its declared
            unit, or a resolved value lies outside its bounds.
    """
    dims = {name: param.unit.dimension for name, param in params.items()}
    values: dict[str, float] = {}
    state: dict[str, int] = {}
    for name in params:
        _resolve_one(name, params, dims, values, state)
    return values


def _resolve_one(
    root: str,
    params: Mapping[str, ParamValue],
    dims: Mapping[str, Dimension],
    values: dict[str, float],
    state: dict[str, int],
) -> None:
    """Depth-first resolution of ``root`` with an explicit stack."""
    stack: list[str] = [root]
    path: list[str] = []
    while stack:
        name = stack.pop()
        status = state.get(name)
        if status == _DONE:
            continue
        if status == _VISITING:
            state[name] = _DONE
            path.pop()
            _finalize(name, params, dims, values)
            continue
        if name not in params:
            raise UnknownParameterError(
                f"unknown parameter {name!r} referenced by parameter {path[-1]!r}"
            )
        state[name] = _VISITING
        path.append(name)
        stack.append(name)
        for dependency in reversed(sorted(params[name].value.param_names())):
            if state.get(dependency) == _VISITING:
                raise ParameterCycleError(
                    "parameter reference cycle: " + " -> ".join([*path, dependency])
                )
            if state.get(dependency) != _DONE:
                stack.append(dependency)


def _finalize(
    name: str,
    params: Mapping[str, ParamValue],
    dims: Mapping[str, Dimension],
    values: dict[str, float],
) -> None:
    """Resolve one parameter whose dependencies are already resolved."""
    param = params[name]
    try:
        param.value.check_dimension(param.unit.dimension, dims)
        value = param.value.evaluate(values)
    except ExprError as exc:
        raise ParameterValueError(f"parameter {name!r}: {exc}") from exc
    if param.bounds is not None and not param.bounds[0] <= value <= param.bounds[1]:
        raise ParameterValueError(
            f"parameter {name!r} resolves to {value}, outside bounds "
            f"{list(param.bounds)}"
        )
    values[name] = value


def validate_parameter_table(params: Mapping[str, ParamValue]) -> dict[str, float]:
    """Check every parameter name and resolve the table.

    Raises:
        ParameterNameError: A parameter name cannot be referenced.
        UnknownParameterError: A parameter references a name that is not in
            the table.
        ParameterCycleError: Parameters are defined in terms of each other in
            a cycle.
        ParameterValueError: A derived expression does not have its declared
            unit, or a resolved value lies outside its bounds.
    """
    for name in params:
        check_parameter_name(name)
    return resolve_parameters(params)


class RigidTransform(ContractModel):
    """A rigid pose stored as a translation and a unit quaternion.

    The field names carry the unit (``_m``) and the quaternion order
    (``_wxyz``). A transform maps one frame to another; the two frames are
    named by the field that holds it (``world_from_cam``, ``root_from_part``,
    ...), never by a bare ``pose`` or ``extrinsic``.

    Attributes:
        xyz_m: Position of the source-frame origin in the target frame, in metres.
        quat_wxyz: Rotation from the source frame to the target frame as
            ``(w, x, y, z)``. Must be unit length.
    """

    xyz_m: tuple[Finite, Finite, Finite]
    quat_wxyz: tuple[Finite, Finite, Finite, Finite]

    @model_validator(mode="after")
    def _unit_quaternion(self) -> Self:
        quaternion = np.asarray(self.quat_wxyz, dtype=np.float64)
        norm = math.sqrt(float(np.sum(quaternion * quaternion)))
        if norm == 0.0 or abs(norm - 1.0) > _QUATERNION_TOLERANCE:
            raise ValueError(
                f"quaternion {list(self.quat_wxyz)} must be unit length "
                f"(norm {norm:.{_UNIT_DIGITS}g})"
            )
        object.__setattr__(
            self,
            "quat_wxyz",
            tuple(float(component / norm) for component in quaternion),
        )
        return self

    @classmethod
    def identity(cls) -> RigidTransform:
        """Return the identity transform."""
        return cls(xyz_m=(0.0, 0.0, 0.0), quat_wxyz=(1.0, 0.0, 0.0, 0.0))

    @classmethod
    def from_matrix(cls, transform: ArrayLike) -> RigidTransform:
        """Build a transform from a 4x4 rigid matrix.

        Raises:
            transforms.TransformError: The matrix is not a rigid transform.
        """
        matrix = transforms.check_rigid(transform)
        return cls(
            xyz_m=(float(matrix[0, 3]), float(matrix[1, 3]), float(matrix[2, 3])),
            quat_wxyz=transforms.matrix_to_quat_wxyz(matrix[:3, :3]),
        )

    def matrix(self) -> FloatArray:
        """Return the transform as a 4x4 matrix."""
        return transforms.make_transform(
            transforms.quat_wxyz_to_matrix(self.quat_wxyz), self.xyz_m
        )

    def inverse(self) -> RigidTransform:
        """Return the transform of the opposite direction."""
        return RigidTransform.from_matrix(transforms.invert_transform(self.matrix()))


class CameraGeometryError(WorldAuthoringError):
    """Points cannot be projected or unprojected with a pinhole camera."""


class CameraCalibration(ContractModel):
    """Pinhole camera with intrinsics and its pose in the world frame.

    Optical convention: ``+z`` looks forward, ``+x`` points right and ``+y``
    points down in the image; a pixel is ``(u, v)`` with ``(0, 0)`` at the top
    left corner and depth is measured along the optical axis. ``world_from_cam``
    maps camera-optical coordinates to world coordinates and is named for its
    direction on purpose: an extrinsic of the opposite direction must be
    inverted before it is stored here.

    Attributes:
        width: Image width in pixels.
        height: Image height in pixels.
        K: Intrinsic matrix ``[[fx, skew, cx], [0, fy, cy], [0, 0, 1]]`` in pixels.
        world_from_cam: Camera-to-world rigid transform.
    """

    width: Annotated[int, Field(ge=1, le=65535, strict=True)]
    height: Annotated[int, Field(ge=1, le=65535, strict=True)]
    K: tuple[
        tuple[Finite, Finite, Finite],
        tuple[Finite, Finite, Finite],
        tuple[Finite, Finite, Finite],
    ]
    world_from_cam: RigidTransform

    @model_validator(mode="after")
    def _pinhole_intrinsics(self) -> Self:
        fx, skew, cx = self.K[0]
        fy = self.K[1][1]
        if self.K[1][0] != 0.0 or tuple(self.K[2]) != (0.0, 0.0, 1.0):
            raise ValueError(
                f"K must be upper-triangular with last row [0, 0, 1], got {self.K}"
            )
        if fx <= 0.0 or fy <= 0.0:
            raise ValueError(f"focal lengths must be positive, got fx={fx}, fy={fy}")
        return self

    def intrinsics(self) -> FloatArray:
        """Return the intrinsic matrix as a 3x3 float64 array."""
        return np.asarray(self.K, dtype=np.float64)

    @property
    def cam_from_world(self) -> RigidTransform:
        """The world-to-camera transform, the inverse of ``world_from_cam``."""
        return self.world_from_cam.inverse()

    def project_points(self, points_world: ArrayLike) -> tuple[FloatArray, FloatArray]:
        """Project world points into pixels.

        Args:
            points_world: ``(n, 3)`` points in the world frame, in metres.

        Returns:
            ``(pixels, depth)``: ``(n, 2)`` pixel coordinates ``(u, v)`` and the
            ``(n,)`` depth of each point along the optical axis, in metres.

        Raises:
            CameraGeometryError: The input is not ``(n, 3)`` or a point lies on
                or behind the image plane.
        """
        points = self._points(points_world, "points_world")
        fx, skew, cx = self.K[0]
        fy, cy = self.K[1][1], self.K[1][2]
        camera = transforms.apply_affine(self.cam_from_world.matrix(), points)
        depth = camera[:, 2]
        if np.any(depth <= 0.0):
            raise CameraGeometryError(
                "a point lies on or behind the image plane (z <= 0)"
            )
        pixels = np.stack(
            [
                fx * camera[:, 0] / depth + skew * camera[:, 1] / depth + cx,
                fy * camera[:, 1] / depth + cy,
            ],
            axis=1,
        )
        return pixels, depth.copy()

    def unproject_pixels(self, pixels: ArrayLike, depth_m: ArrayLike) -> FloatArray:
        """Lift pixels with a known depth back into the world frame.

        Args:
            pixels: ``(n, 2)`` pixel coordinates ``(u, v)``.
            depth_m: ``(n,)`` depth of each pixel along the optical axis, in metres.

        Returns:
            ``(n, 3)`` points in the world frame, in metres.

        Raises:
            CameraGeometryError: Shapes do not match, a pixel is not finite or
                a depth is not positive and finite.
        """
        uv = np.asarray(pixels, dtype=np.float64)
        depth = np.asarray(depth_m, dtype=np.float64)
        if uv.ndim != 2 or uv.shape[1] != 2:
            raise CameraGeometryError(f"pixels must have shape (n, 2), got {uv.shape}")
        if depth.shape != (uv.shape[0],):
            raise CameraGeometryError(
                f"depth must have shape ({uv.shape[0]},), got {depth.shape}"
            )
        if not np.all(np.isfinite(uv)):
            raise CameraGeometryError("pixels must be finite")
        if not np.all(np.isfinite(depth)) or np.any(depth <= 0.0):
            raise CameraGeometryError("depth must be finite and positive")
        fx, skew, cx = self.K[0]
        fy, cy = self.K[1][1], self.K[1][2]
        y = (uv[:, 1] - cy) / fy
        x = (uv[:, 0] - cx - skew * y) / fx
        camera = np.stack([x, y, np.ones_like(x)], axis=1) * depth[:, None]
        return transforms.apply_affine(self.world_from_cam.matrix(), camera)

    @staticmethod
    def _points(points_world: ArrayLike, what: str) -> FloatArray:
        """Validate an ``(n, 3)`` point array."""
        points = np.asarray(points_world, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 3:
            raise CameraGeometryError(
                f"{what} must have shape (n, 3), got {points.shape}"
            )
        if not np.all(np.isfinite(points)):
            raise CameraGeometryError(f"{what} must be finite")
        return points
