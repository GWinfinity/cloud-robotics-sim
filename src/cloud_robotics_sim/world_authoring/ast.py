"""``ProgramAST``: the serializable, statically checkable geometry program.

A ``ProgramAST`` is the single source of truth for an articulated asset: named
parameters with provenance (:mod:`~cloud_robotics_sim.world_authoring.schema`),
parts built from parameterized primitives, and joints that connect the parts
into one single-root kinematic tree. Geometry is data that is checked before
it is built; it is never Python source that an agent could execute.

Node types (the ``kind`` discriminator selects the class)::

    geometry    := Box | Cylinder | Sphere | ExtrudedPolygon | ConvexPart
                 | Transform(geometry, translate?, rotation?, scale?)
                 | UnionParts(children)
    rotation    := AxisAngleRotation(axis, angle) | RpyRotation(rpy)
    Part        := part_id, visual[], collision[], material_ref?, density_kg_m3?
    Joint       := joint_id, parent, child, joint_type, origin_xyz, origin_rpy,
                   axis, lower?, upper?, q0?, effort?, velocity?, damping?,
                   stiffness?
    ProgramAST  := schema_version, params{name: ParamValue}, parts[], joints[]

A ``ProgramAST`` instance is always valid. Constructing one checks parameter
resolution, the physical unit of every expression field, the tree topology and
every numeric constraint at the declared parameter values.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Annotated, Literal, Self

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, Field, model_validator

from cloud_robotics_sim.world_authoring.errors import WorldAuthoringError
from cloud_robotics_sim.world_authoring.expr import (
    Dimension,
    Expr,
    ExprError,
)
from cloud_robotics_sim.world_authoring.schema import (
    ContractModel,
    JointType,
    Meters,
    NonNegative,
    OptionalUnitless,
    OptionalVec3Meters,
    ParamValue,
    PolygonMeters,
    Positive,
    Radians,
    ShortText,
    Unit,
    UnitOf,
    Vec3Meters,
    Vec3Radians,
    Vec3Unitless,
    validate_parameter_table,
)

NodeId = Annotated[
    str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$", min_length=1, max_length=64)
]
Segments = Annotated[int, Field(ge=3, le=128, strict=True)]
ConvexMeshRef = Annotated[str, Field(pattern=r"^sha256:[0-9a-f]{64}$")]

_AXIS_TOLERANCE = 1e-6
_EDGE_TOLERANCE = 1e-9
_TURN_TOLERANCE = 1e-6
_MOTION_FIELDS = ("lower", "upper", "q0", "effort", "velocity", "damping", "stiffness")
_ZERO: tuple[Expr, Expr, Expr] = (Expr(0), Expr(0), Expr(0))
_DEFAULT_AXIS: tuple[Expr, Expr, Expr] = (Expr(0), Expr(0), Expr(1))


def _is_default_axis(axis: tuple[Expr, Expr, Expr]) -> bool:
    """Whether ``axis`` is the default ``(0, 0, 1)``, however its numbers are written.

    ``0`` and ``0.0`` name the same axis but are not the same text, so the
    axis is compared by value. An axis that depends on a parameter is not the
    default.
    """
    try:
        return [float(value.evaluate({})) for value in axis] == [0.0, 0.0, 1.0]
    except ExprError:
        return False


class ResolvedValueError(WorldAuthoringError):
    """A numeric constraint fails for a concrete parameter assignment."""


class Axis(StrEnum):
    """Principal rotation axis of an :class:`AxisAngleRotation`."""

    X = "x"
    Y = "y"
    Z = "z"


class Box(ContractModel):
    """Axis-aligned box centred on its local origin.

    Attributes:
        size: Full extents ``(x, y, z)`` in metres; each component must stay
            positive for every parameter assignment.
    """

    kind: Literal["box"] = "box"
    size: Vec3Meters


class Cylinder(ContractModel):
    """Cylinder centred on its local origin with its axis along ``+z``.

    Attributes:
        radius: Radius in metres.
        height: Full height in metres.
        segments: Number of azimuthal segments (3 to 128).
    """

    kind: Literal["cylinder"] = "cylinder"
    radius: Meters
    height: Meters
    segments: Segments


class Sphere(ContractModel):
    """UV sphere centred on its local origin.

    Attributes:
        radius: Radius in metres.
        segments: Number of azimuthal segments (3 to 128). The sphere has
            ``max(2, segments // 2)`` latitude bands.
    """

    kind: Literal["sphere"] = "sphere"
    radius: Meters
    segments: Segments


class ExtrudedPolygon(ContractModel):
    """Strictly convex 2D polygon in the local ``xy`` plane, extruded along ``z``.

    The prism is centred on ``z = 0`` (it spans ``±depth / 2``). The polygon may
    be given in either winding; it is built in counter-clockwise order.

    Attributes:
        points_2d: 3 to 64 polygon vertices ``(x, y)`` in metres. The polygon
            must be strictly convex for every parameter assignment.
        depth: Extrusion thickness in metres.
    """

    kind: Literal["extruded_polygon"] = "extruded_polygon"
    points_2d: PolygonMeters = Field(min_length=3, max_length=64)
    depth: Meters


class ConvexPart(ContractModel):
    """Reference to a stored convex hull mesh.

    The AST never embeds mesh data: the hull is looked up by content hash when
    geometry is built, and it is placed by wrapping it in a :class:`Transform`.

    Attributes:
        mesh_ref: Content hash of the mesh, written as ``sha256:`` followed by
            64 hexadecimal digits.
    """

    kind: Literal["convex_part"] = "convex_part"
    mesh_ref: ConvexMeshRef


class AxisAngleRotation(ContractModel):
    """Rotation about one principal axis of the local frame.

    Attributes:
        axis: Principal axis of rotation.
        angle: Rotation angle in radians.
    """

    kind: Literal["axis_angle"] = "axis_angle"
    axis: Axis
    angle: Radians


class RpyRotation(ContractModel):
    """Fixed-axis rotation ``Rz(yaw) Ry(pitch) Rx(roll)``, the URDF convention.

    Attributes:
        rpy: ``(roll, pitch, yaw)`` in radians.
    """

    kind: Literal["rpy"] = "rpy"
    rpy: Vec3Radians


Rotation = Annotated[AxisAngleRotation | RpyRotation, Field(discriminator="kind")]


class Transform(ContractModel):
    """Placement of a geometry: scale, then rotate, then translate.

    The rotation is about the local origin, and a node's own translation is
    applied after its rotation. To rotate about a pivot ``p``, nest three
    transforms: putting ``translate`` and ``rotation`` in one node would
    rotate about the origin first and only then shift. ::

        Transform(translate=p,
                  geometry=Transform(rotation=r,
                                     geometry=Transform(translate=-p, geometry=g)))

    This maps a point ``x`` to ``p + R * (x - p)``.

    Attributes:
        geometry: The geometry to place.
        translate: Translation of the origin, in metres.
        rotation: Rotation about the origin.
        scale: Uniform scale factor; must stay positive. Non-uniform scaling is
            not part of the language because it breaks normals and joint radii.
    """

    kind: Literal["transform"] = "transform"
    geometry: "Geometry"
    translate: OptionalVec3Meters = None
    rotation: Rotation | None = None
    scale: OptionalUnitless = None


class UnionParts(ContractModel):
    """Group of geometries that belong to one solid.

    A union is semantic only: its children are kept as separate shells and
    never merged with a boolean operation. For collision, every convex piece of
    every child is kept as its own convex mesh.

    Attributes:
        children: At least one geometry.
    """

    kind: Literal["union_parts"] = "union_parts"
    children: tuple["Geometry", ...] = Field(min_length=1)


Geometry = Annotated[
    Box | Cylinder | Sphere | ExtrudedPolygon | ConvexPart | Transform | UnionParts,
    Field(discriminator="kind"),
]

Transform.model_rebuild()
UnionParts.model_rebuild()


class Part(ContractModel):
    """One rigid link, with its solids in the part's local frame.

    Attributes:
        part_id: Unique identifier of the part.
        visual: Solids used for rendering. Each entry becomes one mesh.
        collision: Solids used for collision. Each convex piece of each entry
            becomes one convex mesh.
        material_ref: Optional reference into the material table.
        density_kg_m3: Optional uniform density in kg/m^3; mass properties are
            derived from it.
    """

    part_id: NodeId
    visual: tuple[Geometry, ...] = ()
    collision: tuple[Geometry, ...] = ()
    material_ref: ShortText | None = None
    density_kg_m3: Positive | None = None


class Joint(ContractModel):
    """A joint that connects a child part to a parent part.

    ``origin_xyz`` / ``origin_rpy`` give the pose of the child frame in the
    parent frame at joint position zero (URDF semantics) and ``axis`` is
    expressed in the child frame. A revolute joint rotates the child about
    ``axis`` by ``q`` radians; a prismatic joint slides it along ``axis`` by
    ``q`` metres.

    Attributes:
        joint_id: Unique identifier of the joint.
        parent: ``part_id`` of the parent part.
        child: ``part_id`` of the child part.
        joint_type: ``fixed``, ``revolute`` or ``prismatic``.
        origin_xyz: Origin of the child frame in the parent frame, in metres.
        origin_rpy: Orientation of the child frame in the parent frame, in radians.
        axis: Joint axis in the child frame; unit length for movable joints.
        lower: Lower limit in radians (revolute) or metres (prismatic). Given
            together with ``upper``.
        upper: Upper limit, in the same unit as ``lower``.
        q0: Rest position; ``0`` when omitted. Must lie within the limits.
        effort: Maximum actuator effort in N·m or N. Positive when given.
        velocity: Maximum joint velocity in rad/s or m/s. Positive when given.
        damping: Joint damping. Non-negative when given.
        stiffness: Joint stiffness. Non-negative when given.
    """

    joint_id: NodeId
    parent: NodeId
    child: NodeId
    joint_type: JointType
    origin_xyz: Vec3Meters = _ZERO
    origin_rpy: Vec3Radians = _ZERO
    axis: Vec3Unitless = _DEFAULT_AXIS
    lower: Expr | None = None
    upper: Expr | None = None
    q0: Expr | None = None
    effort: Positive | None = None
    velocity: Positive | None = None
    damping: NonNegative | None = None
    stiffness: NonNegative | None = None

    @model_validator(mode="after")
    def _check_shape(self) -> Self:
        if self.parent == self.child:
            raise ValueError("parent and child must be different parts")
        if (self.lower is None) != (self.upper is None):
            raise ValueError("lower and upper limits must be given together")
        if self.joint_type is JointType.FIXED:
            declared = [
                name for name in _MOTION_FIELDS if getattr(self, name) is not None
            ]
            if declared:
                raise ValueError(
                    f"a fixed joint must not declare {', '.join(declared)}"
                )
            if not _is_default_axis(self.axis):
                raise ValueError("a fixed joint must not declare an axis")
        return self


class ProgramAST(ContractModel):
    """A complete articulated asset as data.

    Attributes:
        schema_version: Always ``1`` for this version of the contract.
        params: Parameters by name. They may be derived from each other.
        parts: Rigid links of the asset. At least one.
        joints: Joints that connect the parts into one single-root tree. Every
            part except the root is the child of exactly one joint.
    """

    schema_version: Literal[1] = 1
    params: dict[str, ParamValue]
    parts: tuple[Part, ...] = Field(min_length=1)
    joints: tuple[Joint, ...] = ()

    @model_validator(mode="after")
    def _validate(self) -> Self:
        try:
            dims = {name: param.unit.dimension for name, param in self.params.items()}
            values = validate_parameter_table(self.params)
            _require_unique("part_id", [part.part_id for part in self.parts])
            _require_unique("joint_id", [joint.joint_id for joint in self.joints])
            _validate_tree(self.parts, self.joints)
            for part in self.parts:
                for section in ("visual", "collision"):
                    for index, geometry in enumerate(getattr(part, section)):
                        check_expr_units(
                            geometry,
                            dims,
                            f"parts[{part.part_id!r}].{section}[{index}]",
                        )
            for joint in self.joints:
                _check_joint_units(joint, dims, f"joints[{joint.joint_id!r}]")
            validate_resolved_values(self, values)
        except WorldAuthoringError as exc:
            raise ValueError(str(exc)) from exc
        return self

    @property
    def root_part_id(self) -> str:
        """``part_id`` of the single part that is nobody's child."""
        children = {joint.child for joint in self.joints}
        return next(part.part_id for part in self.parts if part.part_id not in children)

    def resolve_parameters(self) -> dict[str, float]:
        """Resolve every declared parameter; see :func:`schema.resolve_parameters`."""
        return validate_parameter_table(self.params)


# ---------------------------------------------------------------------------
# Tree structure
# ---------------------------------------------------------------------------


def _require_unique(field: str, values: list[str]) -> None:
    seen: set[str] = set()
    for value in values:
        if value in seen:
            raise ValueError(f"duplicate {field} {value!r}")
        seen.add(value)


def _validate_tree(parts: tuple[Part, ...], joints: tuple[Joint, ...]) -> None:
    """Check that parts and joints form one single-root kinematic tree.

    Raises:
        ValueError: A joint refers to an unknown part, a part has two parent
            joints, the joints form a cycle, or the number of root parts is
            not one.
    """
    parent_joint: dict[str, str] = {}
    for joint in joints:
        if joint.child in parent_joint:
            raise ValueError(
                f"part {joint.child!r} is the child of both joint "
                f"{parent_joint[joint.child]!r} and joint {joint.joint_id!r}; "
                "every part has exactly one parent joint"
            )
        parent_joint[joint.child] = joint.joint_id
    known = {part.part_id for part in parts}
    for joint in joints:
        for role in ("parent", "child"):
            if getattr(joint, role) not in known:
                raise ValueError(
                    f"joint {joint.joint_id!r} refers to unknown {role} part "
                    f"{getattr(joint, role)!r}"
                )
    roots = [part.part_id for part in parts if part.part_id not in parent_joint]
    if len(roots) != 1:
        raise ValueError(
            f"the kinematic tree needs exactly one root part, found "
            f"{len(roots)}: {sorted(roots)}"
        )
    # Every part has at most one parent joint and there is exactly one root,
    # so walking up from any part ends at that root unless the joints cycle.
    joint_of = {joint.child: joint for joint in joints}
    for part in parts:
        seen: set[str] = set()
        current = part.part_id
        while current in joint_of:
            if current in seen:
                raise ValueError(f"joint cycle through part {current!r}")
            seen.add(current)
            current = joint_of[current].parent


# ---------------------------------------------------------------------------
# Units of expression fields
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ExprBinding:
    """One expression of a model, with the unit its field declares.

    Attributes:
        path: Location of the expression, such as ``size[1]`` or
            ``geometry.translate[2]``.
        expr: The expression.
        unit: Unit declared by the field that holds the expression.
    """

    path: str
    expr: Expr
    unit: Unit


def iter_expr_bindings(model: BaseModel, prefix: str = "") -> Iterator[ExprBinding]:
    """Yield every expression field of ``model`` recursively, with its unit.

    Units are read from the :class:`~cloud_robotics_sim.world_authoring.schema.UnitOf`
    metadata of the field, so each unit is declared exactly once, next to the
    field it belongs to.
    """
    for name, info in type(model).model_fields.items():
        value = getattr(model, name)
        path = f"{prefix}{name}"
        declared = [item for item in info.metadata if isinstance(item, UnitOf)]
        if declared:
            yield from _leaf_expressions(value, path, declared[0].unit)
        else:
            yield from _iter_nested(value, path)


def _leaf_expressions(value: object, path: str, unit: Unit) -> Iterator[ExprBinding]:
    if isinstance(value, Expr):
        yield ExprBinding(path, value, unit)
    elif isinstance(value, (tuple, list)):
        for index, item in enumerate(value):
            yield from _leaf_expressions(item, f"{path}[{index}]", unit)


def _iter_nested(value: object, path: str) -> Iterator[ExprBinding]:
    if isinstance(value, BaseModel):
        yield from iter_expr_bindings(value, f"{path}.")
    elif isinstance(value, (tuple, list)):
        for index, item in enumerate(value):
            yield from _iter_nested(item, f"{path}[{index}]")
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from _iter_nested(item, f"{path}[{key!r}]")


def check_expr_units(
    model: BaseModel, dims: Mapping[str, Dimension], where: str
) -> None:
    """Check every expression field of ``model`` against its declared unit.

    Args:
        model: Any node of a ``ProgramAST``.
        dims: Declared dimension of every parameter by name.
        where: Location prefix used in error messages.

    Raises:
        ValueError: An expression has the wrong dimension or references an
            unknown parameter.
    """
    for binding in iter_expr_bindings(model):
        try:
            binding.expr.check_dimension(binding.unit.dimension, dims)
        except ExprError as exc:
            raise ValueError(f"{where}.{binding.path}: {exc}") from exc


_LIMIT_UNITS: dict[JointType, Unit] = {
    JointType.REVOLUTE: Unit.RAD,
    JointType.PRISMATIC: Unit.METER,
}


def _check_joint_units(joint: Joint, dims: Mapping[str, Dimension], where: str) -> None:
    """Check the unit of a movable joint's limit and rest-position expressions."""
    if joint.joint_type is JointType.FIXED:
        return
    unit = _LIMIT_UNITS[joint.joint_type]
    for name in ("lower", "upper", "q0"):
        expr = getattr(joint, name)
        if expr is None:
            continue
        try:
            expr.check_dimension(unit.dimension, dims)
        except ExprError as exc:
            raise ValueError(
                f"{where}.{name}: a {joint.joint_type.value} joint is limited in "
                f"{unit.value}, but {exc}"
            ) from exc


# ---------------------------------------------------------------------------
# Numeric constraints
# ---------------------------------------------------------------------------


def _number(expr: Expr, values: Mapping[str, float], label: str) -> float:
    """Evaluate one expression, reporting failures with its location."""
    try:
        return expr.evaluate(values)
    except ExprError as exc:
        raise ResolvedValueError(f"{label}: {exc}") from exc


def resolve_vec3(
    vec: tuple[Expr, Expr, Expr], values: Mapping[str, float], label: str
) -> NDArray[np.float64]:
    """Evaluate a three-component expression vector."""
    return np.array(
        [_number(item, values, f"{label}[{i}]") for i, item in enumerate(vec)],
        dtype=np.float64,
    )


def require_positive(value: float, label: str) -> float:
    """Return ``value`` when it is positive.

    Raises:
        ResolvedValueError: ``value`` is zero or negative.
    """
    if not value > 0.0:
        raise ResolvedValueError(f"{label} must be positive, got {value}")
    return value


def convex_polygon_ccw(points: NDArray[np.float64], label: str) -> NDArray[np.float64]:
    """Return ``points`` in counter-clockwise order after checking convexity.

    Args:
        points: ``(n, 2)`` polygon vertices.
        label: Location used in error messages.

    Returns:
        The same polygon, counter-clockwise.

    Raises:
        ResolvedValueError: The polygon has a zero-length edge or is not
            strictly convex (a collinear or concave vertex, or a
            self-intersection).
    """
    vertices = np.asarray(points, dtype=np.float64)
    edges = np.roll(vertices, -1, axis=0) - vertices
    lengths = np.sqrt(np.sum(edges * edges, axis=1))
    if np.any(lengths <= _EDGE_TOLERANCE):
        raise ResolvedValueError(f"{label} has a zero-length edge")
    following = np.roll(edges, -1, axis=0)
    turns = (edges[:, 0] * following[:, 1] - edges[:, 1] * following[:, 0]) / (
        lengths * np.roll(lengths, -1)
    )
    if np.all(turns >= _TURN_TOLERANCE):
        return vertices.copy()
    if np.all(turns <= -_TURN_TOLERANCE):
        return vertices[::-1].copy()
    raise ResolvedValueError(f"{label} is not a strictly convex polygon")


def joint_limits(
    joint: Joint, values: Mapping[str, float]
) -> tuple[float, float] | None:
    """Evaluate the limits of a movable joint, or ``None`` when it has none."""
    if joint.lower is None or joint.upper is None:
        return None
    label = f"joint {joint.joint_id!r}"
    return (
        _number(joint.lower, values, f"{label}.lower"),
        _number(joint.upper, values, f"{label}.upper"),
    )


def joint_rest_position(joint: Joint, values: Mapping[str, float]) -> float:
    """Evaluate the rest position of a joint (``0`` when it declares none)."""
    if joint.q0 is None:
        return 0.0
    return _number(joint.q0, values, f"joint {joint.joint_id!r}.q0")


def joint_axis(joint: Joint, values: Mapping[str, float]) -> NDArray[np.float64]:
    """Evaluate the unit axis of a movable joint in the child frame.

    Raises:
        ResolvedValueError: The axis is not unit length.
    """
    axis = resolve_vec3(joint.axis, values, f"joint {joint.joint_id!r}.axis")
    norm = math.sqrt(float(np.sum(axis * axis)))
    if abs(norm - 1.0) > _AXIS_TOLERANCE:
        raise ResolvedValueError(
            f"joint {joint.joint_id!r}: axis must be unit length, got norm {norm:.9g}"
        )
    return axis


def _check_geometry_values(
    geometry: Geometry, values: Mapping[str, float], where: str
) -> None:
    """Check sizes, scale factors and polygons of a geometry subtree."""
    if isinstance(geometry, Transform):
        if geometry.scale is not None:
            require_positive(
                _number(geometry.scale, values, f"{where}.scale"), f"{where}.scale"
            )
        _check_geometry_values(geometry.geometry, values, f"{where}.geometry")
    elif isinstance(geometry, UnionParts):
        for index, child in enumerate(geometry.children):
            _check_geometry_values(child, values, f"{where}.children[{index}]")
    elif isinstance(geometry, Box):
        for axis, expr in zip("xyz", geometry.size):
            require_positive(
                _number(expr, values, f"{where}.size[{axis}]"), f"{where}.size[{axis}]"
            )
    elif isinstance(geometry, Cylinder):
        require_positive(
            _number(geometry.radius, values, f"{where}.radius"), f"{where}.radius"
        )
        require_positive(
            _number(geometry.height, values, f"{where}.height"), f"{where}.height"
        )
    elif isinstance(geometry, Sphere):
        require_positive(
            _number(geometry.radius, values, f"{where}.radius"), f"{where}.radius"
        )
    elif isinstance(geometry, ExtrudedPolygon):
        require_positive(
            _number(geometry.depth, values, f"{where}.depth"), f"{where}.depth"
        )
        points = np.array(
            [
                [
                    _number(point[0], values, f"{where}.points_2d[{index}][0]"),
                    _number(point[1], values, f"{where}.points_2d[{index}][1]"),
                ]
                for index, point in enumerate(geometry.points_2d)
            ],
            dtype=np.float64,
        )
        convex_polygon_ccw(points, f"{where}.points_2d")


def _check_joint_values(joint: Joint, values: Mapping[str, float], where: str) -> None:
    """Check the axis, limit ordering and rest position of a movable joint."""
    if joint.joint_type is JointType.FIXED:
        return
    joint_axis(joint, values)
    limits = joint_limits(joint, values)
    if limits is not None and limits[0] > limits[1]:
        raise ResolvedValueError(
            f"{where}: lower limit {limits[0]} is above upper limit {limits[1]}"
        )
    rest = joint_rest_position(joint, values)
    if limits is not None and not limits[0] <= rest <= limits[1]:
        raise ResolvedValueError(
            f"{where}: rest position {rest} lies outside limits {list(limits)}"
        )


def validate_resolved_values(ast: ProgramAST, values: Mapping[str, float]) -> None:
    """Check every numeric constraint of ``ast`` for concrete parameter values.

    Construction runs this for the declared parameter values. Run it again when
    an optimizer proposes new values, before geometry is built from them.

    Args:
        ast: The program.
        values: Resolved parameter values.

    Raises:
        ResolvedValueError: A size, scale factor, polygon or joint constraint is
            violated, or an expression references a parameter missing from
            ``values``.
    """
    for part in ast.parts:
        for section in ("visual", "collision"):
            for index, geometry in enumerate(getattr(part, section)):
                _check_geometry_values(
                    geometry, values, f"parts[{part.part_id!r}].{section}[{index}]"
                )
    for joint in ast.joints:
        _check_joint_values(joint, values, f"joints[{joint.joint_id!r}]")
