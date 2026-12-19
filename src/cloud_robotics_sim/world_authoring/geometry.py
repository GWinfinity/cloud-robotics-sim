"""Deterministic meshes and forward kinematics for a ``ProgramAST``.

Geometry is generated with plain NumPy in a fixed vertex and face order, so
the same program and parameter values always produce bitwise-identical arrays
on a given NumPy build. That is the replay contract later stages rely on when
they hash snapshots or rebuild an asset from a revision. Across platforms,
trigonometry may differ in the last bit; compare such meshes with a tolerance.

Every primitive is centred on its local origin:

* :class:`~cloud_robotics_sim.world_authoring.ast.Box` spans ``±size / 2``.
* ``Cylinder`` has its axis along ``+z`` and spans ``±height / 2``.
* ``Sphere`` is centred at the origin.
* ``ExtrudedPolygon`` extrudes the convex polygon along ``z`` and spans
  ``±depth / 2``.

All triangles are wound counter-clockwise seen from outside.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from cloud_robotics_sim.world_authoring import transforms
from cloud_robotics_sim.world_authoring.ast import (
    Axis,
    AxisAngleRotation,
    Box,
    ConvexPart,
    Cylinder,
    ExtrudedPolygon,
    Geometry,
    Joint,
    JointType,
    ProgramAST,
    ResolvedValueError,
    Sphere,
    Transform,
    UnionParts,
    convex_polygon_ccw,
    joint_axis,
    joint_limits,
    joint_rest_position,
    require_positive,
    resolve_vec3,
)
from cloud_robotics_sim.world_authoring.errors import WorldAuthoringError
from cloud_robotics_sim.world_authoring.expr import Expr, ExprError

FloatArray = NDArray[np.float64]
IndexArray = NDArray[np.int64]

#: Looks up the stored convex mesh of a ``ConvexPart`` by its ``mesh_ref``.
MeshResolver = Callable[[str], "Mesh"]


class MeshError(WorldAuthoringError):
    """A mesh has an invalid shape, non-finite vertices or bad face indices."""


class MissingMeshError(WorldAuthoringError):
    """A ``ConvexPart`` is referenced but no resolver or mesh is available."""


@dataclass(frozen=True, eq=False)
class Mesh:
    """A triangle mesh with float64 vertices and int64 triangle indices.

    The arrays are read-only. Compare two meshes with :meth:`same_as` and hash
    them with :attr:`content_hash`.

    Attributes:
        vertices: ``(n, 3)`` vertex positions in metres.
        faces: ``(m, 3)`` vertex indices.
    """

    vertices: FloatArray
    faces: IndexArray

    def __post_init__(self) -> None:
        """Validate shapes and indices, and make the arrays read-only."""
        vertices = np.ascontiguousarray(self.vertices, dtype=np.float64)
        faces = np.ascontiguousarray(self.faces, dtype=np.int64)
        if vertices.ndim != 2 or vertices.shape[1] != 3 or vertices.shape[0] < 3:
            raise MeshError(
                f"vertices must have shape (n, 3) with n >= 3, got {vertices.shape}"
            )
        if not np.all(np.isfinite(vertices)):
            raise MeshError("vertices must be finite")
        if faces.ndim != 2 or faces.shape[1] != 3 or faces.shape[0] < 1:
            raise MeshError(
                f"faces must have shape (m, 3) with m >= 1, got {faces.shape}"
            )
        if faces.min() < 0 or faces.max() >= vertices.shape[0]:
            raise MeshError("face indices are out of range")
        vertices.setflags(write=False)
        faces.setflags(write=False)
        object.__setattr__(self, "vertices", vertices)
        object.__setattr__(self, "faces", faces)

    def same_as(self, other: Mesh, tolerance: float = 0.0) -> bool:
        """Return whether both meshes have equal faces and equal vertices."""
        if (
            self.faces.shape != other.faces.shape
            or self.vertices.shape != other.vertices.shape
        ):
            return False
        return bool(np.array_equal(self.faces, other.faces)) and bool(
            np.all(np.abs(self.vertices - other.vertices) <= tolerance)
        )

    @property
    def content_hash(self) -> str:
        """SHA-256 of the exact vertex and face arrays.

        Shapes, float64 vertices and int64 faces are hashed in little-endian
        byte order, so the value does not depend on the host byte order.
        """
        digest = hashlib.sha256()
        digest.update(np.asarray(self.vertices.shape, dtype="<i8").tobytes())
        digest.update(np.ascontiguousarray(self.vertices, dtype="<f8").tobytes())
        digest.update(np.asarray(self.faces.shape, dtype="<i8").tobytes())
        digest.update(np.ascontiguousarray(self.faces, dtype="<i8").tobytes())
        return digest.hexdigest()

    def bounds(self) -> tuple[FloatArray, FloatArray]:
        """Return the axis-aligned ``(minimum, maximum)`` corners of the mesh."""
        return self.vertices.min(axis=0), self.vertices.max(axis=0)

    def volume(self) -> float:
        """Return the signed volume; positive when faces point outward."""
        triangles = self.vertices[self.faces]
        triple_products = np.sum(
            triangles[:, 0] * np.cross(triangles[:, 1], triangles[:, 2]), axis=1
        )
        return float(np.sum(triple_products) / 6.0)

    def transformed(self, matrix: FloatArray) -> Mesh:
        """Return the mesh under a 4x4 affine ``matrix``."""
        return Mesh(transforms.apply_affine(matrix, self.vertices), self.faces.copy())


def concat_meshes(meshes: Sequence[Mesh]) -> Mesh:
    """Concatenate meshes into one mesh that keeps every shell separate."""
    if not meshes:
        raise MeshError("cannot concatenate an empty list of meshes")
    vertices = np.vstack([mesh.vertices for mesh in meshes])
    offsets = np.cumsum([0] + [mesh.vertices.shape[0] for mesh in meshes[:-1]])
    faces = np.vstack([mesh.faces + offset for mesh, offset in zip(meshes, offsets)])
    return Mesh(vertices, faces)


# ---------------------------------------------------------------------------
# Primitive tessellation
# ---------------------------------------------------------------------------


def _box(size: tuple[float, float, float]) -> Mesh:
    """Build a box of the given full extents, centred on the origin."""
    x, y, z = (extent / 2.0 for extent in size)
    vertices = np.array(
        [
            [-x, -y, -z],
            [x, -y, -z],
            [x, y, -z],
            [-x, y, -z],
            [-x, -y, z],
            [x, -y, z],
            [x, y, z],
            [-x, y, z],
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],  # bottom (-z)
            [4, 5, 6],
            [4, 6, 7],  # top (+z)
            [0, 1, 5],
            [0, 5, 4],  # front (-y)
            [1, 2, 6],
            [1, 6, 5],  # right (+x)
            [2, 3, 7],
            [2, 7, 6],  # back (+y)
            [3, 0, 4],
            [3, 4, 7],  # left (-x)
        ],
        dtype=np.int64,
    )
    return Mesh(vertices, faces)


def _ring_solid(bottom: FloatArray, top: FloatArray) -> Mesh:
    """Build a closed solid between two matching counter-clockwise rings.

    The rings must be ordered counter-clockwise seen from ``+z``. The solid
    gets a side wall per edge and a triangle fan on each end.
    """
    count = bottom.shape[0]
    center_bottom, center_top = 2 * count, 2 * count + 1
    vertices = np.vstack(
        [
            bottom,
            top,
            bottom.mean(axis=0, keepdims=True),
            top.mean(axis=0, keepdims=True),
        ]
    )
    index = np.arange(count)
    following = (index + 1) % count
    upper = index + count
    upper_next = following + count
    faces = np.vstack(
        [
            np.stack([index, following, upper], axis=1),
            np.stack([upper, following, upper_next], axis=1),
            np.stack([np.full(count, center_top), upper, upper_next], axis=1),
            np.stack([np.full(count, center_bottom), following, index], axis=1),
        ]
    )
    return Mesh(vertices, faces.astype(np.int64))


def _cylinder(radius: float, height: float, segments: int) -> Mesh:
    """Build a cylinder along ``+z``, centred on the origin."""
    angles = 2.0 * math.pi * np.arange(segments) / segments
    bottom = np.stack(
        [
            radius * np.cos(angles),
            radius * np.sin(angles),
            np.full(segments, -height / 2.0),
        ],
        axis=1,
    )
    top = bottom.copy()
    top[:, 2] = height / 2.0
    return _ring_solid(bottom, top)


def _extruded_polygon(points: FloatArray, depth: float) -> Mesh:
    """Build a prism from a convex polygon, centred on ``z = 0``."""
    bottom = np.column_stack([points, np.full(points.shape[0], -depth / 2.0)])
    top = bottom.copy()
    top[:, 2] = depth / 2.0
    return _ring_solid(bottom, top)


def _sphere(radius: float, segments: int) -> Mesh:
    """Build a UV sphere with ``max(2, segments // 2)`` latitude bands."""
    bands = max(2, segments // 2)
    angles = 2.0 * math.pi * np.arange(segments) / segments
    rings = []
    for band in range(1, bands):
        phi = math.pi * band / bands
        rings.append(
            np.stack(
                [
                    radius * math.sin(phi) * np.cos(angles),
                    radius * math.sin(phi) * np.sin(angles),
                    np.full(segments, -radius * math.cos(phi)),
                ],
                axis=1,
            )
        )
    south, north = 0, 1 + len(rings) * segments
    vertices = np.vstack(
        [
            np.array([[0.0, 0.0, -radius]]),
            *rings,
            np.array([[0.0, 0.0, radius]]),
        ]
    )
    index = np.arange(segments)
    following = (index + 1) % segments
    faces = [np.stack([np.full(segments, south), 1 + following, 1 + index], axis=1)]
    for lower in range(len(rings) - 1):
        lower_index = 1 + lower * segments
        upper_index = lower_index + segments
        faces.append(
            np.stack(
                [lower_index + index, lower_index + following, upper_index + index],
                axis=1,
            )
        )
        faces.append(
            np.stack(
                [upper_index + index, lower_index + following, upper_index + following],
                axis=1,
            )
        )
    last = 1 + (len(rings) - 1) * segments
    faces.append(
        np.stack([np.full(segments, north), last + index, last + following], axis=1)
    )
    return Mesh(vertices, np.vstack(faces).astype(np.int64))


# ---------------------------------------------------------------------------
# Program geometry
# ---------------------------------------------------------------------------

_Primitive = Box | Cylinder | Sphere | ExtrudedPolygon | ConvexPart

_AXIS_VECTORS: dict[Axis, FloatArray] = {
    Axis.X: np.array([1.0, 0.0, 0.0]),
    Axis.Y: np.array([0.0, 1.0, 0.0]),
    Axis.Z: np.array([0.0, 0.0, 1.0]),
}


@dataclass(frozen=True)
class _Piece:
    """One convex primitive together with the affine matrix that places it."""

    geometry: _Primitive
    matrix: FloatArray


@dataclass(frozen=True)
class PartGeometry:
    """Tessellated geometry of one part in its own local frame.

    Attributes:
        visual: One mesh per entry of ``Part.visual``. A union becomes a single
            mesh with several shells.
        collision: One convex mesh per convex piece of ``Part.collision``.
    """

    visual: tuple[Mesh, ...]
    collision: tuple[Mesh, ...]

    def transformed(self, matrix: FloatArray) -> PartGeometry:
        """Return the part's geometry under a 4x4 affine ``matrix``."""
        return PartGeometry(
            visual=tuple(mesh.transformed(matrix) for mesh in self.visual),
            collision=tuple(mesh.transformed(matrix) for mesh in self.collision),
        )


def _value(expr: Expr, values: Mapping[str, float], label: str) -> float:
    """Evaluate one expression, reporting failures with its location."""
    try:
        return expr.evaluate(values)
    except ExprError as exc:
        raise ResolvedValueError(f"{label}: {exc}") from exc


def _positive(expr: Expr, values: Mapping[str, float], label: str) -> float:
    """Evaluate one expression that must be positive."""
    return require_positive(_value(expr, values, label), label)


def _placement_matrix(
    node: Transform, values: Mapping[str, float], where: str
) -> FloatArray:
    """Build the affine matrix of a transform node: scale, rotate, translate."""
    matrix = np.eye(4, dtype=np.float64)
    factor = 1.0
    if node.scale is not None:
        factor = _positive(node.scale, values, f"{where}.scale")
    if node.rotation is not None:
        rotation: FloatArray
        if isinstance(node.rotation, AxisAngleRotation):
            angle = _value(node.rotation.angle, values, f"{where}.rotation.angle")
            rotation = transforms.axis_angle_to_matrix(
                _AXIS_VECTORS[node.rotation.axis], angle
            )
        else:
            rotation = transforms.rpy_to_matrix(
                resolve_vec3(node.rotation.rpy, values, f"{where}.rotation.rpy")
            )
        matrix[:3, :3] = rotation * factor
    else:
        matrix[:3, :3] *= factor
    if node.translate is not None:
        matrix[:3, 3] = resolve_vec3(node.translate, values, f"{where}.translate")
    return matrix


def _flatten(
    geometry: Geometry, matrix: FloatArray, values: Mapping[str, float], where: str
) -> list[_Piece]:
    """Flatten transforms and unions into placed convex primitives."""
    if isinstance(geometry, Transform):
        placed = transforms.matmul(matrix, _placement_matrix(geometry, values, where))
        return _flatten(geometry.geometry, placed, values, f"{where}.geometry")
    if isinstance(geometry, UnionParts):
        pieces: list[_Piece] = []
        for index, child in enumerate(geometry.children):
            pieces.extend(_flatten(child, matrix, values, f"{where}.children[{index}]"))
        return pieces
    return [_Piece(geometry, matrix)]


def _piece_mesh(
    piece: _Piece,
    values: Mapping[str, float],
    where: str,
    mesh_resolver: MeshResolver | None,
) -> Mesh:
    """Tessellate one placed convex primitive."""
    geometry = piece.geometry
    local: Mesh
    if isinstance(geometry, Box):
        local = _box(
            (
                _positive(geometry.size[0], values, f"{where}.size[0]"),
                _positive(geometry.size[1], values, f"{where}.size[1]"),
                _positive(geometry.size[2], values, f"{where}.size[2]"),
            )
        )
    elif isinstance(geometry, Cylinder):
        local = _cylinder(
            _positive(geometry.radius, values, f"{where}.radius"),
            _positive(geometry.height, values, f"{where}.height"),
            geometry.segments,
        )
    elif isinstance(geometry, Sphere):
        local = _sphere(
            _positive(geometry.radius, values, f"{where}.radius"), geometry.segments
        )
    elif isinstance(geometry, ExtrudedPolygon):
        points = convex_polygon_ccw(
            np.array(
                [
                    [
                        _value(point[0], values, f"{where}.points_2d[{index}][0]"),
                        _value(point[1], values, f"{where}.points_2d[{index}][1]"),
                    ]
                    for index, point in enumerate(geometry.points_2d)
                ],
                dtype=np.float64,
            ),
            f"{where}.points_2d",
        )
        local = _extruded_polygon(
            points, _positive(geometry.depth, values, f"{where}.depth")
        )
    else:
        if mesh_resolver is None:
            raise MissingMeshError(
                f"{where}: ConvexPart {geometry.mesh_ref} needs a mesh_resolver"
            )
        try:
            local = mesh_resolver(geometry.mesh_ref)
        except KeyError as exc:
            raise MissingMeshError(
                f"{where}: no mesh stored for {geometry.mesh_ref}"
            ) from exc
        if not isinstance(local, Mesh):
            raise MeshError(
                f"{where}: the resolver for {geometry.mesh_ref} returned "
                f"{type(local).__name__}, not a Mesh"
            )
    return local.transformed(piece.matrix)


def build_part_geometry(
    ast: ProgramAST,
    values: Mapping[str, float],
    *,
    mesh_resolver: MeshResolver | None = None,
) -> dict[str, PartGeometry]:
    """Tessellate every part of ``ast`` in its own local frame.

    Args:
        ast: The program.
        values: Resolved parameter values. When they differ from the declared
            ones, run :func:`~cloud_robotics_sim.world_authoring.ast.validate_resolved_values`
            on them first.
        mesh_resolver: Looks up the stored mesh of a ``ConvexPart`` by its
            ``mesh_ref``. Required when the program references convex parts.

    Returns:
        Geometry of every part, keyed by ``part_id``.

    Raises:
        ResolvedValueError: A size or scale factor is not positive, a polygon
            is not convex, or an expression references a parameter missing from
            ``values``.
        MissingMeshError: A convex part is referenced and cannot be resolved.
    """
    identity = np.eye(4, dtype=np.float64)
    geometry: dict[str, PartGeometry] = {}
    for part in ast.parts:
        base = f"parts[{part.part_id!r}]"
        visual: list[Mesh] = []
        for index, solid in enumerate(part.visual):
            where = f"{base}.visual[{index}]"
            pieces = _flatten(solid, identity, values, where)
            visual.append(
                concat_meshes(
                    [
                        _piece_mesh(piece, values, where, mesh_resolver)
                        for piece in pieces
                    ]
                )
            )
        collision: list[Mesh] = []
        for index, solid in enumerate(part.collision):
            where = f"{base}.collision[{index}]"
            pieces = _flatten(solid, identity, values, where)
            collision.extend(
                _piece_mesh(piece, values, where, mesh_resolver) for piece in pieces
            )
        geometry[part.part_id] = PartGeometry(tuple(visual), tuple(collision))
    return geometry


def _joint_position(
    joint: Joint, values: Mapping[str, float], positions: Mapping[str, float]
) -> float | None:
    """Return the position of a joint, or ``None`` for a fixed joint.

    Raises:
        ResolvedValueError: The position is not finite or lies outside the
            joint's limits.
    """
    if joint.joint_type is JointType.FIXED:
        return None
    if joint.joint_id in positions:
        position = float(positions[joint.joint_id])
        if not math.isfinite(position):
            raise ResolvedValueError(
                f"joint {joint.joint_id!r}: position must be finite, got {position}"
            )
    else:
        position = joint_rest_position(joint, values)
    limits = joint_limits(joint, values)
    if limits is not None and not limits[0] <= position <= limits[1]:
        raise ResolvedValueError(
            f"joint {joint.joint_id!r}: position {position} lies outside "
            f"limits {list(limits)}"
        )
    return position


def _joint_matrix(
    joint: Joint, position: float | None, values: Mapping[str, float]
) -> FloatArray:
    """Build ``parent_from_child`` of a joint at ``position``.

    The origin places the child frame in the parent frame; the motion of a
    movable joint is applied in the child frame, as in URDF.
    """
    label = f"joint {joint.joint_id!r}"
    origin = transforms.make_transform(
        transforms.rpy_to_matrix(
            resolve_vec3(joint.origin_rpy, values, f"{label}.origin_rpy")
        ),
        resolve_vec3(joint.origin_xyz, values, f"{label}.origin_xyz"),
    )
    if position is None:
        return origin
    axis = joint_axis(joint, values)
    if joint.joint_type is JointType.REVOLUTE:
        motion = transforms.make_transform(
            transforms.axis_angle_to_matrix(axis, position)
        )
    else:
        motion = transforms.make_transform(translation=axis * position)
    return transforms.matmul(origin, motion)


def forward_kinematics(
    ast: ProgramAST,
    values: Mapping[str, float],
    joint_positions: Mapping[str, float] | None = None,
) -> dict[str, FloatArray]:
    """Compute ``root_from_part`` for every part at the given joint positions.

    Args:
        ast: The program.
        values: Resolved parameter values.
        joint_positions: Joint positions by ``joint_id``. Joints that are not
            listed sit at their rest position ``q0``.

    Returns:
        A 4x4 ``root_from_part`` matrix for every part, keyed by ``part_id``.

    Raises:
        ResolvedValueError: A joint position is not finite or lies outside the
            joint's limits, or a joint axis is not unit length.
    """
    positions = joint_positions or {}
    root = ast.root_part_id
    frames = {root: np.eye(4, dtype=np.float64)}
    children: dict[str, list[Joint]] = {}
    for joint in ast.joints:
        children.setdefault(joint.parent, []).append(joint)
    stack = [root]
    while stack:
        parent = stack.pop()
        for joint in children.get(parent, ()):
            position = _joint_position(joint, values, positions)
            frames[joint.child] = transforms.matmul(
                frames[parent], _joint_matrix(joint, position, values)
            )
            stack.append(joint.child)
    return frames
