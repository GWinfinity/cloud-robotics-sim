"""Mesh integrity, convexity, convex decomposition and convex-pair intersection.

Every check is plain NumPy. ``coacd``, ``trimesh`` and ``scipy`` are imported
inside the functions that need them, so the static checks also run where none
of the three is installed.

Conventions follow :class:`~cloud_robotics_sim.world_authoring.geometry.Mesh`:
metres, triangles wound counter-clockwise seen from outside.
"""

from __future__ import annotations

import json
import math
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from cloud_robotics_sim.world_authoring import transforms
from cloud_robotics_sim.world_authoring.errors import WorldAuthoringError
from cloud_robotics_sim.world_authoring.geometry import Mesh, MeshError
from cloud_robotics_sim.world_authoring.isolation import (
    IsolationError,
    IsolationTimeoutError,
    run_isolated,
)
from cloud_robotics_sim.world_authoring.schema import ParamSource

FloatArray = NDArray[np.float64]
IndexArray = NDArray[np.int64]
BoolArray = NDArray[np.bool_]

__all__ = [
    "CoacdOptions",
    "CollisionError",
    "ContainerSpec",
    "ConvexReport",
    "Decomposition",
    "DecompositionError",
    "Decimation",
    "DropTestResult",
    "IntersectionReport",
    "MeshIntegrityError",
    "MeshReport",
    "OpeningDropTest",
    "OpeningReport",
    "aabb_overlap",
    "allow_containable",
    "ball_radius_for",
    "check_convex",
    "check_mesh",
    "check_opening",
    "convex_hull",
    "convex_intersection",
    "decompose_convex",
    "distance_to_convex",
    "face_planes",
    "points_inside",
    "weld_seams",
]


class CollisionError(WorldAuthoringError):
    """A mesh or a convex piece cannot be used for collision."""


class MeshIntegrityError(CollisionError):
    """A mesh is not a closed, consistently wound solid."""


class DecompositionError(CollisionError):
    """A convex decomposition failed or produced an unusable result."""


# ---------------------------------------------------------------------------
# Integrity
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MeshReport:
    """What :func:`check_mesh` found about one triangle mesh.

    Attributes:
        faces: Number of faces.
        degenerate_faces: Faces with no area.
        boundary_edges: Edges used by exactly one face (a hole in the surface).
        non_manifold_edges: Edges used by more than two faces.
        winding_errors: Directed edges used by more than one face, which means
            neighbouring faces do not agree on which side is outside.
        shells: Connected components.
        signed_volume: Enclosed volume; negative when faces point inward.
    """

    faces: int
    degenerate_faces: int
    boundary_edges: int
    non_manifold_edges: int
    winding_errors: int
    shells: int
    signed_volume: float

    @property
    def closed(self) -> bool:
        """Whether every edge is shared by exactly two faces."""
        return self.boundary_edges == 0 and self.non_manifold_edges == 0

    @property
    def consistently_wound(self) -> bool:
        """Whether neighbouring faces agree on the outward side."""
        return self.winding_errors == 0

    @property
    def ok(self) -> bool:
        """Closed, consistently wound, without degenerate faces, positive volume."""
        return (
            self.closed
            and self.consistently_wound
            and self.degenerate_faces == 0
            and self.signed_volume > 0.0
        )

    def issues(self) -> list[str]:
        """Describe everything that keeps the mesh from passing."""
        found = []
        if self.degenerate_faces:
            found.append(f"{self.degenerate_faces} degenerate face(s)")
        if self.boundary_edges:
            found.append(f"{self.boundary_edges} boundary edge(s)")
        if self.non_manifold_edges:
            found.append(f"{self.non_manifold_edges} non-manifold edge(s)")
        if self.winding_errors:
            found.append(f"{self.winding_errors} inconsistently wound edge(s)")
        if self.signed_volume <= 0.0:
            found.append(f"non-positive signed volume {self.signed_volume:.6g}")
        return found


def _directed_edges(faces: IndexArray) -> IndexArray:
    """Return the three directed edges of every face as an ``(3m, 2)`` array."""
    return faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)


def _shell_count(faces: IndexArray, vertex_count: int) -> int:
    """Count the connected components of the vertex graph of ``faces``."""
    parent = list(range(vertex_count))

    def root(node: int) -> int:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for a, b, c in faces:
        for first, second in ((a, b), (b, c)):
            left, right = root(int(first)), root(int(second))
            if left != right:
                parent[left] = right
    used = np.unique(faces)
    return len({root(int(node)) for node in used})


def check_mesh(mesh: Mesh, *, area_tolerance: float = 1e-12) -> MeshReport:
    """Check that ``mesh`` is a closed, consistently wound solid.

    A mesh passes when every edge is shared by exactly two faces that traverse
    it in opposite directions, no face is degenerate and the enclosed volume
    is positive.

    Args:
        mesh: The mesh.
        area_tolerance: A face is degenerate when its area is at most this.

    Returns:
        The findings; ``report.ok`` is the verdict and ``report.issues()``
        explains a failure.
    """
    triangles = mesh.vertices[mesh.faces]
    doubled_areas = np.linalg.norm(
        np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]),
        axis=1,
    )
    edges = np.sort(_directed_edges(mesh.faces), axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    _, directed_counts = np.unique(
        _directed_edges(mesh.faces), axis=0, return_counts=True
    )
    return MeshReport(
        faces=int(mesh.faces.shape[0]),
        degenerate_faces=int(np.count_nonzero(doubled_areas <= 2.0 * area_tolerance)),
        boundary_edges=int(np.count_nonzero(counts == 1)),
        non_manifold_edges=int(np.count_nonzero(counts > 2)),
        winding_errors=int(np.count_nonzero(directed_counts > 1)),
        shells=_shell_count(mesh.faces, int(mesh.vertices.shape[0])),
        signed_volume=mesh.volume(),
    )


def weld_seams(mesh: Mesh, tolerance: float = 1e-6) -> Mesh:
    """Merge vertices that coincide within ``tolerance``.

    Importers often emit every face with its own vertices, which leaves every
    edge a boundary edge. Vertices are snapped to a grid of pitch
    ``tolerance``, so two points within ``tolerance`` may still land in
    neighbouring cells; pick ``tolerance`` comfortably above the import noise.
    Faces that collapse onto a line are dropped.

    Call it on one link at a time. Welding a mesh that holds several links
    stitches touching links together.

    Raises:
        MeshIntegrityError: Every face collapsed.
    """
    if not tolerance > 0.0:
        raise ValueError("tolerance must be positive")
    count = int(mesh.vertices.shape[0])
    keys = np.round(mesh.vertices / tolerance).astype(np.int64)
    _, inverse = np.unique(keys, axis=0, return_inverse=True)
    inverse = inverse.reshape(count)
    first = np.full(int(inverse.max()) + 1, count, dtype=np.int64)
    np.minimum.at(first, inverse, np.arange(count, dtype=np.int64))
    faces = inverse[mesh.faces]
    keep = (
        (faces[:, 0] != faces[:, 1])
        & (faces[:, 1] != faces[:, 2])
        & (faces[:, 0] != faces[:, 2])
    )
    if not keep.any():
        raise MeshIntegrityError("welding removed every face of the mesh")
    return Mesh(mesh.vertices[first], faces[keep])


# ---------------------------------------------------------------------------
# Half-spaces and convexity
# ---------------------------------------------------------------------------


def face_planes(mesh: Mesh) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Planes of the non-degenerate faces of ``mesh``.

    Returns:
        Unit outward normals ``(m, 3)``, offsets ``(m,)`` and a reference point
        on each plane. A point ``x`` is inside the half-space of a face when
        ``normal @ x <= offset``.
    """
    triangles = mesh.vertices[mesh.faces]
    normals = np.cross(
        triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    )
    lengths = np.linalg.norm(normals, axis=1)
    usable = lengths > 0.0
    if not usable.any():
        raise CollisionError("mesh has no face with an area")
    units = normals[usable] / lengths[usable, None]
    offsets = np.einsum("ij,ij->i", units, triangles[usable, 0])
    return units, offsets, triangles[usable, 0]


def halfspace_margin(mesh: Mesh, points: FloatArray) -> FloatArray:
    """Largest ``normal @ x - offset`` over the faces, for every point.

    The value is negative well inside a convex mesh and positive outside at
    least one face plane. For a point outside, it is a lower bound of the
    distance to the surface.
    """
    normals, offsets, _ = face_planes(mesh)
    return np.asarray((points @ normals.T - offsets).max(axis=1), dtype=np.float64)


def points_inside(
    mesh: Mesh, points: FloatArray, *, tolerance: float = 0.0
) -> BoolArray:
    """Which ``points`` lie inside the closed convex ``mesh``."""
    return (
        halfspace_margin(mesh, np.ascontiguousarray(points, dtype=np.float64))
        <= tolerance
    )


@dataclass(frozen=True)
class ConvexReport:
    """Verdict of :func:`check_convex`.

    Attributes:
        is_convex: Whether every vertex lies on or behind every face plane.
        max_violation: Largest ``normal @ x - offset`` over all vertices and
            faces. Not positive for a convex mesh.
        planes: Number of face planes checked.
        skipped_faces: Degenerate faces, which have no plane.
    """

    is_convex: bool
    max_violation: float
    planes: int
    skipped_faces: int


def check_convex(mesh: Mesh, *, tolerance: float = 1e-9) -> ConvexReport:
    """Check that ``mesh`` is a convex solid.

    The mesh must already be closed and consistently wound; a convex set is
    the intersection of the half-spaces of its faces, so it is convex exactly
    when no vertex lies in front of a face.

    Args:
        mesh: The mesh.
        tolerance: Largest accepted violation, in metres.
    """
    triangles = mesh.vertices[mesh.faces]
    normals = np.cross(
        triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    )
    lengths = np.linalg.norm(normals, axis=1)
    usable = lengths > 0.0
    if not usable.any():
        raise CollisionError("mesh has no face with an area")
    units = normals[usable] / lengths[usable, None]
    offsets = np.einsum("ij,ij->i", units, triangles[usable, 0])
    violation = float((mesh.vertices @ units.T - offsets).max())
    return ConvexReport(
        is_convex=violation <= tolerance,
        max_violation=violation,
        planes=int(usable.sum()),
        skipped_faces=int((~usable).sum()),
    )


def convex_hull_of_points(points: FloatArray) -> Mesh:
    """Return the convex hull of a point cloud with outward-wound triangles.

    Raises:
        CollisionError: The points do not span a volume, for example when
            they lie on one plane.
    """
    try:
        from scipy.spatial import ConvexHull
    except ImportError as exc:  # pragma: no cover - scipy is a core dependency
        raise CollisionError("convex_hull needs scipy") from exc
    cloud = np.ascontiguousarray(points, dtype=np.float64)
    try:
        hull = ConvexHull(cloud)
    except (
        Exception
    ) as exc:  # noqa: BLE001 - Qhull reports degenerate inputs its own way
        raise CollisionError(f"convex hull failed: {exc}") from exc
    used, remapped = np.unique(
        np.asarray(hull.simplices).reshape(-1), return_inverse=True
    )
    faces = remapped.reshape(-1, 3).astype(np.int64)
    vertices = cloud[used]
    triangles = vertices[faces]
    normals = np.cross(
        triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    )
    outward = np.asarray(hull.equations)[:, :3]
    flipped = np.einsum("ij,ij->i", normals, outward) < 0.0
    faces[flipped] = faces[flipped][:, [0, 2, 1]]
    return Mesh(np.ascontiguousarray(vertices), faces)


def convex_hull(mesh: Mesh) -> Mesh:
    """Return the convex hull of ``mesh`` with outward-wound triangles.

    Raises:
        CollisionError: The vertices do not span a volume.
    """
    return convex_hull_of_points(mesh.vertices)


# ---------------------------------------------------------------------------
# Intersection of two convex meshes
# ---------------------------------------------------------------------------


def _unit_vectors(vectors: FloatArray) -> FloatArray:
    """Normalize rows and drop those with no direction."""
    lengths = np.linalg.norm(vectors, axis=1)
    keep = lengths > 1e-12
    if not keep.any():
        return np.zeros((0, 3), dtype=np.float64)
    return np.asarray(vectors[keep] / lengths[keep, None], dtype=np.float64)


def _canonical(axes: FloatArray) -> FloatArray:
    """Give every axis a unique sign and remove duplicates."""
    if axes.shape[0] == 0:
        return axes
    leading = np.argmax(np.abs(axes) > 1e-9, axis=1)
    sign = np.sign(axes[np.arange(axes.shape[0]), leading])
    sign[sign == 0.0] = 1.0
    return np.unique(np.round(axes * sign[:, None], 9), axis=0)


def _edge_axes(mesh: Mesh) -> FloatArray:
    """Unit directions of the edges of ``mesh``, each listed once."""
    directed = _directed_edges(mesh.faces)
    edges = np.unique(np.sort(directed, axis=1), axis=0)
    return _canonical(
        _unit_vectors(mesh.vertices[edges[:, 1]] - mesh.vertices[edges[:, 0]])
    )


def _candidate_axes(a: Mesh, b: Mesh) -> FloatArray:
    """Face normals of both meshes and cross products of their edge directions."""
    normals_a, _, _ = face_planes(a)
    normals_b, _, _ = face_planes(b)
    edges_a = _edge_axes(a)
    edges_b = _edge_axes(b)
    crossed = (
        np.cross(edges_a[:, None, :], edges_b[None, :, :]).reshape(-1, 3)
        if edges_a.shape[0] and edges_b.shape[0]
        else np.zeros((0, 3), dtype=np.float64)
    )
    return np.vstack(
        [
            _canonical(normals_a),
            _canonical(normals_b),
            _canonical(_unit_vectors(crossed)),
        ]
    )


def aabb_overlap(a: Mesh, b: Mesh, *, tolerance: float = 0.0) -> bool:
    """Whether the axis-aligned bounding boxes of ``a`` and ``b`` overlap."""
    a_min, a_max = a.bounds()
    b_min, b_max = b.bounds()
    return bool(
        np.all(a_min <= b_max + tolerance) and np.all(b_min <= a_max + tolerance)
    )


@dataclass(frozen=True)
class IntersectionReport:
    """Outcome of :func:`convex_intersection`.

    Attributes:
        intersects: Whether the two solids share volume or touch. Touching
            faces count as intersecting with a depth of ``0``.
        axis: Unit vector. When the solids are apart it is a separating axis.
            When they intersect, moving the *second* solid by ``depth`` along
            it takes the two apart.
        depth: Smallest translation, along ``axis``, that takes the solids
            apart. ``None`` when they are apart. For convex solids this is the
            minimum translation distance, not an estimate.
        axes_tested: Number of candidate axes that were projected.
    """

    intersects: bool
    axis: tuple[float, float, float]
    depth: float | None
    axes_tested: int


def convex_intersection(
    a: Mesh, b: Mesh, *, tolerance: float = 1e-9, chunk: int = 4096
) -> IntersectionReport:
    """Decide whether two closed convex meshes intersect, by the separation axis test.

    The candidate axes are the face normals of both meshes and the cross
    products of every pair of edges. Convex solids are separated on one of
    these axes if they are separated at all, so a negative answer is exact.
    The test does not rely on vertices lying inside the other solid: two long
    boxes crossing each other are reported as intersecting although neither
    has a vertex inside the other.

    The depth is the smallest translation of ``b`` that separates the two. It
    is the smaller of the two ways out on the best axis, not the length of the
    overlapping interval: when one projection contains the other, that length
    says nothing about how far the solids have to move.

    Args:
        a: A closed convex mesh.
        b: A closed convex mesh.
        tolerance: Gaps up to this size, in metres, count as touching.
        chunk: Number of axes projected at a time, to bound memory.
    """
    axes = _candidate_axes(a, b)
    best_gap = -math.inf
    gap_axis = axes[0]
    least_exit = math.inf
    exit_axis = axes[0]
    forward_is_shorter = True
    for start in range(0, axes.shape[0], chunk):
        block = axes[start : start + chunk]
        projected_a = block @ a.vertices.T
        projected_b = block @ b.vertices.T
        a_min, a_max = projected_a.min(axis=1), projected_a.max(axis=1)
        b_min, b_max = projected_b.min(axis=1), projected_b.max(axis=1)
        # gap: positive when the projections are apart on this axis
        gap = np.maximum(b_min - a_max, a_min - b_max)
        # exit: how far b must move along +axis or -axis for the projections
        # to stop overlapping
        forward = a_max - b_min
        backward = b_max - a_min
        exit = np.minimum(forward, backward)
        widest = int(gap.argmax())
        if gap[widest] > best_gap:
            best_gap, gap_axis = float(gap[widest]), block[widest]
        narrowest = int(exit.argmin())
        if exit[narrowest] < least_exit:
            least_exit, exit_axis = float(exit[narrowest]), block[narrowest]
            forward_is_shorter = forward[narrowest] <= backward[narrowest]
    if best_gap > tolerance:
        return IntersectionReport(False, _tuple(gap_axis), None, int(axes.shape[0]))
    oriented = exit_axis if forward_is_shorter else -exit_axis
    return IntersectionReport(
        True, _tuple(oriented), max(least_exit, 0.0), int(axes.shape[0])
    )


def _tuple(vector: FloatArray) -> tuple[float, float, float]:
    return (float(vector[0]), float(vector[1]), float(vector[2]))


# ---------------------------------------------------------------------------
# Distance to a convex mesh
# ---------------------------------------------------------------------------


def _point_triangle_distances(points: FloatArray, triangles: FloatArray) -> FloatArray:
    """Distance from every point to every triangle.

    ``points`` has shape ``(n, 3)`` and ``triangles`` ``(m, 3, 3)``; the result
    is ``(n, m)``. It is the region test of *Real-Time Collision Detection*
    (Ericson 2005, section 5.1.5), evaluated for all points at once.
    """
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    ab, ac = b - a, c - a
    ab_ab = np.einsum("my,my->m", ab, ab)
    ac_ac = np.einsum("my,my->m", ac, ac)
    ab_ac = np.einsum("my,my->m", ab, ac)
    ap = points[:, None, :] - a
    d1 = (ab * ap).sum(axis=2)
    d2 = (ac * ap).sum(axis=2)
    d3 = d1 - ab_ab
    d4 = d2 - ab_ac
    d5 = d1 - ab_ac
    d6 = d2 - ac_ac
    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4
    total = va + vb + vc
    # Degenerate triangles have no barycentric solution; their total is 0.
    safe_total = np.where(total != 0.0, total, 1.0)
    v = np.where(total != 0.0, vb / safe_total, 0.0)
    w = np.where(total != 0.0, vc / safe_total, 0.0)

    count = points.shape[0]
    closest = np.repeat(a[None, :, :], count, axis=0)
    # The region tests are an if / else-if chain: the first match wins, so
    # every later step only applies to the points no earlier step has claimed.
    done = (d1 <= 0.0) & (d2 <= 0.0)
    steps: list[tuple[BoolArray, FloatArray]] = [
        ((d3 >= 0.0) & (d4 <= d3), np.repeat(b[None, :, :], count, axis=0)),
        (
            (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0),
            a + (d1 / np.where(d1 - d3 != 0.0, d1 - d3, 1.0))[:, :, None] * ab,
        ),
        ((d6 >= 0.0) & (d5 <= d6), np.repeat(c[None, :, :], count, axis=0)),
        (
            (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0),
            a + (d2 / np.where(d2 - d6 != 0.0, d2 - d6, 1.0))[:, :, None] * ac,
        ),
        (
            (va <= 0.0) & (d4 - d3 >= 0.0) & (d5 - d6 >= 0.0),
            b
            + (
                (d4 - d3)
                / np.where((d4 - d3) + (d5 - d6) != 0.0, (d4 - d3) + (d5 - d6), 1.0)
            )[:, :, None]
            * (c - b),
        ),
        (
            np.ones((count, triangles.shape[0]), dtype=bool),
            a + v[:, :, None] * ab + w[:, :, None] * ac,
        ),
    ]
    for mask, position in steps:
        apply = mask & ~done
        closest = np.where(apply[:, :, None], position, closest)
        done |= mask
    return np.asarray(
        np.linalg.norm(points[:, None, :] - closest, axis=2), dtype=np.float64
    )


def distance_to_convex(mesh: Mesh, points: FloatArray) -> FloatArray:
    """Euclidean distance from every point to a closed convex ``mesh``.

    The distance is ``0`` for a point inside the mesh.
    """
    points = np.ascontiguousarray(points, dtype=np.float64)
    inside = points_inside(mesh, points)
    triangles = mesh.vertices[mesh.faces]
    areas = np.linalg.norm(
        np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]),
        axis=1,
    )
    triangles = triangles[areas > 0.0]
    if triangles.shape[0] == 0:
        return np.asarray(
            np.linalg.norm(points[:, None, :] - mesh.vertices[None, :, :], axis=2).min(
                axis=1
            ),
            dtype=np.float64,
        )
    distance = _point_triangle_distances(points, triangles).min(axis=1)
    return np.where(inside, 0.0, distance)


# ---------------------------------------------------------------------------
# Container openings
# ---------------------------------------------------------------------------


def ball_radius_for(short_side: float, fraction: float = 0.30) -> float:
    """Radius of the test ball: its diameter is ``fraction`` of the opening's short side.

    A ball of 25 %–40 % of the short side is large enough not to slip through
    a slit a convex piece left open by mistake and small enough to pass a
    real opening.
    """
    if not short_side > 0.0:
        raise ValueError("short_side must be positive")
    if not 0.0 < fraction < 1.0:
        raise ValueError("fraction must lie in (0, 1)")
    return short_side * fraction / 2.0


@dataclass(frozen=True)
class ContainerSpec:
    """Cavity and opening of a container, in the frame of its part.

    Attributes:
        cavity_center: Centre of the cavity interior, where a dropped ball
            should come to rest.
        cavity_size: Full interior extents ``(x, y, z)`` of the cavity.
        opening_center: Centre of the opening.
        opening_axis: Unit vector pointing out of the cavity through the
            opening; balls enter along its opposite.
        short_side: Short side of the opening, in metres.
        source: Where these numbers come from. An opening measured from the
            geometry rather than annotated must be declared ``assumed``.
    """

    cavity_center: tuple[float, float, float]
    cavity_size: tuple[float, float, float]
    opening_center: tuple[float, float, float]
    opening_axis: tuple[float, float, float]
    short_side: float
    source: ParamSource = ParamSource.ASSUMED


@dataclass(frozen=True)
class DropTestResult:
    """Outcome of the engine-side drop test of a container opening.

    Attributes:
        balls: Number of balls dropped through the opening.
        inside: Number of balls that came to rest in the cavity.
        required_fraction: Smallest ``inside / balls`` that passes.
    """

    balls: int
    inside: int
    required_fraction: float = 0.9

    @property
    def passed(self) -> bool:
        """Whether enough balls came to rest inside the cavity."""
        return self.balls > 0 and self.inside / self.balls >= self.required_fraction


class OpeningDropTest(Protocol):
    """Simulated drop test, run by the physics engine in a subprocess.

    Balls of the given radius start above ``opening_center`` and fall through
    the opening. A ball passes when it comes to rest with its centre inside
    the cavity, below the opening plane.
    """

    def run(
        self, parts: Sequence[Mesh], spec: ContainerSpec, ball_radius: float
    ) -> DropTestResult:
        """Drop the balls and count those resting in the cavity."""
        ...  # pragma: no cover


@dataclass(frozen=True)
class OpeningReport:
    """Geometric pre-check of a container's collision pieces.

    Attributes:
        ball_radius: Radius of the ball the opening was tested with.
        fits: Whether the ball fits into the cavity at all.
        cavity_occupied: Fraction of cavity sample centres that lie inside a
            convex piece. Near zero for a real cavity, ``1`` for a sealed box.
        path_clear: Whether the ball can travel from above the opening to the
            cavity centre without touching a convex piece.
        blocked_at: First centre along that path where the ball is blocked.
        samples: Number of cavity sample centres.
    """

    ball_radius: float
    fits: bool
    cavity_occupied: float
    path_clear: bool
    blocked_at: tuple[float, float, float] | None
    samples: int

    @property
    def passes(self) -> bool:
        """Whether the collision geometry leaves the cavity open and reachable."""
        return self.fits and self.cavity_occupied <= 0.02 and self.path_clear


#: Largest accepted fraction of cavity sample centres inside a convex piece.
_CAVITY_OCCUPIED_LIMIT = 0.02


def _cavity_samples(spec: ContainerSpec, ball_radius: float, target: int) -> FloatArray:
    """Centres the ball could take inside the cavity, on a regular lattice.

    The ball is assumed to fit: every interior extent is larger than its
    diameter.
    """
    size = np.asarray(spec.cavity_size, dtype=np.float64) - 2.0 * ball_radius
    counts = np.maximum(1, np.round(target ** (1.0 / 3.0) * size / size.max())).astype(
        int
    )
    axes = [
        np.linspace(center - half, center + half, steps)
        for center, half, steps in zip(spec.cavity_center, size / 2.0, counts)
    ]
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)


def check_opening(
    parts: Sequence[Mesh],
    spec: ContainerSpec,
    ball_radius: float | None = None,
    *,
    samples: int = 1728,
) -> OpeningReport:
    """Check geometrically that a container's cavity is open and reachable.

    A single convex hull of a cup passes every closure check and still seals
    the cup. This pre-check refuses such a collision set before any engine
    runs: the cavity must be free of convex pieces and a ball must be able to
    travel from above the opening to the cavity centre.

    It is a pre-check only. :func:`allow_containable` requires the outcome of
    a simulated drop test in addition.

    Args:
        parts: Convex collision pieces of the container's part, in its frame.
        spec: Cavity and opening.
        ball_radius: Radius of the test ball; ``None`` derives it from the
            opening's short side.
        samples: Roughly how many cavity centres to test.

    Raises:
        CollisionError: There is no collision piece.
        ValueError: ``ball_radius`` is not positive.
    """
    if not parts:
        raise CollisionError("the container has no collision piece")
    radius = ball_radius_for(spec.short_side) if ball_radius is None else ball_radius
    if not radius > 0.0:
        raise ValueError("ball_radius must be positive")
    fits = bool(np.all(np.asarray(spec.cavity_size, dtype=np.float64) > 2.0 * radius))
    checked = 0
    occupied_count = 0
    if fits:
        centres = _cavity_samples(spec, radius, samples)
        checked = int(centres.shape[0])
        occupied = np.zeros(checked, dtype=bool)
        for part in parts:
            occupied |= points_inside(part, centres)
        occupied_count = int(np.count_nonzero(occupied))
    path = _ball_path(spec, radius)
    blocked_at = None
    for centre in path:
        if any(
            float(distance_to_convex(part, centre[None, :])[0]) < radius
            for part in parts
        ):
            blocked_at = _tuple(centre)
            break
    return OpeningReport(
        ball_radius=radius,
        fits=fits,
        cavity_occupied=1.0 if not fits else occupied_count / checked,
        path_clear=blocked_at is None,
        blocked_at=blocked_at,
        samples=checked,
    )


def _ball_path(spec: ContainerSpec, radius: float) -> FloatArray:
    """Ball centres from just above the opening down to the cavity centre."""
    axis = np.asarray(spec.opening_axis, dtype=np.float64)
    start = np.asarray(spec.opening_center, dtype=np.float64) + axis * (2.0 * radius)
    goal = np.asarray(spec.cavity_center, dtype=np.float64)
    length = float(np.linalg.norm(goal - start))
    steps = max(2, int(math.ceil(length / (radius / 4.0))) + 1)
    return np.linspace(start, goal, steps)


def allow_containable(report: OpeningReport, physics: DropTestResult | None) -> bool:
    """Whether the ``containable`` affordance may be written for a container.

    It takes both the geometric pre-check and a simulated drop test to pass.
    Without the drop test the answer is ``False``, whatever the geometry says.
    """
    return report.passes and physics is not None and physics.passed


# ---------------------------------------------------------------------------
# Convex decomposition
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CoacdOptions:
    """Parameters of one convex decomposition.

    Every field is written into the manifest by
    :meth:`Decomposition.record`.

    Attributes:
        threshold: Concavity threshold at which CoACD stops splitting; smaller
            values give more and tighter pieces.
        max_convex_hull: Largest number of pieces.
        max_ch_vertex: Largest number of vertices per piece.
        resolution: Point-sampling resolution of the surface.
        mcts_nodes: Monte-Carlo tree search nodes per split.
        mcts_iterations: Monte-Carlo tree search iterations per split.
        mcts_max_depth: Deepest split of the search tree.
        pca: Align the mesh to its principal axes first.
        merge: Merge coplanar pieces.
        seed: Random seed handed to CoACD. The same mesh and options give the
            same pieces on the same machine.
        max_faces: Largest input, in faces, handed to CoACD. A bigger mesh is
            decimated first.
        time_limit_s: Wall-clock limit of one decomposition. With a limit the
            work runs in a child process that is killed when it is exceeded;
            ``None`` runs it in-process without any bound.
    """

    threshold: float = 0.05
    max_convex_hull: int = 32
    max_ch_vertex: int = 64
    resolution: int = 1000
    mcts_nodes: int = 20
    mcts_iterations: int = 150
    mcts_max_depth: int = 3
    pca: bool = False
    merge: bool = True
    seed: int = 0
    max_faces: int = 2000
    time_limit_s: float | None = 120.0

    def coacd_kwargs(self) -> dict[str, Any]:
        """Keyword arguments of ``coacd.run_coacd``."""
        return {
            "threshold": self.threshold,
            "max_convex_hull": self.max_convex_hull,
            "max_ch_vertex": self.max_ch_vertex,
            "preprocess_mode": "off",
            "resolution": self.resolution,
            "mcts_nodes": self.mcts_nodes,
            "mcts_iterations": self.mcts_iterations,
            "mcts_max_depth": self.mcts_max_depth,
            "pca": self.pca,
            "merge": self.merge,
            "seed": self.seed,
        }

    def record(self) -> dict[str, Any]:
        """All parameters, for the manifest."""
        return {
            **self.coacd_kwargs(),
            "max_faces": self.max_faces,
            "time_limit_s": self.time_limit_s,
        }


@dataclass(frozen=True)
class Decimation:
    """How a mesh was reduced before decomposition.

    Attributes:
        pitch: Grid pitch of the vertex clustering, in metres.
        faces_in: Faces before decimation.
        faces_out: Faces after decimation.
        rescaled: Whether the decimated mesh was scaled to restore its volume.
        scale: Scale factor applied; ``1.0`` when none.
        volume_ratio: Original volume over decimated volume, before rescaling.
        extent_ratio: Largest extent after rescaling over the original one.
    """

    pitch: float
    faces_in: int
    faces_out: int
    rescaled: bool
    scale: float
    volume_ratio: float
    extent_ratio: float

    def record(self) -> dict[str, Any]:
        """All fields, for the manifest."""
        return {
            "method": "vertex_clustering",
            "pitch": self.pitch,
            "faces_in": self.faces_in,
            "faces_out": self.faces_out,
            "rescaled": self.rescaled,
            "scale": self.scale,
            "volume_ratio": self.volume_ratio,
            "extent_ratio": self.extent_ratio,
        }


@dataclass(frozen=True)
class Decomposition:
    """Result of one convex decomposition.

    Attributes:
        parts: Convex pieces, outward-wound, sorted by content hash.
        options: The parameters used.
        decimation: What was reduced before decomposition, if anything.
        seconds: Wall-clock time of the decomposition itself.
        dropped: Pieces without volume that were discarded.
        volume_ratio: Sum of the piece volumes over the input volume. It is
            slightly above ``1`` where pieces overlap.
    """

    parts: tuple[Mesh, ...]
    options: CoacdOptions
    decimation: Decimation | None
    seconds: float
    dropped: int
    volume_ratio: float

    def record(self) -> dict[str, Any]:
        """Describe how the pieces were obtained, for the manifest.

        The record holds every parameter, so a stored decomposition can be
        compared with a later one; ``piece_hashes`` identify the pieces.
        """
        return {
            "tool": "coacd",
            "options": self.options.record(),
            "decimation": None if self.decimation is None else self.decimation.record(),
            "seconds": self.seconds,
            "pieces": len(self.parts),
            "dropped": self.dropped,
            "piece_vertices": [int(part.vertices.shape[0]) for part in self.parts],
            "piece_hashes": [part.content_hash for part in self.parts],
            "volume_ratio": self.volume_ratio,
        }


#: Vertex clustering starts with a grid pitch of ``extent / 1024`` and doubles
#: it until the face count fits, for at most ten steps.
_CLUSTERING_START = 1024.0
_CLUSTERING_STEPS = 10


def _decimate(mesh: Mesh, max_faces: int) -> tuple[Mesh, Decimation | None]:
    """Reduce ``mesh`` to at most ``max_faces`` faces by vertex clustering.

    Vertices are snapped to a cubic grid and merged. The grid starts ten
    halvings below the mesh's largest extent and is coarsened until the face
    count fits; the first grid that fits and leaves a closed solid wins. The
    reduced mesh is then scaled uniformly, about its centre, to recover the
    volume that the snapping took.

    Raises:
        DecompositionError: No grid of the sequence gives a closed mesh with
            at most ``max_faces`` faces.
    """
    faces_in = int(mesh.faces.shape[0])
    if faces_in <= max_faces:
        return mesh, None
    _, extent = mesh.bounds()
    pitch = float(np.max(np.abs(extent))) / _CLUSTERING_START
    failures: list[str] = []
    decimated: Mesh | None = None
    for _ in range(_CLUSTERING_STEPS):
        try:
            candidate = weld_seams(mesh, pitch)
        except MeshIntegrityError as exc:
            failures.append(f"pitch {pitch:.3g}: {exc}")
        else:
            if candidate.faces.shape[0] <= max_faces:
                report = check_mesh(candidate)
                if report.ok:
                    decimated = candidate
                    break
                failures.append(f"pitch {pitch:.3g}: " + "; ".join(report.issues()))
        pitch *= 2.0
    if decimated is None:
        raise DecompositionError(
            f"could not reduce the mesh to {max_faces} faces by vertex clustering; "
            "raise max_faces" + (f" ({'; '.join(failures)})" if failures else "")
        )
    volume_in, volume_out = mesh.volume(), decimated.volume()
    scale = 1.0
    if volume_in > 0.0 and volume_out > 0.0:
        ratio = volume_in / volume_out
        if 0.5 <= ratio <= 2.0:
            scale = float(ratio ** (1.0 / 3.0))
    centre = decimated.vertices.mean(axis=0)
    to_origin = np.eye(4)
    to_origin[:3, 3] = -centre
    back = np.eye(4)
    back[:3, 3] = centre
    scaling = np.diag([scale, scale, scale, 1.0])
    scaled = decimated.transformed(
        transforms.matmul(back, transforms.matmul(scaling, to_origin))
    )
    _, extent_in = mesh.bounds()
    _, extent_out = scaled.bounds()
    extent_ratio = float(np.max(np.abs(extent_out)) / np.max(np.abs(extent_in)))
    return scaled, Decimation(
        pitch=pitch,
        faces_in=faces_in,
        faces_out=int(scaled.faces.shape[0]),
        rescaled=scale != 1.0,
        scale=scale,
        volume_ratio=(
            float(volume_in / volume_out) if volume_out > 0.0 else float("nan")
        ),
        extent_ratio=extent_ratio,
    )


def _coacd_inprocess(
    mesh: Mesh, options: CoacdOptions
) -> tuple[list[tuple[FloatArray, IndexArray]], float]:
    """Run CoACD in this process. Nothing bounds how long it takes."""
    import coacd  # deferred: the decomposer is optional and native

    coacd.set_log_level("error")
    started = time.perf_counter()
    pieces = coacd.run_coacd(
        coacd.Mesh(
            np.ascontiguousarray(mesh.vertices, dtype=np.float64),
            np.ascontiguousarray(mesh.faces, dtype=np.int32),
        ),
        **options.coacd_kwargs(),
    )
    seconds = time.perf_counter() - started
    return (
        [
            (
                np.ascontiguousarray(vertices, dtype=np.float64).reshape(-1, 3),
                np.ascontiguousarray(faces, dtype=np.int64).reshape(-1, 3),
            )
            for vertices, faces in pieces
        ],
        seconds,
    )


# The worker imports numpy and coacd only: importing this package would load
# Genesis and the rest of the core, which a short job must not pay for.
_COACD_WORKER = """
import json
import sys
import time
from pathlib import Path

import coacd
import numpy as np

job = Path(sys.argv[1])
data = np.load(job / "mesh.npz")
params = json.loads((job / "params.json").read_text(encoding="utf-8"))
coacd.set_log_level("error")
started = time.perf_counter()
pieces = coacd.run_coacd(
    coacd.Mesh(
        np.ascontiguousarray(data["vertices"], dtype=np.float64),
        np.ascontiguousarray(data["faces"], dtype=np.int32),
    ),
    **params,
)
seconds = time.perf_counter() - started
vertex_counts = np.array([len(v) for v, _ in pieces], dtype=np.int64)
face_counts = np.array([len(f) for _, f in pieces], dtype=np.int64)
offsets = np.concatenate([[0], np.cumsum(vertex_counts)[:-1]]).astype(np.int64)
vertices = (
    np.vstack([np.asarray(v, dtype=np.float64) for v, _ in pieces])
    if pieces
    else np.zeros((0, 3), dtype=np.float64)
)
faces = (
    np.vstack(
        [np.asarray(f, dtype=np.int64) + offset for (_, f), offset in zip(pieces, offsets)]
    )
    if pieces
    else np.zeros((0, 3), dtype=np.int64)
)
np.savez(
    job / "pieces.npz",
    vertices=vertices,
    faces=faces,
    vertex_counts=vertex_counts,
    face_counts=face_counts,
)
(job / "meta.json").write_text(json.dumps({"seconds": seconds}), encoding="utf-8")
"""


def _coacd_isolated(
    mesh: Mesh, options: CoacdOptions, time_limit_s: float
) -> tuple[list[tuple[FloatArray, IndexArray]], float]:
    """Run CoACD in a child process that is killed after ``time_limit_s``."""
    with tempfile.TemporaryDirectory(prefix="crs_coacd_") as name:
        job = Path(name)
        np.savez(job / "mesh.npz", vertices=mesh.vertices, faces=mesh.faces)
        (job / "params.json").write_text(
            json.dumps(options.coacd_kwargs()), encoding="utf-8"
        )
        try:
            run_isolated(_COACD_WORKER, job, timeout_s=time_limit_s)
        except IsolationTimeoutError as exc:
            raise DecompositionError(
                f"convex decomposition exceeded {time_limit_s:g} s and was "
                "killed; decimate the mesh or lower mcts_iterations"
            ) from exc
        except IsolationError as exc:
            raise DecompositionError(f"convex decomposition failed: {exc}") from exc
        # The directory vanishes with the ``with`` block, so read every array now.
        with np.load(job / "pieces.npz") as data:
            arrays = {key: data[key] for key in data.files}
        meta = json.loads((job / "meta.json").read_text(encoding="utf-8"))
    vertices = np.ascontiguousarray(arrays["vertices"], dtype=np.float64).reshape(-1, 3)
    faces = np.ascontiguousarray(arrays["faces"], dtype=np.int64).reshape(-1, 3)
    vertex_counts = arrays["vertex_counts"]
    face_counts = arrays["face_counts"]
    vertex_offsets = np.concatenate([[0], np.cumsum(vertex_counts)[:-1]])
    face_offsets = np.concatenate([[0], np.cumsum(face_counts)[:-1]])
    # The worker writes global vertex indices; each piece needs its own.
    pieces = [
        (
            vertices[start : start + int(count)],
            faces[offset : offset + int(face_count)] - start,
        )
        for start, count, offset, face_count in zip(
            vertex_offsets, vertex_counts, face_offsets, face_counts
        )
    ]
    return pieces, float(meta["seconds"])


def _check_options(options: CoacdOptions) -> None:
    """Reject parameters that would make the decomposition unbounded or meaningless."""
    if options.threshold <= 0.0 or options.threshold > 1.0:
        raise ValueError("threshold must lie in (0, 1]")
    if options.max_convex_hull < 1 or options.max_ch_vertex < 4:
        raise ValueError("max_convex_hull must be >= 1 and max_ch_vertex >= 4")
    if options.resolution < 20 or options.mcts_nodes < 1 or options.mcts_iterations < 1:
        raise ValueError("resolution must be >= 20 and the mcts parameters >= 1")
    if options.mcts_max_depth < 1:
        raise ValueError("mcts_max_depth must be >= 1")
    if options.max_faces < 4:
        raise ValueError("max_faces must be >= 4")
    if options.time_limit_s is not None and options.time_limit_s <= 0.0:
        raise ValueError("time_limit_s must be positive or None")


def decompose_convex(mesh: Mesh, options: CoacdOptions | None = None) -> Decomposition:
    """Split a concave closed mesh into overlapping convex pieces with CoACD.

    The input must pass :func:`check_mesh`. A mesh that is not a closed
    manifold makes CoACD remesh it first, into something that can take hours
    to decompose, so such a mesh is refused instead of passed on. Weld the
    seams of an imported mesh with :func:`weld_seams` before calling this.

    With the default options the decomposition runs in a child process and is
    killed after ``time_limit_s``.

    Args:
        mesh: A closed, consistently wound mesh with positive volume.
        options: Parameters; defaults to :class:`CoacdOptions`.

    Returns:
        The convex pieces and a record of how they were obtained.

    Raises:
        MeshIntegrityError: The mesh is not a closed solid.
        DecompositionError: The decomposition failed, timed out or returned a
            piece that is not convex.
        ValueError: An option is out of range.
    """
    chosen = options if options is not None else CoacdOptions()
    _check_options(chosen)
    report = check_mesh(mesh)
    if not report.ok:
        raise MeshIntegrityError(
            "refusing to decompose a mesh that is not a closed solid: "
            + "; ".join(report.issues())
        )
    source, decimation = _decimate(mesh, chosen.max_faces)
    if chosen.time_limit_s is None:
        raw, seconds = _coacd_inprocess(source, chosen)
    else:
        raw, seconds = _coacd_isolated(source, chosen, chosen.time_limit_s)
    if not raw:
        raise DecompositionError("convex decomposition returned no piece")

    extent = float(np.max(np.abs(source.bounds()[1] - source.bounds()[0])))
    parts: list[Mesh] = []
    dropped = 0
    for vertices, faces in raw:
        try:
            part = Mesh(vertices, faces)
        except MeshError as exc:
            raise DecompositionError(
                f"convex decomposition returned an unusable piece: {exc}"
            ) from exc
        if part.volume() <= 0.0:
            dropped += 1
            continue
        if not check_convex(part, tolerance=1e-7 * max(extent, 1e-9)).is_convex:
            raise DecompositionError("convex decomposition returned a non-convex piece")
        parts.append(part)
    if not parts:
        raise DecompositionError("convex decomposition returned only degenerate pieces")
    volume = source.volume()
    return Decomposition(
        parts=tuple(sorted(parts, key=lambda part: part.content_hash)),
        options=chosen,
        decimation=decimation,
        seconds=seconds,
        dropped=dropped,
        volume_ratio=(
            float(sum(part.volume() for part in parts) / volume)
            if volume > 0.0
            else float("nan")
        ),
    )
