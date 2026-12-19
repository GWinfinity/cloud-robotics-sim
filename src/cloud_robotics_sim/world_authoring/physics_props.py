"""Mass properties of solids: volume, centre of mass and inertia tensor.

The volume integrals of a closed triangle mesh are exact, by the divergence
theorem. A part made of convex pieces that merely touch is the exact sum of
its pieces. Pieces that overlap, as those of a convex decomposition do, would
count the overlap twice; such a union is integrated on a voxel grid instead,
and ``manifold3d`` can cross-check that result with an exact boolean union.

Frames follow the rest of the package: metres, kilograms, right-handed, and
the inertia tensor is taken about the centre of mass in the part's own frame.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from functools import reduce
from operator import add
from typing import Any

import numpy as np
from numpy.typing import NDArray

from cloud_robotics_sim.world_authoring.collision import (
    aabb_overlap,
    check_convex,
    check_mesh,
    convex_intersection,
    points_inside,
)
from cloud_robotics_sim.world_authoring.errors import WorldAuthoringError
from cloud_robotics_sim.world_authoring.geometry import Mesh, PartGeometry

FloatArray = NDArray[np.float64]

__all__ = [
    "DEFAULT_DENSITY",
    "MATERIAL_DENSITIES",
    "Density",
    "DensitySource",
    "InertiaError",
    "InertiaReport",
    "MassProperties",
    "MassPropertiesError",
    "SolidPiece",
    "check_inertia",
    "combined_mass_properties",
    "cross_check_with_manifold",
    "manifold_union_mass_properties",
    "part_mass_properties",
    "resolve_density",
    "solid_integrals",
    "solid_mass_properties",
]


class MassPropertiesError(WorldAuthoringError):
    """Mass properties cannot be computed for a solid."""


class InertiaError(MassPropertiesError):
    """An inertia tensor is not that of a physical body."""


class DensitySource(StrEnum):
    """Where the density of a solid comes from.

    ``density_prior`` is a value an author chose, ``catalog`` a handbook value
    looked up by material, ``measured`` a value obtained from a real object
    and ``assumed`` the default for a material nobody named.
    """

    DENSITY_PRIOR = "density_prior"
    MEASURED = "measured"
    CATALOG = "catalog"
    ASSUMED = "assumed"


@dataclass(frozen=True)
class Density:
    """Density of a solid in kg/m^3 and where it comes from.

    Attributes:
        value: Density in kg/m^3.
        source: Provenance of the value.
        material: Name of the material it was looked up under, if any.
    """

    value: float
    source: DensitySource
    material: str | None = None

    def __post_init__(self) -> None:
        """Refuse a density that is not finite and positive, or a catalog one without a material."""
        if not math.isfinite(self.value) or self.value <= 0.0:
            raise MassPropertiesError(
                f"density must be finite and positive, got {self.value}"
            )
        if self.source is DensitySource.CATALOG and not self.material:
            raise MassPropertiesError(
                "a catalog density needs the name of its material"
            )

    def record(self) -> dict[str, Any]:
        """Provenance of the density, for ``physics.json``."""
        return {
            "value_kg_m3": self.value,
            "source": self.source.value,
            "material": self.material,
        }


#: Density of a part whose material nobody named: a generic polymer.
DEFAULT_DENSITY = Density(1000.0, DensitySource.ASSUMED, "generic_polymer")

#: Typical solid densities at room temperature, in kg/m^3, from engineering
#: hand-books. They describe the material itself; a real object that is moulded
#: hollow weighs less than its outer shape suggests.
MATERIAL_DENSITIES: dict[str, Density] = {
    material: Density(value, DensitySource.CATALOG, material)
    for material, value in (
        ("abs", 1050.0),
        ("polypropylene", 950.0),
        ("pvc", 1400.0),
        ("rubber", 1100.0),
        ("pine", 500.0),
        ("oak", 750.0),
        ("aluminium", 2700.0),
        ("steel", 7850.0),
        ("glass", 2500.0),
        ("porcelain", 2400.0),
    )
}

DensityLookup = Callable[[str], Density | None]


def resolve_density(
    material_ref: str | None = None,
    density_kg_m3: float | None = None,
    *,
    lookup: DensityLookup | None = None,
) -> Density:
    """Decide the density of a solid and record where it came from.

    An explicit ``density_kg_m3`` wins. Otherwise the material is looked up in
    the built-in catalog, then by ``lookup`` (an adapter to a material
    library), and a material that nobody knows falls back to
    :data:`DEFAULT_DENSITY`, declared ``assumed``.

    Args:
        material_ref: Name of the material, or ``None``.
        density_kg_m3: Density given by the author, in kg/m^3.
        lookup: Extra material lookup, tried after the catalog.

    Raises:
        MassPropertiesError: ``density_kg_m3`` is not finite and positive.
    """
    if density_kg_m3 is not None:
        return Density(float(density_kg_m3), DensitySource.DENSITY_PRIOR)
    if material_ref is not None:
        found = MATERIAL_DENSITIES.get(material_ref)
        if found is None and lookup is not None:
            found = lookup(material_ref)
        if found is not None:
            return found
        # a material nobody knows: the default density, under the name asked for
        return Density(DEFAULT_DENSITY.value, DensitySource.ASSUMED, material_ref)
    return DEFAULT_DENSITY


@dataclass(frozen=True)
class SolidPiece:
    """One closed solid and the material it is made of.

    Attributes:
        mesh: A closed, consistently wound mesh with positive volume.
        density: Density of the solid.
        name: Label used in error messages.
    """

    mesh: Mesh
    density: Density = DEFAULT_DENSITY
    name: str = "piece"


# ---------------------------------------------------------------------------
# Exact integrals
# ---------------------------------------------------------------------------


def solid_integrals(mesh: Mesh) -> tuple[float, FloatArray, FloatArray]:
    """Exact volume integrals of a closed mesh, taken about its vertex centroid.

    The mesh is split into signed tetrahedra with a common apex and each one is
    integrated in closed form. The result is exact for any closed, outward-wound
    mesh, convex or not.

    Args:
        mesh: A closed, consistently wound mesh with positive volume.

    Returns:
        The volume, ``∫ x dV`` and ``∫ x xᵀ dV``, all three about the
        centroid of the vertices.

    Raises:
        MassPropertiesError: The mesh is not a closed solid.
    """
    report = check_mesh(mesh)
    if not report.ok:
        raise MassPropertiesError(
            "mass properties need a closed solid: " + "; ".join(report.issues())
        )
    reference = mesh.vertices.mean(axis=0)
    triangles = (mesh.vertices - reference)[mesh.faces]
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    weights = np.einsum("ij,ij->i", a, np.cross(b, c)) / 6.0
    volume = float(weights.sum())
    if volume <= 0.0:
        raise MassPropertiesError(f"solid has no positive volume: {volume:.6g}")
    corner_sum = a + b + c
    first = np.einsum("i,ij->j", weights, corner_sum) / 4.0
    second = np.einsum("i,ij,ik->jk", weights, corner_sum, corner_sum)
    for corner in (a, b, c):
        second += np.einsum("i,ij,ik->jk", weights, corner, corner)
    second /= 20.0
    return volume, first, second


def _in_frame(
    first: FloatArray, second: FloatArray, volume: float, origin: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """Express first and second moments in a parallel frame.

    ``origin`` is the origin of the target frame, given in the frame the
    moments are currently expressed in.
    """
    moved_first = first - volume * origin
    moved_second = (
        second
        - np.outer(origin, first)
        - np.outer(first, origin)
        + volume * np.outer(origin, origin)
    )
    return moved_first, moved_second


# ---------------------------------------------------------------------------
# Inertia checks
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class InertiaReport:
    """Verdict of :func:`check_inertia`.

    Attributes:
        principal: Eigenvalues of the tensor, ascending.
        ok: Whether the tensor belongs to a physical body.
        issues: What is wrong with it, empty when it passes.
    """

    principal: tuple[float, float, float]
    ok: bool
    issues: list[str] = field(default_factory=list)


def check_inertia(matrix: FloatArray, *, relative: float = 1e-6) -> InertiaReport:
    """Check that ``matrix`` is a physically possible inertia tensor.

    A body's inertia tensor is symmetric and positive definite, and its
    principal moments satisfy the triangle inequality ``I1 + I2 >= I3``: a thin
    plate has ``I3 = I1 + I2`` exactly, so the inequality is checked with a
    small relative tolerance for round-off.

    Args:
        matrix: The tensor as a 3x3 array.
        relative: Tolerance, relative to the largest principal moment.
    """
    if matrix.shape != (3, 3) or not np.all(np.isfinite(matrix)):
        return InertiaReport(
            (math.nan, math.nan, math.nan), False, ["not a finite 3x3 tensor"]
        )
    issues: list[str] = []
    scale = float(np.abs(matrix).max())
    if scale > 0.0 and np.abs(matrix - matrix.T).max() > relative * scale:
        issues.append("not symmetric")
    eigenvalues = np.linalg.eigvalsh((matrix + matrix.T) / 2.0)
    low, middle, high = sorted(float(value) for value in eigenvalues)
    if low <= 0.0:
        issues.append(f"not positive definite, smallest principal moment {low:.6g}")
    elif low + middle < high * (1.0 - relative):
        issues.append(
            f"principal moments break the triangle inequality: {low:.6g} + "
            f"{middle:.6g} < {high:.6g}"
        )
    return InertiaReport((low, middle, high), not issues, issues)


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MassProperties:
    """Mass, centre of mass and inertia of one solid.

    Attributes:
        mass: Mass in kg.
        center_of_mass: Centre of mass in the part's frame, in metres.
        inertia: Inertia tensor about the centre of mass, in the part's frame,
            in kg·m², as three rows.
        volume: Volume of the solid in m³, before weighting by density.
        method: ``exact`` for a summed integral, ``voxel_union`` for a grid
            integration, ``manifold_union`` for a boolean union.
        notes: How the result was obtained: density provenance, overlapping
            pairs, grid resolution.
    """

    mass: float
    center_of_mass: tuple[float, float, float]
    inertia: tuple[tuple[float, float, float], ...]
    volume: float
    method: str
    notes: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Refuse a mass that is not positive and an inertia that is not physically possible."""
        report = check_inertia(self.inertia_matrix())
        if not report.ok:
            raise InertiaError("; ".join(report.issues))
        if not math.isfinite(self.mass) or self.mass <= 0.0:
            raise InertiaError(f"mass must be finite and positive, got {self.mass:.6g}")

    def inertia_matrix(self) -> FloatArray:
        """The inertia tensor as a 3x3 array."""
        return np.array(self.inertia, dtype=np.float64)

    def about(self, origin: tuple[float, float, float]) -> FloatArray:
        """Inertia tensor about a frame origin parallel to the part's frame.

        ``origin`` is expressed in the part's frame; the result follows the
        parallel axis theorem.
        """
        offset = np.asarray(self.center_of_mass, dtype=np.float64) - np.asarray(origin)
        return self.inertia_matrix() + self.mass * (
            float(offset @ offset) * np.eye(3) - np.outer(offset, offset)
        )

    def urdf_inertia(self) -> dict[str, float]:
        """The six independent components of the tensor, named as in URDF."""
        matrix = self.inertia_matrix()
        return {
            "ixx": float(matrix[0, 0]),
            "ixy": float(matrix[0, 1]),
            "ixz": float(matrix[0, 2]),
            "iyy": float(matrix[1, 1]),
            "iyz": float(matrix[1, 2]),
            "izz": float(matrix[2, 2]),
        }

    def record(self) -> dict[str, Any]:
        """The properties and their provenance, for ``physics.json``."""
        return {
            "mass": self.mass,
            "center_of_mass": list(self.center_of_mass),
            "inertia": self.urdf_inertia(),
            "volume": self.volume,
            "method": self.method,
            **self.notes,
        }


def _properties(
    mass: float,
    first: FloatArray,
    second: FloatArray,
    volume: float,
    method: str,
    notes: dict[str, Any],
    reference: FloatArray | None = None,
) -> MassProperties:
    """Turn density-weighted volume integrals into properties.

    The integrals are expressed about ``reference``, a point of the part
    frame. The inertia is taken about the centre of mass before anything is
    moved to the part frame, so a part far from the origin loses no precision.
    """
    if not math.isfinite(mass) or mass <= 0.0:
        raise MassPropertiesError(f"solid has no positive mass: {mass:.6g}")
    origin = (
        np.zeros(3) if reference is None else np.asarray(reference, dtype=np.float64)
    )
    centre = first / mass
    about_reference = np.trace(second) * np.eye(3) - second
    inertia = about_reference - mass * (
        float(centre @ centre) * np.eye(3) - np.outer(centre, centre)
    )
    inertia = (inertia + inertia.T) / 2.0
    centre = centre + origin
    # a symmetric part comes out of the integrals with round-off in place of
    # zeros; snap it, so the same part gives the same numbers on every platform
    inertia[np.abs(inertia) < _ZERO_INERTIA * float(np.abs(inertia).max())] = 0.0
    centre[np.abs(centre) < _ZERO_LENGTH] = 0.0
    return MassProperties(
        mass=mass,
        center_of_mass=(float(centre[0]), float(centre[1]), float(centre[2])),
        inertia=tuple((float(row[0]), float(row[1]), float(row[2])) for row in inertia),
        volume=volume,
        method=method,
        notes=notes,
    )


def _weighted(
    pieces: Sequence[SolidPiece],
) -> tuple[float, FloatArray, FloatArray, float, FloatArray]:
    """Exact sum of the integrals of solids that do not overlap.

    The integrals are expressed about the mean of the pieces' centroids.
    """
    centroids = [piece.mesh.vertices.mean(axis=0) for piece in pieces]
    reference = np.mean(centroids, axis=0)
    mass, volume = 0.0, 0.0
    first = np.zeros(3)
    second = np.zeros((3, 3))
    for piece, centroid in zip(pieces, centroids):
        piece_volume, piece_first, piece_second = solid_integrals(piece.mesh)
        # each integral was taken about the piece's own centroid
        piece_first, piece_second = _in_frame(
            piece_first, piece_second, piece_volume, reference - centroid
        )
        mass += piece.density.value * piece_volume
        volume += piece_volume
        first += piece.density.value * piece_first
        second += piece.density.value * piece_second
    return mass, first, second, volume, reference


def solid_mass_properties(
    mesh: Mesh, density: Density | float = DEFAULT_DENSITY
) -> MassProperties:
    """Mass properties of one closed solid.

    Args:
        mesh: A closed, consistently wound mesh with positive volume.
        density: Its density, in kg/m³.

    Raises:
        MassPropertiesError: The mesh is not a closed solid.
    """
    chosen = (
        density
        if isinstance(density, Density)
        else Density(float(density), DensitySource.DENSITY_PRIOR)
    )
    piece = SolidPiece(mesh, chosen)
    mass, first, second, volume, reference = _weighted([piece])
    return _properties(
        mass, first, second, volume, "exact", {"density": chosen.record()}, reference
    )


# ---------------------------------------------------------------------------
# Unions
# ---------------------------------------------------------------------------


def _overlapping_pairs(
    meshes: Sequence[Mesh], tolerance: float
) -> list[tuple[int, int]]:
    """Indices of pairs of convex meshes that share volume, not just a face."""
    lowers = np.vstack([mesh.bounds()[0] for mesh in meshes])
    extent = np.vstack([mesh.bounds()[1] for mesh in meshes]).max(axis=0) - lowers.min(
        axis=0
    )
    touch = tolerance * max(float(np.max(np.abs(extent))), 1e-9)
    pairs: list[tuple[int, int]] = []
    for i, first in enumerate(meshes):
        for j in range(i + 1, len(meshes)):
            second = meshes[j]
            if not aabb_overlap(first, second, tolerance=touch):
                continue
            report = convex_intersection(first, second, tolerance=touch)
            if report.depth is not None and report.depth > touch:
                pairs.append((i, j))
    return pairs


def _bounds(pieces: Sequence[SolidPiece]) -> tuple[FloatArray, FloatArray]:
    """Axis-aligned bounds of the union of ``pieces``."""
    lowers = np.vstack([piece.mesh.bounds()[0] for piece in pieces])
    uppers = np.vstack([piece.mesh.bounds()[1] for piece in pieces])
    return lowers.min(axis=0), uppers.max(axis=0)


#: Voxel centres evaluated at once, chosen to keep the plane tests near 4 MB.
_CHUNK_VALUES = 500_000
#: Tensor components below this fraction of the largest one are round-off.
_ZERO_INERTIA = 1e-12
#: Centre-of-mass components below this distance, in metres, are round-off.
_ZERO_LENGTH = 1e-12


def _mark_inside(
    piece: SolidPiece,
    lower: FloatArray,
    pitch: float,
    counts: NDArray[np.int64],
    occupied: NDArray[np.bool_],
) -> None:
    """Flag the voxels whose centre lies inside ``piece``.

    Only the block of voxels whose centres can lie inside the piece's bounding
    box is visited.
    """
    piece_lower, piece_upper = piece.mesh.bounds()
    # cell i has its centre at lower + (i + 1/2) * pitch: keep the indices
    # whose centre lies between the piece's bounds
    low = (piece_lower - lower) / pitch - 0.5
    high = (piece_upper - lower) / pitch - 0.5
    first = np.maximum(np.ceil(low).astype(np.int64), 0)
    last = np.minimum(np.floor(high).astype(np.int64) + 1, counts)
    if np.any(last <= first):
        return
    planes = max(int(piece.mesh.faces.shape[0]), 1)
    rows = int(last[1] - first[1]) * int(last[2] - first[2])
    per_chunk = max(1, _CHUNK_VALUES // max(planes * rows, 1))
    for start in range(int(first[0]), int(last[0]), per_chunk):
        stops = min(start + per_chunk, int(last[0]))
        grid = np.stack(
            np.meshgrid(
                np.arange(start, stops),
                np.arange(first[1], last[1]),
                np.arange(first[2], last[2]),
                indexing="ij",
            ),
            axis=-1,
        ).reshape(-1, 3)
        centres = lower + (grid + 0.5) * pitch
        inside = points_inside(piece.mesh, centres)
        hit = grid[inside]
        occupied[hit[:, 0], hit[:, 1], hit[:, 2]] = True


def _voxel_union(
    pieces: Sequence[SolidPiece], resolution: int
) -> tuple[float, FloatArray, FloatArray, float, FloatArray, dict[str, Any]]:
    """Integrate the union of overlapping solids on a regular grid.

    Each voxel whose centre lies inside a piece belongs wholly to that piece.
    Where pieces of different densities overlap, the earlier piece wins. The
    integrals are expressed about the lower corner of the grid.
    """
    lower, upper = _bounds(pieces)
    extent = upper - lower
    pitch = float(np.max(np.abs(extent))) / resolution
    if not pitch > 0.0:
        raise MassPropertiesError("the solids have no extent")
    counts = np.ceil(np.abs(extent) / pitch).astype(np.int64) + 1
    shape = tuple(int(count) for count in counts)
    mass, volume = 0.0, 0.0
    first = np.zeros(3)
    second = np.zeros((3, 3))
    taken = np.zeros(shape, dtype=bool)
    cube = pitch**3
    for piece in pieces:
        occupied = np.zeros(shape, dtype=bool)
        _mark_inside(piece, lower, pitch, counts, occupied)
        occupied &= ~taken
        taken |= occupied
        index = np.argwhere(occupied)
        if index.shape[0] == 0:
            continue
        centres = (index + 0.5) * pitch
        cell_mass = piece.density.value * cube
        piece_volume = cube * index.shape[0]
        volume += piece_volume
        mass += cell_mass * index.shape[0]
        first += cell_mass * centres.sum(axis=0)
        # second moments of a cube about its own centre: V * pitch^2 / 12 on the diagonal
        second += cell_mass * (
            np.einsum("ni,nj->ij", centres, centres)
            + np.eye(3) * pitch**2 / 12.0 * index.shape[0]
        )
    notes = {"resolution": resolution, "voxel_pitch_m": pitch}
    return mass, first, second, volume, lower, notes


def combined_mass_properties(
    pieces: Sequence[SolidPiece], *, resolution: int = 128
) -> MassProperties:
    """Mass properties of a part made of several closed solids.

    Pieces that only touch are summed exactly. As soon as two convex pieces
    share volume, the union is integrated on a voxel grid with ``resolution``
    cells along its largest extent, so the overlap is counted once.

    Whether non-convex pieces overlap cannot be decided without a boolean
    engine. They are summed exactly and the result says so in its notes;
    decompose them with :func:`~cloud_robotics_sim.world_authoring.collision.decompose_convex`
    first when that matters.

    Args:
        pieces: Closed, outward-wound solids.
        resolution: Cells along the largest extent of the union.

    Raises:
        MassPropertiesError: There is no piece, a piece is not a closed solid,
            or the resolution is below 8.
    """
    if not pieces:
        raise MassPropertiesError("the part has no solid")
    if resolution < 8:
        raise MassPropertiesError("resolution must be at least 8")
    for piece in pieces:
        solid_integrals(piece.mesh)  # rejects anything that is not a closed solid
    densities = [piece.density.record() for piece in pieces]
    convex = [check_convex(piece.mesh).is_convex for piece in pieces]
    if len(pieces) > 1 and not all(convex):
        unchecked = [piece.name for piece, ok in zip(pieces, convex) if not ok]
        mass, first, second, volume, reference = _weighted(pieces)
        return _properties(
            mass,
            first,
            second,
            volume,
            "exact",
            {"density": densities, "overlap": "unchecked", "non_convex": unchecked},
            reference,
        )
    pairs = _overlapping_pairs([piece.mesh for piece in pieces], 1e-6)
    if not pairs:
        mass, first, second, volume, reference = _weighted(pieces)
        return _properties(
            mass, first, second, volume, "exact", {"density": densities}, reference
        )
    mass, first, second, volume, reference, notes = _voxel_union(pieces, resolution)
    notes.update(
        {"density": densities, "overlapping_pairs": [list(pair) for pair in pairs]}
    )
    return _properties(mass, first, second, volume, "voxel_union", notes, reference)


def part_mass_properties(
    geometry: PartGeometry,
    *,
    material_ref: str | None = None,
    density_kg_m3: float | None = None,
    resolution: int = 128,
    lookup: DensityLookup | None = None,
) -> MassProperties:
    """Mass properties of a part of a ``ProgramAST``.

    The collision pieces are the solid; a part without collision geometry falls
    back to its visual meshes.

    Args:
        geometry: Tessellated geometry of the part.
        material_ref: Name of the material of the part.
        density_kg_m3: Density of the part, overriding the material.
        resolution: Voxel resolution when pieces overlap.
        lookup: Extra material lookup.

    Raises:
        MassPropertiesError: The part has no geometry.
    """
    meshes = geometry.collision or geometry.visual
    if not meshes:
        raise MassPropertiesError("the part has no geometry")
    density = resolve_density(material_ref, density_kg_m3, lookup=lookup)
    pieces = [SolidPiece(mesh, density) for mesh in meshes]
    return combined_mass_properties(pieces, resolution=resolution)


# ---------------------------------------------------------------------------
# Exact boolean union (manifold3d)
# ---------------------------------------------------------------------------


def _to_manifold(mesh: Mesh) -> Any:
    import manifold3d  # deferred: the exact boolean engine is an optional extra

    return manifold3d.Manifold(
        manifold3d.Mesh(
            vert_properties=np.asarray(mesh.vertices, dtype=np.float32),
            tri_verts=np.asarray(mesh.faces, dtype=np.uint32),
        )
    )


def _from_manifold(solid: Any) -> Mesh:
    result = solid.to_mesh()
    return Mesh(
        np.ascontiguousarray(
            np.asarray(result.vert_properties)[:, :3], dtype=np.float64
        ),
        np.ascontiguousarray(np.asarray(result.tri_verts), dtype=np.int64),
    )


def manifold_union_mass_properties(pieces: Sequence[SolidPiece]) -> MassProperties:
    """Mass properties of the boolean union of pieces of one density.

    This is the exact reference for :func:`combined_mass_properties`. It needs
    the optional ``manifold3d`` package.

    Raises:
        MassPropertiesError: There is no piece, the pieces do not share one
            density, or ``manifold3d`` is not installed.
    """
    if not pieces:
        raise MassPropertiesError("the part has no solid")
    density = pieces[0].density
    if any(piece.density.value != density.value for piece in pieces):
        raise MassPropertiesError("a boolean union needs one density for every piece")
    try:
        import manifold3d  # noqa: F401 - presence check
    except ImportError as exc:
        raise MassPropertiesError(
            "the exact boolean union needs the manifold3d package (fracture extra)"
        ) from exc
    union = reduce(add, [_to_manifold(piece.mesh) for piece in pieces])
    mass, first, second, volume, reference = _weighted(
        [SolidPiece(_from_manifold(union), density)]
    )
    return _properties(
        mass,
        first,
        second,
        volume,
        "manifold_union",
        {"density": density.record()},
        reference,
    )


def cross_check_with_manifold(
    properties: MassProperties, pieces: Sequence[SolidPiece]
) -> dict[str, float]:
    """Relative differences between ``properties`` and the exact boolean union.

    Returns:
        ``mass`` and ``volume`` as relative errors, ``center_of_mass`` as the
        distance in metres, ``inertia`` as the largest relative difference of
        the six independent components.
    """
    reference = manifold_union_mass_properties(pieces)
    exact = reference.inertia_matrix()
    ours = properties.inertia_matrix()
    scale = float(np.abs(exact).max())
    return {
        "mass": abs(properties.mass - reference.mass) / reference.mass,
        "volume": abs(properties.volume - reference.volume) / reference.volume,
        "center_of_mass": float(
            np.linalg.norm(
                np.asarray(properties.center_of_mass)
                - np.asarray(reference.center_of_mass)
            )
        ),
        "inertia": float(np.abs(ours - exact).max() / scale) if scale > 0.0 else 0.0,
    }
