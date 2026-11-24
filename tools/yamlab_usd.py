#!/usr/bin/env python3
"""USD geometry loader for the yamlab EFE port.

Reads Isaac/OmniGraph USD files with usd-core (OpenUSD, MIT) and exposes
the pieces the world builder needs:

* visual meshes (``/visuals/**/World/mesh`` prims, transform-composed)
* convex collider pieces (``/colliders/**/World/mesh`` prims; Isaac marks
  each ``physics:approximation = convexHull`` — every piece is one hull)
* mass properties: PhysX computes the rigid body's mass from the hull
  volumes at the default density (Isaac 1000 kg/m3); we reproduce that
  (volume via scipy ConvexHull, inertia as the parallel-axis sum of
  per-hull bounding-box inertias — structural fidelity, noted in meta)

Run inside ``.usdvenv`` (usd-core + numpy + scipy only; no project deps).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

ISAAC_DEFAULT_DENSITY = 1000.0  # kg/m3


@dataclass
class MeshPiece:
    name: str
    vertices: np.ndarray  # (N, 3) world-frame (within the asset stage)
    triangles: np.ndarray  # (M, 3) int
    collider: bool


@dataclass
class AssetGeometry:
    visuals: list[MeshPiece] = field(default_factory=list)
    colliders: list[MeshPiece] = field(default_factory=list)
    mass: float = 0.0
    com: np.ndarray = field(default_factory=lambda: np.zeros(3))
    inertia_diag: np.ndarray = field(default_factory=lambda: np.zeros(3))

    @property
    def size(self) -> np.ndarray:
        all_v = [p.vertices for p in self.colliders] or [
            p.vertices for p in self.visuals
        ]
        if not all_v:
            return np.zeros(3)
        v = np.concatenate(all_v)
        return v.max(axis=0) - v.min(axis=0)


def _mesh_faces(mesh) -> np.ndarray:
    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=np.int64)
    indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int64)
    if counts.size == 0 or indices.size == 0:
        return np.zeros((0, 3), dtype=np.int64)
    tris: list[np.ndarray] = []
    cursor = 0
    for c in counts:
        face = indices[cursor : cursor + c]
        cursor += c
        if c < 3:
            continue
        # fan triangulation (convex pieces in practice)
        for k in range(1, c - 1):
            tris.append(face[[0, k, k + 1]])
    if not tris:
        return np.zeros((0, 3), dtype=np.int64)
    return np.stack(tris)


def load_usd_geometry(path: str) -> AssetGeometry:
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(path))
    geom = AssetGeometry()
    index = 0
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        xf = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(
            Usd.TimeCode.Default()
        )
        pts = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
        if pts.size == 0:
            continue
        pts = np.c_[pts, np.ones(len(pts))] @ np.asarray(xf).T
        verts = pts[:, :3]
        tris = _mesh_faces(mesh)
        piece = MeshPiece(
            name=f"{prim.GetName()}_{index}",
            vertices=verts,
            triangles=tris,
            collider="/colliders/" in str(prim.GetPath()),
        )
        index += 1
        (geom.colliders if piece.collider else geom.visuals).append(piece)
    finalize_mass(geom)
    return geom


def _hull_volume_inertia(verts: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Convex-hull volume, centroid and bbox inertia (about the centroid)."""
    from scipy.spatial import ConvexHull, QhullError

    if len(verts) < 4:
        return 0.0, verts.mean(axis=0) if len(verts) else np.zeros(3), np.zeros(3)
    try:
        hull = ConvexHull(verts)
        volume = float(hull.volume)
        hv = hull.points[hull.vertices]
    except QhullError:
        # degenerate (flat/tiny) piece: fall back to its bounding box
        lo, hi = verts.min(axis=0), verts.max(axis=0)
        dims = np.maximum(hi - lo, 1e-9)
        volume = float(dims.prod())
        hv = verts
    centroid = hv.mean(axis=0)
    lo, hi = hv.min(axis=0), hv.max(axis=0)
    dims = np.maximum(hi - lo, 1e-6)
    # bbox inertia about its centre, unit density
    ixx = (dims[1] ** 2 + dims[2] ** 2) / 12.0
    iyy = (dims[0] ** 2 + dims[2] ** 2) / 12.0
    izz = (dims[0] ** 2 + dims[1] ** 2) / 12.0
    return volume, centroid, np.array([ixx, iyy, izz])


def finalize_mass(geom: AssetGeometry, density: float = ISAAC_DEFAULT_DENSITY) -> None:
    pieces = geom.colliders or geom.visuals
    total_m = 0.0
    weighted_c = np.zeros(3)
    i_com = np.zeros(3)
    for piece in pieces:
        if len(piece.vertices) < 4:
            continue
        volume, centroid, i_diag = _hull_volume_inertia(piece.vertices)
        m = density * volume
        total_m += m
        weighted_c += m * centroid
        i_com += m * i_diag  # about common origin; shifted below
    if total_m <= 0:
        geom.mass = 0.0
        geom.com = np.zeros(3)
        geom.inertia_diag = np.zeros(3)
        return
    com = weighted_c / total_m
    # shift inertia to COM (parallel axis): I_com = I_origin - m * |r|^2 terms
    # recompute properly per piece
    i_total = np.zeros(3)
    for piece in pieces:
        if len(piece.vertices) < 4:
            continue
        volume, centroid, i_diag = _hull_volume_inertia(piece.vertices)
        m = density * volume
        d = centroid - com
        # axis terms: Ixx -= m*(dy^2+dz^2) etc. (steiner, subtract origin offset)
        i_total[0] += m * i_diag[0] + m * (d[1] ** 2 + d[2] ** 2)
        i_total[1] += m * i_diag[1] + m * (d[0] ** 2 + d[2] ** 2)
        i_total[2] += m * i_diag[2] + m * (d[0] ** 2 + d[1] ** 2)
    geom.mass = float(total_m)
    geom.com = com
    geom.inertia_diag = i_total


if __name__ == "__main__":
    import sys

    g = load_usd_geometry(sys.argv[1])
    print(f"visuals={len(g.visuals)} colliders={len(g.colliders)}")
    print(f"mass={g.mass:.4f} kg com={g.com.round(4)} size={g.size.round(4)}")
    print(f"inertia_diag={g.inertia_diag.round(6)}")
