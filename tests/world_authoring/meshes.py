"""Hand-built meshes for the collision and physics tests.

Every mesh here is a closed solid whose triangles are wound counter-clockwise
seen from outside, with a volume or centre of mass known in closed form, so
the tests compare against exact numbers rather than against another library.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from cloud_robotics_sim.world_authoring.geometry import Mesh

FloatArray = NDArray[np.float64]
IndexArray = NDArray[np.int64]


def box(
    size: tuple[float, float, float],
    center: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> Mesh:
    """Axis-aligned box of full extents ``size`` centred on ``center``."""
    half = np.asarray(size, dtype=np.float64) / 2.0
    corners = np.array(
        [[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1]], dtype=np.float64
    )
    bottom = corners * half + np.asarray(center)
    top = bottom.copy()
    top[:, 2] += size[2]
    vertices = np.vstack([bottom, top])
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


def _prism(points: FloatArray, depth: float) -> Mesh:
    """Extrude a counter-clockwise convex polygon from ``z = 0`` to ``z = depth``."""
    count = points.shape[0]
    bottom = np.column_stack([points, np.zeros(count)])
    top = bottom.copy()
    top[:, 2] = depth
    index = np.arange(count)
    following = (index + 1) % count
    faces = [
        np.stack(
            [np.full(count, 2 * count + 1), count + index, count + following], axis=1
        ),
        np.stack([np.full(count, 2 * count), following, index], axis=1),
        np.stack([index, following, count + following], axis=1),
        np.stack([index, count + following, count + index], axis=1),
    ]
    vertices = np.vstack(
        [
            bottom,
            top,
            bottom.mean(axis=0, keepdims=True),
            top.mean(axis=0, keepdims=True),
        ]
    )
    return Mesh(vertices, np.vstack(faces))


def cylinder(radius: float, height: float, segments: int = 32) -> Mesh:
    """Regular ``segments``-gonal prism along ``+z`` from ``z = 0`` to ``z = height``.

    Its volume is the polygon's area times ``height``.
    """
    angles = 2.0 * np.pi * np.arange(segments) / segments
    points = np.column_stack([radius * np.cos(angles), radius * np.sin(angles)])
    return _prism(points, height)


L_POINTS = np.array(
    [[0.0, 0.0], [2.0, 0.0], [2.0, 1.0], [1.0, 1.0], [1.0, 2.0], [0.0, 2.0]]
)
L_CAPS = ((0, 1, 3), (1, 2, 3), (0, 3, 5), (3, 4, 5))


def l_prism(depth: float = 0.5) -> Mesh:
    """Concave L-shaped prism of volume ``3 * depth``; a single closed shell."""
    count = len(L_POINTS)
    bottom = np.column_stack([L_POINTS, np.zeros(count)])
    top = bottom.copy()
    top[:, 2] = depth
    index = np.arange(count)
    following = (index + 1) % count
    caps = np.array(L_CAPS, dtype=np.int64)
    faces = [
        caps + count,  # top, counter-clockwise seen from +z
        caps[:, [0, 2, 1]],  # bottom
        np.stack([index, following, count + following], axis=1),
        np.stack([index, count + following, count + index], axis=1),
    ]
    return Mesh(np.vstack([bottom, top]), np.vstack(faces))


def open_box(outer: tuple[float, float, float], wall: float) -> Mesh:
    """Hollow box open at the top: a single closed shell around a cavity.

    The box stands on ``z = 0`` with outer full extents ``outer``; the cavity
    has the extents ``(outer[0] - 2 wall, outer[1] - 2 wall, outer[2] - wall)``
    and starts at ``z = wall``.
    """
    ox, oy = outer[0] / 2.0, outer[1] / 2.0
    height = outer[2]
    ix, iy = ox - wall, oy - wall
    ring = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], dtype=np.float64)
    outer_bottom = np.column_stack([ring * (ox, oy), np.zeros(4)])
    outer_top = outer_bottom.copy()
    outer_top[:, 2] = height
    inner_top = np.column_stack([ring * (ix, iy), np.full(4, height)])
    inner_bottom = inner_top.copy()
    inner_bottom[:, 2] = wall
    vertices = np.vstack([outer_bottom, outer_top, inner_top, inner_bottom])
    index = np.arange(4)
    following = (index + 1) % 4
    faces = [
        np.array([[0, 2, 1], [0, 3, 2]], dtype=np.int64),  # bottom, normal -z
        np.stack([index, following, 4 + following], axis=1),  # outer wall
        np.stack([index, 4 + following, 4 + index], axis=1),
        np.stack([4 + index, 4 + following, 8 + following], axis=1),  # rim, normal +z
        np.stack([4 + index, 8 + following, 8 + index], axis=1),
        np.stack(
            [8 + index, 12 + following, 12 + index], axis=1
        ),  # inner wall, into the cavity
        np.stack([8 + index, 8 + following, 12 + following], axis=1),
        np.array(
            [[12, 13, 14], [12, 14, 15]], dtype=np.int64
        ),  # cavity floor, normal +z
    ]
    return Mesh(vertices, np.vstack(faces))


def slab_cup(size: tuple[float, float, float], wall: float) -> list[Mesh]:
    """The same hollow box built from five convex slabs: floor and four walls.

    This is how a container is represented in a ``ProgramAST``: one convex
    piece per wall, with the opening left free on purpose.
    """
    sx, sy, sz = size
    t = wall
    return [
        box((sx, sy, t), center=(0.0, 0.0, t / 2.0)),
        box((sx, t, sz - t), center=(0.0, -(sy - t) / 2.0, t + (sz - t) / 2.0)),
        box((sx, t, sz - t), center=(0.0, (sy - t) / 2.0, t + (sz - t) / 2.0)),
        box((t, sy - 2 * t, sz - t), center=(-(sx - t) / 2.0, 0.0, t + (sz - t) / 2.0)),
        box((t, sy - 2 * t, sz - t), center=((sx - t) / 2.0, 0.0, t + (sz - t) / 2.0)),
    ]
