"""GPU-resident Quadrants narrow-band SDF sampling and rigid contact bridge.

`xuvdb.GpuVolume.sample()` / `sdf_normal()` take host numpy arrays and launch
standalone kernels per call: every query stages the points to the device,
re-uploads the packed leaf table when passed as numpy, and blocks on readback.
`XuvdbSdfField` in `rope_xpbd.py` additionally round-trips torch -> numpy ->
torch on every substep.

This module keeps the packed sparse leaf table (`keys`, `values`, active
`mask`) in persistent Quadrants device tensors for the lifetime of the bridge,
and exposes fused `@qd.func` building blocks plus batched `@qd.kernel` entry
points that consume and produce device tensors directly (CUDA `torch.Tensor`
is passed to Quadrants zero-copy):

* :func:`qd_sdf_sample_value_normal` — trilinear distance + boundary-aware
  unit gradient in one pass, reusing the center leaf lookup across all seven
  stencil taps instead of running 56 binary searches per point.
* :func:`qd_sdf_sphere_contact` — sphere-proxy contact (distance, penetration,
  normal, surface point) with narrow-band early-out before the gradient
  stencil when the query is farther than ``radius + margin``.
* :class:`SdfContactBridge` — batched sampling, contact queries, a drop-in
  `SdfField` adapter for `XpbdRope`, and link-attached sphere-proxy wrench
  coupling for Genesis rigid entities (URDF / MJCF).
"""

# mypy: disable-error-code="valid-type"
from __future__ import annotations

from typing import Any, NamedTuple, Sequence

import numpy as np
import quadrants as qd
import torch
from quadrants.lang.exception import QuadrantsRuntimeError

from cloud_robotics_sim.utils.genesis_compat import apply_entity_links_wrench
from cloud_robotics_sim.vdb.core.vdb_xuvdb import _require_xuvdb

__all__ = [
    "DeviceSdfVolume",
    "SdfContactBridge",
    "SdfContactResult",
    "qd_sdf_find_leaf",
    "qd_sdf_sample_value_normal",
    "qd_sdf_sphere_contact",
]

_KEY_OFF = 1 << 19
# Outside [-2^19, 2^19): can never collide with a real leaf coordinate.
_INVALID_COORD = -(1 << 30)


@qd.func
def qd_sdf_find_leaf(
    keys: qd.types.ndarray(ndim=1),
    n_leaves: int,
    kx: qd.i64,
    ky: qd.i64,
    kz: qd.i64,
) -> int:
    """Binary-search a leaf coordinate in the sorted 60-bit key table.

    Out-of-range coordinates (outside ``[-2^19, 2^19)`` per axis) map to ``-1``
    so they can never alias a valid leaf.
    """
    ok = (
        (kx >= qd.i64(-_KEY_OFF))
        and (kx < qd.i64(_KEY_OFF))
        and (ky >= qd.i64(-_KEY_OFF))
        and (ky < qd.i64(_KEY_OFF))
        and (kz >= qd.i64(-_KEY_OFF))
        and (kz < qd.i64(_KEY_OFF))
    )
    key = (
        (kx + qd.i64(_KEY_OFF)) * qd.i64(1 << 40)
        + (ky + qd.i64(_KEY_OFF)) * qd.i64(1 << 20)
        + (kz + qd.i64(_KEY_OFF))
    )
    if not ok:
        key = qd.i64(-1)
    lo = 0
    hi = n_leaves
    while lo < hi:
        mid = (lo + hi) // 2
        if keys[mid] < key:
            lo = mid + 1
        else:
            hi = mid
    found = lo
    if lo >= n_leaves or keys[lo] != key:
        found = -1
    return found


@qd.func
def _qd_sdf_axis_grad(fp: float, fm: float, f0: float, ap: int, am: int) -> float:
    d = 0.0
    if ap == 1:
        if am == 1:
            d = fp - fm
        else:
            d = 2.0 * (fp - f0)
    elif am == 1:
        d = 2.0 * (f0 - fm)
    return d


@qd.func
def _qd_sdf_voxel_near(
    keys: qd.types.ndarray(ndim=1),
    values: qd.types.ndarray(ndim=1),
    n_leaves: int,
    leaf_log2: int,
    background: float,
    xi: qd.i64,
    yi: qd.i64,
    zi: qd.i64,
    ref_kx: qd.i64,
    ref_ky: qd.i64,
    ref_kz: qd.i64,
    ref_leaf: int,
) -> float:
    dim = 1 << leaf_log2
    kx = xi >> leaf_log2
    ky = yi >> leaf_log2
    kz = zi >> leaf_log2
    leaf_idx = ref_leaf
    if kx != ref_kx or ky != ref_ky or kz != ref_kz:
        leaf_idx = qd_sdf_find_leaf(keys, n_leaves, kx, ky, kz)
    value = background
    if leaf_idx >= 0:
        lx = xi & qd.i64(dim - 1)
        ly = yi & qd.i64(dim - 1)
        lz = zi & qd.i64(dim - 1)
        n = lx * qd.i64(dim * dim) + ly * qd.i64(dim) + lz
        value = values[leaf_idx * qd.i64(dim * dim * dim) + n]
    return value


@qd.func
def _qd_sdf_linear_near(
    keys: qd.types.ndarray(ndim=1),
    values: qd.types.ndarray(ndim=1),
    n_leaves: int,
    leaf_log2: int,
    background: float,
    o_x: float,
    o_y: float,
    o_z: float,
    s_x: float,
    s_y: float,
    s_z: float,
    x: float,
    y: float,
    z: float,
    ref_kx: qd.i64,
    ref_ky: qd.i64,
    ref_kz: qd.i64,
    ref_leaf: int,
) -> float:
    cx = (x - o_x) / s_x
    cy = (y - o_y) / s_y
    cz = (z - o_z) / s_z
    bx = qd.i64(qd.floor(cx))
    by = qd.i64(qd.floor(cy))
    bz = qd.i64(qd.floor(cz))
    fx = cx - qd.floor(cx)
    fy = cy - qd.floor(cy)
    fz = cz - qd.floor(cz)
    kx0 = bx >> leaf_log2
    ky0 = by >> leaf_log2
    kz0 = bz >> leaf_log2
    leaf0 = ref_leaf
    if kx0 != ref_kx or ky0 != ref_ky or kz0 != ref_kz:
        leaf0 = qd_sdf_find_leaf(keys, n_leaves, kx0, ky0, kz0)
    out = 0.0
    for dx in range(2):
        wx = fx if dx == 1 else 1.0 - fx
        for dy in range(2):
            wy = fy if dy == 1 else 1.0 - fy
            for dz in range(2):
                wz = fz if dz == 1 else 1.0 - fz
                out += (wx * wy * wz) * _qd_sdf_voxel_near(
                    keys,
                    values,
                    n_leaves,
                    leaf_log2,
                    background,
                    bx + qd.i64(dx),
                    by + qd.i64(dy),
                    bz + qd.i64(dz),
                    kx0,
                    ky0,
                    kz0,
                    leaf0,
                )
    return out


@qd.func
def _qd_sdf_active_near(
    keys: qd.types.ndarray(ndim=1),
    mask: qd.types.ndarray(ndim=2),
    n_leaves: int,
    leaf_log2: int,
    xi: qd.i64,
    yi: qd.i64,
    zi: qd.i64,
    ref_kx: qd.i64,
    ref_ky: qd.i64,
    ref_kz: qd.i64,
    ref_leaf: int,
) -> int:
    dim = 1 << leaf_log2
    kx = xi >> leaf_log2
    ky = yi >> leaf_log2
    kz = zi >> leaf_log2
    leaf_idx = ref_leaf
    if kx != ref_kx or ky != ref_ky or kz != ref_kz:
        leaf_idx = qd_sdf_find_leaf(keys, n_leaves, kx, ky, kz)
    active = 0
    if leaf_idx >= 0:
        lx = xi & qd.i64(dim - 1)
        ly = yi & qd.i64(dim - 1)
        lz = zi & qd.i64(dim - 1)
        n = lx * qd.i64(dim * dim) + ly * qd.i64(dim) + lz
        word = qd.i64(mask[leaf_idx, n >> 5])
        active = qd.i32((word >> (n & 31)) & 1)
    return active


@qd.func
def _qd_sdf_normalized(nx: float, ny: float, nz: float):
    norm = qd.sqrt(nx * nx + ny * ny + nz * nz)
    ox = 0.0
    oy = 0.0
    oz = 0.0
    if norm > 1e-12:
        ox = nx / norm
        oy = ny / norm
        oz = nz / norm
    return ox, oy, oz


@qd.func
def qd_sdf_sample_value_normal(
    keys: qd.types.ndarray(ndim=1),
    mask: qd.types.ndarray(ndim=2),
    values: qd.types.ndarray(ndim=1),
    n_leaves: int,
    leaf_log2: int,
    background: float,
    o_x: float,
    o_y: float,
    o_z: float,
    s_x: float,
    s_y: float,
    s_z: float,
    x: float,
    y: float,
    z: float,
    max_dist: float,
    extend: qd.template(),
):
    """Fused trilinear SDF distance and boundary-aware unit gradient.

    Returns ``(distance, nx, ny, nz, valid)``. When ``distance >= max_dist``
    the six-tap gradient stencil is skipped and ``(nx, ny, nz) = 0``,
    ``valid = 0``. With ``extend > 0`` (compile-time), points outside the
    narrow band adopt the normal of the best-conditioned active voxel within
    Chebyshev distance ``extend``, matching ``GpuVolume.sdf_normal``.
    """
    f0 = _qd_sdf_linear_near(
        keys,
        values,
        n_leaves,
        leaf_log2,
        background,
        o_x,
        o_y,
        o_z,
        s_x,
        s_y,
        s_z,
        x,
        y,
        z,
        _INVALID_COORD,
        _INVALID_COORD,
        _INVALID_COORD,
        -1,
    )
    nx = 0.0
    ny = 0.0
    nz = 0.0
    valid = 0
    if f0 < max_dist:
        xi = qd.i64(qd.floor((x - o_x) / s_x + 0.5))
        yi = qd.i64(qd.floor((y - o_y) / s_y + 0.5))
        zi = qd.i64(qd.floor((z - o_z) / s_z + 0.5))
        cx = xi >> leaf_log2
        cy = yi >> leaf_log2
        cz = zi >> leaf_log2
        center_leaf = qd_sdf_find_leaf(keys, n_leaves, cx, cy, cz)
        if (
            _qd_sdf_active_near(
                keys, mask, n_leaves, leaf_log2, xi, yi, zi, cx, cy, cz, center_leaf
            )
            == 1
        ):
            nx = _qd_sdf_axis_grad(
                _qd_sdf_linear_near(
                    keys,
                    values,
                    n_leaves,
                    leaf_log2,
                    background,
                    o_x,
                    o_y,
                    o_z,
                    s_x,
                    s_y,
                    s_z,
                    x + s_x,
                    y,
                    z,
                    cx,
                    cy,
                    cz,
                    center_leaf,
                ),
                _qd_sdf_linear_near(
                    keys,
                    values,
                    n_leaves,
                    leaf_log2,
                    background,
                    o_x,
                    o_y,
                    o_z,
                    s_x,
                    s_y,
                    s_z,
                    x - s_x,
                    y,
                    z,
                    cx,
                    cy,
                    cz,
                    center_leaf,
                ),
                f0,
                _qd_sdf_active_near(
                    keys,
                    mask,
                    n_leaves,
                    leaf_log2,
                    xi + 1,
                    yi,
                    zi,
                    cx,
                    cy,
                    cz,
                    center_leaf,
                ),
                _qd_sdf_active_near(
                    keys,
                    mask,
                    n_leaves,
                    leaf_log2,
                    xi - 1,
                    yi,
                    zi,
                    cx,
                    cy,
                    cz,
                    center_leaf,
                ),
            )
            ny = _qd_sdf_axis_grad(
                _qd_sdf_linear_near(
                    keys,
                    values,
                    n_leaves,
                    leaf_log2,
                    background,
                    o_x,
                    o_y,
                    o_z,
                    s_x,
                    s_y,
                    s_z,
                    x,
                    y + s_y,
                    z,
                    cx,
                    cy,
                    cz,
                    center_leaf,
                ),
                _qd_sdf_linear_near(
                    keys,
                    values,
                    n_leaves,
                    leaf_log2,
                    background,
                    o_x,
                    o_y,
                    o_z,
                    s_x,
                    s_y,
                    s_z,
                    x,
                    y - s_y,
                    z,
                    cx,
                    cy,
                    cz,
                    center_leaf,
                ),
                f0,
                _qd_sdf_active_near(
                    keys,
                    mask,
                    n_leaves,
                    leaf_log2,
                    xi,
                    yi + 1,
                    zi,
                    cx,
                    cy,
                    cz,
                    center_leaf,
                ),
                _qd_sdf_active_near(
                    keys,
                    mask,
                    n_leaves,
                    leaf_log2,
                    xi,
                    yi - 1,
                    zi,
                    cx,
                    cy,
                    cz,
                    center_leaf,
                ),
            )
            nz = _qd_sdf_axis_grad(
                _qd_sdf_linear_near(
                    keys,
                    values,
                    n_leaves,
                    leaf_log2,
                    background,
                    o_x,
                    o_y,
                    o_z,
                    s_x,
                    s_y,
                    s_z,
                    x,
                    y,
                    z + s_z,
                    cx,
                    cy,
                    cz,
                    center_leaf,
                ),
                _qd_sdf_linear_near(
                    keys,
                    values,
                    n_leaves,
                    leaf_log2,
                    background,
                    o_x,
                    o_y,
                    o_z,
                    s_x,
                    s_y,
                    s_z,
                    x,
                    y,
                    z - s_z,
                    cx,
                    cy,
                    cz,
                    center_leaf,
                ),
                f0,
                _qd_sdf_active_near(
                    keys,
                    mask,
                    n_leaves,
                    leaf_log2,
                    xi,
                    yi,
                    zi + 1,
                    cx,
                    cy,
                    cz,
                    center_leaf,
                ),
                _qd_sdf_active_near(
                    keys,
                    mask,
                    n_leaves,
                    leaf_log2,
                    xi,
                    yi,
                    zi - 1,
                    cx,
                    cy,
                    cz,
                    center_leaf,
                ),
            )
            nx, ny, nz = _qd_sdf_normalized(nx, ny, nz)
            valid = 1
        elif extend > 0:
            best_cnt = -1
            best = -1
            dxi = xi
            dyi = yi
            dzi = zi
            for ax in range(0, 2 * extend + 1):
                for ay in range(0, 2 * extend + 1):
                    for az in range(0, 2 * extend + 1):
                        dx = ax - extend
                        dy = ay - extend
                        dz = az - extend
                        adx = dx if dx >= 0 else -dx
                        ady = dy if dy >= 0 else -dy
                        adz = dz if dz >= 0 else -dz
                        r = max(adx, ady, adz)
                        if best_cnt < 6:
                            tx = xi + qd.i64(dx)
                            ty = yi + qd.i64(dy)
                            tz = zi + qd.i64(dz)
                            if (
                                _qd_sdf_active_near(
                                    keys,
                                    mask,
                                    n_leaves,
                                    leaf_log2,
                                    tx,
                                    ty,
                                    tz,
                                    _INVALID_COORD,
                                    _INVALID_COORD,
                                    _INVALID_COORD,
                                    -1,
                                )
                                == 1
                            ):
                                cnt = (
                                    _qd_sdf_active_near(
                                        keys,
                                        mask,
                                        n_leaves,
                                        leaf_log2,
                                        tx - 1,
                                        ty,
                                        tz,
                                        _INVALID_COORD,
                                        _INVALID_COORD,
                                        _INVALID_COORD,
                                        -1,
                                    )
                                    + _qd_sdf_active_near(
                                        keys,
                                        mask,
                                        n_leaves,
                                        leaf_log2,
                                        tx + 1,
                                        ty,
                                        tz,
                                        _INVALID_COORD,
                                        _INVALID_COORD,
                                        _INVALID_COORD,
                                        -1,
                                    )
                                    + _qd_sdf_active_near(
                                        keys,
                                        mask,
                                        n_leaves,
                                        leaf_log2,
                                        tx,
                                        ty - 1,
                                        tz,
                                        _INVALID_COORD,
                                        _INVALID_COORD,
                                        _INVALID_COORD,
                                        -1,
                                    )
                                    + _qd_sdf_active_near(
                                        keys,
                                        mask,
                                        n_leaves,
                                        leaf_log2,
                                        tx,
                                        ty + 1,
                                        tz,
                                        _INVALID_COORD,
                                        _INVALID_COORD,
                                        _INVALID_COORD,
                                        -1,
                                    )
                                    + _qd_sdf_active_near(
                                        keys,
                                        mask,
                                        n_leaves,
                                        leaf_log2,
                                        tx,
                                        ty,
                                        tz - 1,
                                        _INVALID_COORD,
                                        _INVALID_COORD,
                                        _INVALID_COORD,
                                        -1,
                                    )
                                    + _qd_sdf_active_near(
                                        keys,
                                        mask,
                                        n_leaves,
                                        leaf_log2,
                                        tx,
                                        ty,
                                        tz + 1,
                                        _INVALID_COORD,
                                        _INVALID_COORD,
                                        _INVALID_COORD,
                                        -1,
                                    )
                                )
                                if cnt > best_cnt or (
                                    cnt == best_cnt and (best < 0 or r < best)
                                ):
                                    best_cnt = cnt
                                    best = r
                                    dxi = tx
                                    dyi = ty
                                    dzi = tz
            if best >= 0:
                dkx = dxi >> leaf_log2
                dky = dyi >> leaf_log2
                dkz = dzi >> leaf_log2
                donor_leaf = qd_sdf_find_leaf(keys, n_leaves, dkx, dky, dkz)
                fv = _qd_sdf_voxel_near(
                    keys,
                    values,
                    n_leaves,
                    leaf_log2,
                    background,
                    dxi,
                    dyi,
                    dzi,
                    dkx,
                    dky,
                    dkz,
                    donor_leaf,
                )
                nx = _qd_sdf_axis_grad(
                    _qd_sdf_voxel_near(
                        keys,
                        values,
                        n_leaves,
                        leaf_log2,
                        background,
                        dxi + 1,
                        dyi,
                        dzi,
                        dkx,
                        dky,
                        dkz,
                        donor_leaf,
                    ),
                    _qd_sdf_voxel_near(
                        keys,
                        values,
                        n_leaves,
                        leaf_log2,
                        background,
                        dxi - 1,
                        dyi,
                        dzi,
                        dkx,
                        dky,
                        dkz,
                        donor_leaf,
                    ),
                    fv,
                    _qd_sdf_active_near(
                        keys,
                        mask,
                        n_leaves,
                        leaf_log2,
                        dxi + 1,
                        dyi,
                        dzi,
                        dkx,
                        dky,
                        dkz,
                        donor_leaf,
                    ),
                    _qd_sdf_active_near(
                        keys,
                        mask,
                        n_leaves,
                        leaf_log2,
                        dxi - 1,
                        dyi,
                        dzi,
                        dkx,
                        dky,
                        dkz,
                        donor_leaf,
                    ),
                )
                ny = _qd_sdf_axis_grad(
                    _qd_sdf_voxel_near(
                        keys,
                        values,
                        n_leaves,
                        leaf_log2,
                        background,
                        dxi,
                        dyi + 1,
                        dzi,
                        dkx,
                        dky,
                        dkz,
                        donor_leaf,
                    ),
                    _qd_sdf_voxel_near(
                        keys,
                        values,
                        n_leaves,
                        leaf_log2,
                        background,
                        dxi,
                        dyi - 1,
                        dzi,
                        dkx,
                        dky,
                        dkz,
                        donor_leaf,
                    ),
                    fv,
                    _qd_sdf_active_near(
                        keys,
                        mask,
                        n_leaves,
                        leaf_log2,
                        dxi,
                        dyi + 1,
                        dzi,
                        dkx,
                        dky,
                        dkz,
                        donor_leaf,
                    ),
                    _qd_sdf_active_near(
                        keys,
                        mask,
                        n_leaves,
                        leaf_log2,
                        dxi,
                        dyi - 1,
                        dzi,
                        dkx,
                        dky,
                        dkz,
                        donor_leaf,
                    ),
                )
                nz = _qd_sdf_axis_grad(
                    _qd_sdf_voxel_near(
                        keys,
                        values,
                        n_leaves,
                        leaf_log2,
                        background,
                        dxi,
                        dyi,
                        dzi + 1,
                        dkx,
                        dky,
                        dkz,
                        donor_leaf,
                    ),
                    _qd_sdf_voxel_near(
                        keys,
                        values,
                        n_leaves,
                        leaf_log2,
                        background,
                        dxi,
                        dyi,
                        dzi - 1,
                        dkx,
                        dky,
                        dkz,
                        donor_leaf,
                    ),
                    fv,
                    _qd_sdf_active_near(
                        keys,
                        mask,
                        n_leaves,
                        leaf_log2,
                        dxi,
                        dyi,
                        dzi + 1,
                        dkx,
                        dky,
                        dkz,
                        donor_leaf,
                    ),
                    _qd_sdf_active_near(
                        keys,
                        mask,
                        n_leaves,
                        leaf_log2,
                        dxi,
                        dyi,
                        dzi - 1,
                        dkx,
                        dky,
                        dkz,
                        donor_leaf,
                    ),
                )
                nx, ny, nz = _qd_sdf_normalized(nx, ny, nz)
                valid = 1
    return f0, nx, ny, nz, valid


@qd.func
def qd_sdf_sphere_contact(
    keys: qd.types.ndarray(ndim=1),
    mask: qd.types.ndarray(ndim=2),
    values: qd.types.ndarray(ndim=1),
    n_leaves: int,
    leaf_log2: int,
    background: float,
    o_x: float,
    o_y: float,
    o_z: float,
    s_x: float,
    s_y: float,
    s_z: float,
    cx: float,
    cy: float,
    cz: float,
    radius: float,
    margin: float,
    extend: qd.template(),
):
    """Sphere-proxy contact against the narrow-band SDF.

    Returns ``(distance, penetration, nx, ny, nz, px, py, pz, active)`` where
    ``penetration = radius - distance`` (positive inside the surface),
    ``(px, py, pz) = center - distance * normal`` is the closest surface point,
    and ``active = 1`` only when ``distance < radius + margin`` with a defined
    normal. Bake the band half-width ``>= radius + margin`` or set
    ``extend > 0`` so the sphere center has a defined normal at first touch.
    """
    dist, nx, ny, nz, valid = qd_sdf_sample_value_normal(
        keys,
        mask,
        values,
        n_leaves,
        leaf_log2,
        background,
        o_x,
        o_y,
        o_z,
        s_x,
        s_y,
        s_z,
        cx,
        cy,
        cz,
        radius + margin,
        extend,
    )
    active = 0
    if valid == 1 and dist < radius + margin:
        active = 1
    else:
        nx = 0.0
        ny = 0.0
        nz = 0.0
    px = cx - dist * nx
    py = cy - dist * ny
    pz = cz - dist * nz
    return dist, radius - dist, nx, ny, nz, px, py, pz, active


@qd.kernel
def _qd_sdf_sample_kernel(
    keys: qd.types.ndarray(ndim=1),
    mask: qd.types.ndarray(ndim=2),
    values: qd.types.ndarray(ndim=1),
    n_leaves: int,
    leaf_log2: int,
    background: float,
    o_x: float,
    o_y: float,
    o_z: float,
    s_x: float,
    s_y: float,
    s_z: float,
    points: qd.types.ndarray(ndim=2),
    out_dist: qd.types.ndarray(ndim=1),
    out_normal: qd.types.ndarray(ndim=2),
    out_valid: qd.types.ndarray(ndim=1),
    extend: qd.template(),
):
    for i in range(points.shape[0]):
        d, nx, ny, nz, v = qd_sdf_sample_value_normal(
            keys,
            mask,
            values,
            n_leaves,
            leaf_log2,
            background,
            o_x,
            o_y,
            o_z,
            s_x,
            s_y,
            s_z,
            points[i, 0],
            points[i, 1],
            points[i, 2],
            1e30,
            extend,
        )
        out_dist[i] = d
        out_normal[i, 0] = nx
        out_normal[i, 1] = ny
        out_normal[i, 2] = nz
        out_valid[i] = v


@qd.kernel
def _qd_sdf_sphere_contacts_kernel(
    keys: qd.types.ndarray(ndim=1),
    mask: qd.types.ndarray(ndim=2),
    values: qd.types.ndarray(ndim=1),
    n_leaves: int,
    leaf_log2: int,
    background: float,
    o_x: float,
    o_y: float,
    o_z: float,
    s_x: float,
    s_y: float,
    s_z: float,
    centers: qd.types.ndarray(ndim=2),
    radii: qd.types.ndarray(ndim=1),
    margin: float,
    out_dist: qd.types.ndarray(ndim=1),
    out_pen: qd.types.ndarray(ndim=1),
    out_normal: qd.types.ndarray(ndim=2),
    out_point: qd.types.ndarray(ndim=2),
    out_active: qd.types.ndarray(ndim=1),
    extend: qd.template(),
):
    for i in range(centers.shape[0]):
        d, pen, nx, ny, nz, px, py, pz, act = qd_sdf_sphere_contact(
            keys,
            mask,
            values,
            n_leaves,
            leaf_log2,
            background,
            o_x,
            o_y,
            o_z,
            s_x,
            s_y,
            s_z,
            centers[i, 0],
            centers[i, 1],
            centers[i, 2],
            radii[i],
            margin,
            extend,
        )
        out_dist[i] = d
        out_pen[i] = pen
        out_normal[i, 0] = nx
        out_normal[i, 1] = ny
        out_normal[i, 2] = nz
        out_point[i, 0] = px
        out_point[i, 1] = py
        out_point[i, 2] = pz
        out_active[i] = act


@qd.kernel
def _qd_sdf_link_wrenches_kernel(
    keys: qd.types.ndarray(ndim=1),
    mask: qd.types.ndarray(ndim=2),
    values: qd.types.ndarray(ndim=1),
    n_leaves: int,
    leaf_log2: int,
    background: float,
    o_x: float,
    o_y: float,
    o_z: float,
    s_x: float,
    s_y: float,
    s_z: float,
    link_pos: qd.types.ndarray(ndim=3),
    link_quat: qd.types.ndarray(ndim=3),
    link_vel: qd.types.ndarray(ndim=3),
    link_ang: qd.types.ndarray(ndim=3),
    sphere_link: qd.types.ndarray(ndim=1),
    sphere_offset: qd.types.ndarray(ndim=2),
    sphere_radius: qd.types.ndarray(ndim=1),
    margin: float,
    stiffness: float,
    damping: float,
    friction: float,
    out_force: qd.types.ndarray(ndim=3),
    out_torque: qd.types.ndarray(ndim=3),
    extend: qd.template(),
):
    n_envs = link_pos.shape[0]
    n_links = link_pos.shape[1]
    n_spheres = sphere_link.shape[0]
    for i_b, i_l in qd.ndrange(n_envs, n_links):
        fx = 0.0
        fy = 0.0
        fz = 0.0
        tx = 0.0
        ty = 0.0
        tz = 0.0
        qw = link_quat[i_b, i_l, 0]
        qx = link_quat[i_b, i_l, 1]
        qy = link_quat[i_b, i_l, 2]
        qz = link_quat[i_b, i_l, 3]
        for i_s in range(n_spheres):
            if sphere_link[i_s] == i_l:
                ox = sphere_offset[i_s, 0]
                oy = sphere_offset[i_s, 1]
                oz = sphere_offset[i_s, 2]
                cx1 = qy * oz - qz * oy
                cy1 = qz * ox - qx * oz
                cz1 = qx * oy - qy * ox
                cx2 = qy * cz1 - qz * cy1
                cy2 = qz * cx1 - qx * cz1
                cz2 = qx * cy1 - qy * cx1
                rx = ox + 2.0 * (qw * cx1 + cx2)
                ry = oy + 2.0 * (qw * cy1 + cy2)
                rz = oz + 2.0 * (qw * cz1 + cz2)
                wx = link_pos[i_b, i_l, 0] + rx
                wy = link_pos[i_b, i_l, 1] + ry
                wz = link_pos[i_b, i_l, 2] + rz
                _, pen, nx, ny, nz, _, _, _, act = qd_sdf_sphere_contact(
                    keys,
                    mask,
                    values,
                    n_leaves,
                    leaf_log2,
                    background,
                    o_x,
                    o_y,
                    o_z,
                    s_x,
                    s_y,
                    s_z,
                    wx,
                    wy,
                    wz,
                    sphere_radius[i_s],
                    margin,
                    extend,
                )
                if act == 1:
                    vpx = (
                        link_vel[i_b, i_l, 0]
                        + link_ang[i_b, i_l, 1] * rz
                        - link_ang[i_b, i_l, 2] * ry
                    )
                    vpy = (
                        link_vel[i_b, i_l, 1]
                        + link_ang[i_b, i_l, 2] * rx
                        - link_ang[i_b, i_l, 0] * rz
                    )
                    vpz = (
                        link_vel[i_b, i_l, 2]
                        + link_ang[i_b, i_l, 0] * ry
                        - link_ang[i_b, i_l, 1] * rx
                    )
                    vn = vpx * nx + vpy * ny + vpz * nz
                    fn = max(0.0, stiffness * pen - damping * vn)
                    if fn > 0.0:
                        vtx = vpx - vn * nx
                        vty = vpy - vn * ny
                        vtz = vpz - vn * nz
                        vt_norm = qd.sqrt(vtx * vtx + vty * vty + vtz * vtz)
                        f_scale = -friction * fn / (vt_norm + 1e-6)
                        sfx = fn * nx + f_scale * vtx
                        sfy = fn * ny + f_scale * vty
                        sfz = fn * nz + f_scale * vtz
                        fx += sfx
                        fy += sfy
                        fz += sfz
                        tx += ry * sfz - rz * sfy
                        ty += rz * sfx - rx * sfz
                        tz += rx * sfy - ry * sfx
        out_force[i_b, i_l, 0] = fx
        out_force[i_b, i_l, 1] = fy
        out_force[i_b, i_l, 2] = fz
        out_torque[i_b, i_l, 0] = tx
        out_torque[i_b, i_l, 1] = ty
        out_torque[i_b, i_l, 2] = tz


def _default_torch_device() -> torch.device:
    try:
        import genesis as gs

        if getattr(gs, "_initialized", False):
            return torch.device(gs.device)
    except ImportError:
        pass
    arch = qd.lang.impl.current_cfg().arch
    if arch == qd.cuda:
        return torch.device("cuda")
    if arch == qd.metal:
        return torch.device("mps")
    return torch.device("cpu")


class DeviceSdfVolume:
    """Persistent device-resident packing of an xuvdb narrow-band SDF grid.

    Topology and values are uploaded once at construction; per-step queries
    reuse the same device buffers. Same packing constraints as
    ``xuvdb.GpuVolume``: float32 scalar, axis-aligned, non-empty grid.
    """

    def __init__(self, grid: Any) -> None:
        xuvdb = _require_xuvdb()
        from xuvdb.gpu import GpuVolume

        packed = grid if isinstance(grid, GpuVolume) else GpuVolume(grid)
        try:
            has_runtime = qd.lang.impl.get_runtime().prog is not None
        except QuadrantsRuntimeError:
            has_runtime = False
        if not has_runtime:
            xuvdb.init_runtime()

        self.n_leaves = int(packed.grid.n_leaves)
        self.leaf_log2 = int(packed.grid.leaf_log2)
        self.background = float(packed.background)
        self.origin = tuple(float(v) for v in packed.grid.origin_world)
        self.voxel_size = tuple(float(v) for v in packed.grid.voxel_size)
        self.keys = qd.tensor(qd.i64, packed.keys.shape)
        self.keys.from_numpy(packed.keys)
        self.values = qd.tensor(qd.f32, packed.values.shape)
        self.values.from_numpy(packed.values)
        self.mask = qd.tensor(qd.u32, packed.mask.shape)
        self.mask.from_numpy(packed.mask)

    @property
    def transform(self) -> tuple[Any, ...]:
        """Kernel scalars ``(n_leaves, leaf_log2, background, origin..., voxel_size...)``."""
        return (
            self.n_leaves,
            self.leaf_log2,
            self.background,
            *self.origin,
            *self.voxel_size,
        )


class SdfContactResult(NamedTuple):
    """Batched sphere-proxy contact query output."""

    distance: Any
    penetration: Any
    normal: Any
    point: Any
    active: Any


class _TorchSdfFieldAdapter:
    """`rope_xpbd.SdfField` adapter keeping particle queries on device."""

    def __init__(self, bridge: SdfContactBridge, normal_extend: int) -> None:
        self._bridge = bridge
        self._normal_extend = int(normal_extend)

    def sample(self, points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        dist, normal, _ = self._bridge.sample(points, extend=self._normal_extend)
        return dist, normal


class SdfContactBridge:
    """GPU-resident SDF sampling and contact bridge over a packed xuvdb grid.

    If no Quadrants runtime is active yet, construction initializes a CPU
    runtime (same rule as ``xuvdb.GpuVolume``). Call ``gs.init(backend=gs.gpu)``
    first to keep all buffers and queries on the GPU.

    Args:
        volume: ``xuvdb.VdbGrid``, ``xuvdb.GpuVolume`` or ``XuvdbVolume``
            holding a float32 scalar axis-aligned level set.
    """

    def __init__(self, volume: Any) -> None:
        from cloud_robotics_sim.vdb.core.vdb_xuvdb import XuvdbVolume

        if isinstance(volume, XuvdbVolume):
            volume = volume.grid
        self._sdf = DeviceSdfVolume(volume)

    @property
    def sdf(self) -> DeviceSdfVolume:
        """Underlying device-resident packed volume."""
        return self._sdf

    def sample(
        self,
        points: torch.Tensor | np.ndarray,
        *,
        extend: int = 0,
    ) -> tuple[Any, Any, Any]:
        """Sample trilinear SDF distance and unit gradient normal.

        Accepts ``(N, 3)`` or ``(3,)`` points as a CUDA/CPU ``torch.Tensor``
        (zero-copy in and out) or a numpy array (copied in and out). Returns
        ``(distance, normal, valid)`` matching the input container type;
        ``valid`` is int32 (1 = in-band/extended normal, 0 = undefined).
        """
        is_torch = isinstance(points, torch.Tensor)
        single = points.ndim == 1
        pts = self._as_points(points)
        n = pts.shape[0]
        dev = pts.device
        dtype = pts.dtype
        out_d = torch.empty((n,), dtype=dtype, device=dev)
        out_n = torch.empty((n, 3), dtype=dtype, device=dev)
        out_v = torch.empty((n,), dtype=torch.int32, device=dev)
        if n > 0:
            _qd_sdf_sample_kernel(
                self._sdf.keys,
                self._sdf.mask,
                self._sdf.values,
                *self._sdf.transform,
                pts,
                out_d,
                out_n,
                out_v,
                int(extend),
            )
        if not is_torch:
            d_np, n_np, v_np = (
                out_d.cpu().numpy(),
                out_n.cpu().numpy(),
                out_v.cpu().numpy(),
            )
            if single:
                return d_np[0], n_np[0], v_np[0]
            return d_np, n_np, v_np
        if single:
            return out_d[0], out_n[0], out_v[0]
        return out_d, out_n, out_v

    def query_contacts(
        self,
        centers: torch.Tensor | np.ndarray,
        radii: torch.Tensor | np.ndarray | float,
        *,
        margin: float = 0.0,
        extend: int = 0,
    ) -> SdfContactResult:
        """Query sphere-proxy contacts against the narrow-band SDF on device.

        Args:
            centers: ``(N, 3)`` or ``(3,)`` sphere centers in world coordinates.
            radii: Scalar radius or ``(N,)`` per-sphere radii.
            margin: Extra activation distance beyond each sphere radius.
            extend: Out-of-band normal donor radius in voxels (compile-time).

        Returns:
            :class:`SdfContactResult` of ``distance``, ``penetration``,
            ``normal``, surface ``point`` and int32 ``active`` flag.
        """
        is_torch = isinstance(centers, torch.Tensor)
        single = centers.ndim == 1
        pts = self._as_points(centers)
        n = pts.shape[0]
        dev, dtype = pts.device, pts.dtype
        if isinstance(radii, (int, float)):
            r_t = torch.full((n,), float(radii), dtype=dtype, device=dev)
        else:
            r_t = (
                torch.as_tensor(radii, dtype=dtype, device=dev).reshape(-1).contiguous()
            )
            if r_t.numel() == 1 and n != 1:
                r_t = r_t.expand(n).contiguous()
            if r_t.numel() != n:
                raise ValueError(f"radii has {r_t.numel()} entries, expected {n}")
        out_d = torch.empty((n,), dtype=dtype, device=dev)
        out_pen = torch.empty((n,), dtype=dtype, device=dev)
        out_n = torch.empty((n, 3), dtype=dtype, device=dev)
        out_p = torch.empty((n, 3), dtype=dtype, device=dev)
        out_a = torch.empty((n,), dtype=torch.int32, device=dev)
        if n > 0:
            _qd_sdf_sphere_contacts_kernel(
                self._sdf.keys,
                self._sdf.mask,
                self._sdf.values,
                *self._sdf.transform,
                pts,
                r_t,
                float(margin),
                out_d,
                out_pen,
                out_n,
                out_p,
                out_a,
                int(extend),
            )
        if not is_torch:
            result = SdfContactResult(
                out_d.cpu().numpy(),
                out_pen.cpu().numpy(),
                out_n.cpu().numpy(),
                out_p.cpu().numpy(),
                out_a.cpu().numpy(),
            )
        else:
            result = SdfContactResult(out_d, out_pen, out_n, out_p, out_a)
        if single:
            result = SdfContactResult(*(field[0] for field in result))
        return result

    def as_sdf_field(self, normal_extend: int = 1) -> _TorchSdfFieldAdapter:
        """Return an ``XpbdRope``-compatible ``SdfField`` without host round-trips."""
        return _TorchSdfFieldAdapter(self, normal_extend)

    def compute_entity_wrenches(
        self,
        entity: Any,
        spheres: Sequence[tuple[int, Sequence[float], float]],
        *,
        stiffness: float,
        damping: float = 0.0,
        friction: float = 0.0,
        margin: float = 0.0,
        normal_extend: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute penalty + damping + friction wrenches for link-attached spheres.

        Args:
            entity: Built Genesis ``RigidEntity`` (URDF / MJCF).
            spheres: Sequence of ``(link_idx_local, local_offset_xyz, radius)``
                sphere proxies in each link's authored frame.
            stiffness: Normal penalty stiffness (N/m).
            damping: Normal damping (N*s/m) opposing approach velocity.
            friction: Coulomb friction coefficient (regularized tangential drag).
            margin: Extra contact activation distance beyond each sphere radius.
            normal_extend: Out-of-band normal donor radius in voxels. For sphere
                proxies larger than the band half-width, either bake with
                ``band * voxel_size >= radius + margin`` or set ``normal_extend``
                so the center still sees a normal when contact begins.

        Returns:
            ``(force, torque)`` torch tensors of shape ``(L, 3)`` (unbatched) or
            ``(B, L, 3)`` (batched) on the entity's device, ready for
            :func:`apply_entity_links_wrench`.
        """
        if not spheres:
            raise ValueError("spheres must contain at least one proxy")
        pos = entity.get_links_pos()
        quat = entity.get_links_quat()
        vel = entity.get_links_vel()
        ang = entity.get_links_ang()
        unbatched = pos.ndim == 2
        n_links = pos.shape[-2]
        for link_idx, _, _ in spheres:
            if not 0 <= int(link_idx) < n_links:
                raise ValueError(
                    f"sphere link index {link_idx} out of range [0, {n_links})"
                )
        if unbatched:
            pos, quat, vel, ang = (t[None].contiguous() for t in (pos, quat, vel, ang))
        else:
            pos, quat, vel, ang = (t.contiguous() for t in (pos, quat, vel, ang))
        dev, dtype = pos.device, pos.dtype
        n_envs = pos.shape[0]
        link_idx_t = torch.tensor(
            [int(s[0]) for s in spheres], dtype=torch.int32, device=dev
        )
        offsets = torch.tensor(
            [tuple(float(x) for x in s[1]) for s in spheres],
            dtype=dtype,
            device=dev,
        ).reshape(-1, 3)
        radii = torch.tensor([float(s[2]) for s in spheres], dtype=dtype, device=dev)
        out_f = torch.empty((n_envs, n_links, 3), dtype=dtype, device=dev)
        out_t = torch.empty((n_envs, n_links, 3), dtype=dtype, device=dev)
        _qd_sdf_link_wrenches_kernel(
            self._sdf.keys,
            self._sdf.mask,
            self._sdf.values,
            *self._sdf.transform,
            pos,
            quat,
            vel,
            ang,
            link_idx_t,
            offsets,
            radii,
            float(margin),
            float(stiffness),
            float(damping),
            float(friction),
            out_f,
            out_t,
            int(normal_extend),
        )
        if unbatched:
            return out_f[0], out_t[0]
        return out_f, out_t

    def apply_to_entity(
        self,
        entity: Any,
        spheres: Sequence[tuple[int, Sequence[float], float]],
        *,
        stiffness: float,
        damping: float = 0.0,
        friction: float = 0.0,
        margin: float = 0.0,
        normal_extend: int = 0,
    ) -> bool:
        """Apply SDF contact wrenches to a Genesis rigid entity for one step.

        Call once per simulation step before ``scene.step()`` (external
        wrenches in Genesis last for a single step).
        """
        force, torque = self.compute_entity_wrenches(
            entity,
            spheres,
            stiffness=stiffness,
            damping=damping,
            friction=friction,
            margin=margin,
            normal_extend=normal_extend,
        )
        pos = entity.get_links_pos()
        return apply_entity_links_wrench(entity, force=force, torque=torque, pos=pos)

    @staticmethod
    def _as_points(points: torch.Tensor | np.ndarray) -> torch.Tensor:
        single = points.ndim == 1
        if single and points.shape[0] != 3:
            raise ValueError(
                f"expected (3,) or (N, 3) points, got shape {tuple(points.shape)}"
            )
        if not single and (points.ndim != 2 or points.shape[1] != 3):
            raise ValueError(
                f"expected (3,) or (N, 3) points, got shape {tuple(points.shape)}"
            )
        dev = _default_torch_device()
        dtype = (
            torch.float64
            if isinstance(points, torch.Tensor) and points.dtype == torch.float64
            else torch.float32
        )
        if isinstance(points, torch.Tensor):
            pts = points.detach().to(device=dev, dtype=dtype)
        else:
            pts = torch.as_tensor(np.asarray(points), dtype=dtype, device=dev)
        if single:
            pts = pts.reshape(1, 3)
        return pts.contiguous()
