"""Rigid-transform helpers with explicit frame-direction naming.

Frame conventions of the world-authoring contract (plan section 4.3):

* Right-handed, +Z up, metres, radians.
* ``a_from_b`` maps coordinates in frame ``b`` to frame ``a``:
  ``p_a = a_from_b @ p_b`` and ``world_from_c = world_from_a @ a_from_c``.
* Field names always name both frames (``world_from_cam``, ``root_from_part``);
  a bare ``pose``, ``extrinsic`` or ``matrix`` is not accepted.

Every function uses plain element-wise arithmetic in a fixed order, so results
are bitwise reproducible across runs and platforms (no BLAS reductions).
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray

from cloud_robotics_sim.world_authoring.errors import WorldAuthoringError

FloatArray = NDArray[np.float64]

_UNIT_TOLERANCE = 1e-6
_RIGID_TOLERANCE = 1e-6


class TransformError(WorldAuthoringError):
    """A matrix is not a rigid transform or a rotation is not unit length."""


def _as_matrix(value: ArrayLike, shape: tuple[int, ...], what: str) -> FloatArray:
    """Return ``value`` as a finite float64 array of the given shape."""
    array = np.asarray(value, dtype=np.float64)
    if array.shape != shape:
        raise TransformError(f"{what} must have shape {shape}, got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise TransformError(f"{what} must be finite")
    return array


def matmul(a: FloatArray, b: FloatArray) -> FloatArray:
    """Multiply two small matrices in a fixed summation order."""
    rows, inner = a.shape
    cols = b.shape[1]
    out = np.zeros((rows, cols), dtype=np.float64)
    for i in range(rows):
        for j in range(cols):
            acc = 0.0
            for k in range(inner):
                acc += a[i, k] * b[k, j]
            out[i, j] = acc
    return out


def _is_rotation(matrix: FloatArray, tol: float) -> bool:
    if not np.allclose(matrix @ matrix.T, np.eye(3), atol=tol, rtol=0.0):
        return False
    (r00, r01, r02), (r10, r11, r12), (r20, r21, r22) = matrix.tolist()
    det: float = (
        r00 * (r11 * r22 - r12 * r21)
        - r01 * (r10 * r22 - r12 * r20)
        + r02 * (r10 * r21 - r11 * r20)
    )
    return abs(det - 1.0) <= tol


def check_rigid(transform: ArrayLike, tol: float = _RIGID_TOLERANCE) -> FloatArray:
    """Validate a 4x4 homogeneous rigid transform and return it as float64.

    Raises:
        TransformError: The shape, bottom row or rotation block is not rigid.
    """
    matrix = _as_matrix(transform, (4, 4), "transform")
    if not np.allclose(matrix[3], [0.0, 0.0, 0.0, 1.0], atol=tol, rtol=0.0):
        raise TransformError("the bottom row of a transform must be [0, 0, 0, 1]")
    if not _is_rotation(matrix[:3, :3], tol):
        raise TransformError("the rotation block must be orthonormal with det +1")
    return matrix


def make_transform(
    rotation: ArrayLike | None = None, translation: ArrayLike | None = None
) -> FloatArray:
    """Build a 4x4 transform from a 3x3 rotation and a 3-vector translation."""
    matrix = np.eye(4, dtype=np.float64)
    if rotation is not None:
        matrix[:3, :3] = _as_matrix(rotation, (3, 3), "rotation")
    if translation is not None:
        matrix[:3, 3] = _as_matrix(translation, (3,), "translation")
    return matrix


def rotation_of(transform: ArrayLike) -> FloatArray:
    """Return the validated 3x3 rotation block of a rigid transform."""
    return check_rigid(transform)[:3, :3].copy()


def translation_of(transform: ArrayLike) -> FloatArray:
    """Return the translation of a rigid transform as a 3-vector."""
    return check_rigid(transform)[:3, 3].copy()


def invert_transform(transform: ArrayLike) -> FloatArray:
    """Return the inverse of a rigid transform as ``R^T`` / ``-R^T t``."""
    matrix = check_rigid(transform)
    rotation = matrix[:3, :3].T
    translation = matrix[:3, 3]
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = rotation
    out[:3, 3] = -(
        rotation[:, 0] * translation[0]
        + rotation[:, 1] * translation[1]
        + rotation[:, 2] * translation[2]
    )
    return out


def compose_transform(world_from_a: ArrayLike, a_from_b: ArrayLike) -> FloatArray:
    """Compose two rigid transforms: ``world_from_b = world_from_a @ a_from_b``."""
    return matmul(check_rigid(world_from_a), check_rigid(a_from_b))


def apply_affine(matrix: FloatArray, points: FloatArray) -> FloatArray:
    """Apply a 4x4 affine matrix to ``(n, 3)`` points without rigidity checks.

    Used for transform nodes that carry a uniform scale, where the linear block
    is ``s * R`` rather than a pure rotation.
    """
    rotation = matrix[:3, :3]
    translation = matrix[:3, 3]
    out = np.empty_like(points)
    for axis in range(3):
        out[:, axis] = (
            rotation[axis, 0] * points[:, 0]
            + rotation[axis, 1] * points[:, 1]
            + rotation[axis, 2] * points[:, 2]
            + translation[axis]
        )
    return out


def transform_points(transform: ArrayLike, points: ArrayLike) -> FloatArray:
    """Apply a rigid transform to ``(n, 3)`` points."""
    matrix = check_rigid(transform)
    array = np.asarray(points, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != 3:
        raise TransformError(f"points must have shape (n, 3), got {array.shape}")
    return apply_affine(matrix, array)


def quat_wxyz_to_matrix(quat_wxyz: ArrayLike) -> FloatArray:
    """Convert a unit quaternion in ``(w, x, y, z)`` order to a 3x3 rotation."""
    w, x, y, z = _as_matrix(quat_wxyz, (4,), "quaternion")
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    if abs(norm - 1.0) > _UNIT_TOLERANCE:
        raise TransformError(f"quaternion must be unit length (norm {norm:.9g})")
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def matrix_to_quat_wxyz(rotation: ArrayLike) -> tuple[float, float, float, float]:
    """Convert a 3x3 rotation to a unit quaternion in ``(w, x, y, z)`` order.

    The sign is fixed so that ``w >= 0`` (and positive ``x``/``y``/``z`` when
    ``w == 0``), which makes the result a canonical representation of the
    rotation.
    """
    matrix = _as_matrix(rotation, (3, 3), "rotation")
    if not _is_rotation(matrix, _RIGID_TOLERANCE):
        raise TransformError("rotation must be orthonormal with det +1")
    (r00, r01, r02), (r10, r11, r12), (r20, r21, r22) = matrix.tolist()
    trace = r00 + r11 + r22
    if trace > 0.0:
        scale = math.sqrt(trace + 1.0) * 2.0
        quat = (
            0.25 * scale,
            (r21 - r12) / scale,
            (r02 - r20) / scale,
            (r10 - r01) / scale,
        )
    elif r00 > r11 and r00 > r22:
        scale = math.sqrt(1.0 + r00 - r11 - r22) * 2.0
        quat = (
            (r21 - r12) / scale,
            0.25 * scale,
            (r01 + r10) / scale,
            (r02 + r20) / scale,
        )
    elif r11 > r22:
        scale = math.sqrt(1.0 + r11 - r00 - r22) * 2.0
        quat = (
            (r02 - r20) / scale,
            (r01 + r10) / scale,
            0.25 * scale,
            (r12 + r21) / scale,
        )
    else:
        scale = math.sqrt(1.0 + r22 - r00 - r11) * 2.0
        quat = (
            (r10 - r01) / scale,
            (r02 + r20) / scale,
            (r12 + r21) / scale,
            0.25 * scale,
        )
    if quat[0] < 0.0 or (
        quat[0] == 0.0 and next(v for v in quat[1:] if v != 0.0) < 0.0
    ):
        quat = -quat[0], -quat[1], -quat[2], -quat[3]
    return quat


def rpy_to_matrix(rpy: ArrayLike) -> FloatArray:
    """Build a rotation from URDF-style roll-pitch-yaw ``Rz(yaw) Ry(pitch) Rx(roll)``."""
    roll, pitch, yaw = _as_matrix(rpy, (3,), "rpy")
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )


def axis_angle_to_matrix(axis: ArrayLike, angle: float) -> FloatArray:
    """Build a rotation about a unit axis by ``angle`` radians (Rodrigues)."""
    x, y, z = _as_matrix(axis, (3,), "axis")
    norm = math.sqrt(x * x + y * y + z * z)
    if abs(norm - 1.0) > _UNIT_TOLERANCE:
        raise TransformError(f"axis must be unit length (norm {norm:.9g})")
    if not math.isfinite(angle):
        raise TransformError("angle must be finite")
    cos, sin = math.cos(angle), math.sin(angle)
    one = 1.0 - cos
    return np.array(
        [
            [cos + x * x * one, x * y * one - z * sin, x * z * one + y * sin],
            [y * x * one + z * sin, cos + y * y * one, y * z * one - x * sin],
            [z * x * one - y * sin, z * y * one + x * sin, cos + z * z * one],
        ],
        dtype=np.float64,
    )
