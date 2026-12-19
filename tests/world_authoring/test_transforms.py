"""Tests for rigid-transform helpers (world_authoring/transforms.py)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from numpy.testing import assert_allclose

from cloud_robotics_sim.world_authoring import transforms

ATOL = 1e-12


def _rot_x(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _rot_y(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _rot_z(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def _random_rigid(rng: np.random.Generator) -> np.ndarray:
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    rotation = transforms.axis_angle_to_matrix(
        axis, float(rng.uniform(-math.pi, math.pi))
    )
    return transforms.make_transform(rotation, rng.normal(size=3))


def test_identity_quaternion_is_the_identity_rotation():
    """Map the identity quaternion to the identity matrix."""
    assert_allclose(transforms.quat_wxyz_to_matrix([1, 0, 0, 0]), np.eye(3), atol=ATOL)


def test_quaternion_uses_wxyz_order():
    """Read a quaternion as (w, x, y, z): a half turn about z maps x to y."""
    quarter = math.cos(math.pi / 4)
    quarter_sin = math.sin(math.pi / 4)
    about_z = transforms.quat_wxyz_to_matrix([quarter, 0, 0, quarter_sin])
    assert_allclose(about_z @ [1, 0, 0], [0, 1, 0], atol=ATOL)
    about_x = transforms.quat_wxyz_to_matrix([quarter, quarter_sin, 0, 0])
    assert_allclose(about_x @ [0, 1, 0], [0, 0, 1], atol=ATOL)


def test_matrix_to_quaternion_handles_quarter_and_half_turns():
    """Return canonical (w >= 0) quaternions, including 180 degree rotations."""
    quat = transforms.matrix_to_quat_wxyz(_rot_z(math.pi / 2))
    assert_allclose(
        quat, [math.cos(math.pi / 4), 0, 0, math.sin(math.pi / 4)], atol=ATOL
    )
    assert_allclose(
        transforms.matrix_to_quat_wxyz(np.diag([1.0, -1.0, -1.0])),
        [0, 1, 0, 0],
        atol=ATOL,
    )
    assert_allclose(
        transforms.matrix_to_quat_wxyz(np.diag([-1.0, 1.0, -1.0])),
        [0, 0, 1, 0],
        atol=ATOL,
    )


def test_quaternion_round_trips_through_rotations():
    """Convert rotations to quaternions and back without losing the rotation."""
    rng = np.random.default_rng(20261219)
    for _ in range(200):
        axis = rng.normal(size=3)
        rotation = transforms.axis_angle_to_matrix(
            axis / np.linalg.norm(axis), float(rng.uniform(-math.pi, math.pi))
        )
        quat = transforms.matrix_to_quat_wxyz(rotation)
        assert quat[0] >= 0.0
        assert_allclose(transforms.quat_wxyz_to_matrix(quat), rotation, atol=1e-10)
        assert_allclose(
            transforms.quat_wxyz_to_matrix([-q for q in quat]), rotation, atol=1e-10
        )


def test_quaternion_and_rotation_must_be_unit_and_orthonormal():
    """Reject quaternions that are not unit length and matrices that do not rotate."""
    for bad in ([1, 1, 0, 0], [0, 0, 0, 0], [0.5, 0.5, 0.5, 0.4]):
        with pytest.raises(transforms.TransformError):
            transforms.quat_wxyz_to_matrix(bad)
    with pytest.raises(transforms.TransformError):
        transforms.matrix_to_quat_wxyz(np.diag([2.0, 2.0, 2.0]))
    with pytest.raises(transforms.TransformError):
        transforms.matrix_to_quat_wxyz(np.diag([1.0, 1.0, -1.0]))


def test_rpy_follows_the_urdf_convention():
    """Compose roll-pitch-yaw as Rz(yaw) Ry(pitch) Rx(roll)."""
    rng = np.random.default_rng(11)
    for _ in range(100):
        roll, pitch, yaw = rng.uniform(-math.pi, math.pi, size=3)
        expected = _rot_z(yaw) @ _rot_y(pitch) @ _rot_x(roll)
        assert_allclose(
            transforms.rpy_to_matrix([roll, pitch, yaw]), expected, atol=ATOL
        )


def test_rpy_principal_rotations():
    """Rotate about one principal axis at a time."""
    half = math.pi / 2
    assert_allclose(
        transforms.rpy_to_matrix([0, 0, half]) @ [1, 0, 0], [0, 1, 0], atol=ATOL
    )
    assert_allclose(
        transforms.rpy_to_matrix([half, 0, 0]) @ [0, 1, 0], [0, 0, 1], atol=ATOL
    )
    assert_allclose(
        transforms.rpy_to_matrix([0, half, 0]) @ [0, 0, 1], [1, 0, 0], atol=ATOL
    )


def test_axis_angle_matches_rpy_on_principal_axes():
    """Agree with the rpy rotation about the same principal axis."""
    half = math.pi / 2
    assert_allclose(
        transforms.axis_angle_to_matrix([0, 0, 1], half),
        transforms.rpy_to_matrix([0, 0, half]),
        atol=ATOL,
    )
    assert_allclose(
        transforms.axis_angle_to_matrix([1, 0, 0], half),
        transforms.rpy_to_matrix([half, 0, 0]),
        atol=ATOL,
    )
    assert_allclose(
        transforms.axis_angle_to_matrix([0, 1, 0], half),
        transforms.rpy_to_matrix([0, half, 0]),
        atol=ATOL,
    )


def test_axis_angle_needs_a_unit_axis_and_a_finite_angle():
    """Reject axes that are not unit length and angles that are not finite."""
    with pytest.raises(transforms.TransformError):
        transforms.axis_angle_to_matrix([0, 0, 2], 0.5)
    with pytest.raises(transforms.TransformError):
        transforms.axis_angle_to_matrix([0, 0, 0], 0.5)
    with pytest.raises(transforms.TransformError):
        transforms.axis_angle_to_matrix([0, 0, 1], math.nan)


def test_invert_is_the_inverse():
    """Yield a transform whose product with the original is the identity."""
    rng = np.random.default_rng(5)
    for _ in range(100):
        matrix = _random_rigid(rng)
        inverse = transforms.invert_transform(matrix)
        assert_allclose(transforms.matmul(matrix, inverse), np.eye(4), atol=ATOL)
        assert_allclose(transforms.matmul(inverse, matrix), np.eye(4), atol=ATOL)
        assert_allclose(transforms.invert_transform(inverse), matrix, atol=ATOL)


def test_compose_follows_frame_direction_names():
    """Give ``world_from_b = world_from_a @ a_from_b`` a name that states the direction."""
    rng = np.random.default_rng(6)
    world_from_a, a_from_b = _random_rigid(rng), _random_rigid(rng)
    points_b = rng.normal(size=(8, 3))
    direct = transforms.transform_points(
        world_from_a, transforms.transform_points(a_from_b, points_b)
    )
    composed = transforms.transform_points(
        transforms.compose_transform(world_from_a, a_from_b), points_b
    )
    assert_allclose(composed, direct, atol=ATOL)


def test_rotation_and_translation_accessors():
    """Split a transform into its rotation block and its translation."""
    matrix = transforms.make_transform(_rot_z(0.3), [1.0, -2.0, 3.0])
    assert_allclose(transforms.rotation_of(matrix), _rot_z(0.3), atol=ATOL)
    assert_allclose(transforms.translation_of(matrix), [1.0, -2.0, 3.0], atol=ATOL)


@pytest.mark.parametrize(
    "bad",
    [
        np.diag([2.0, 2.0, 2.0, 1.0]),  # uniform scale
        np.array(
            [
                [1.0, 0.1, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ]
        ),  # shear
        np.diag([1.0, 1.0, -1.0, 1.0]),  # reflection
        np.array(
            [
                [1.0, 0.0, 0.0, 1.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 2.0],
            ]
        ),  # bottom row
        np.full((4, 4), np.nan),
        np.eye(3),
        np.zeros((4, 3)),
    ],
)
def test_check_rigid_rejects_non_rigid_matrices(bad):
    """Reject scale, shear, reflection, a bad bottom row, NaN and bad shapes."""
    with pytest.raises(transforms.TransformError):
        transforms.check_rigid(bad)


def test_transform_points_applies_rotation_and_translation():
    """Move and rotate a set of points."""
    matrix = transforms.make_transform(_rot_z(math.pi / 2), [1.0, 0.0, 0.0])
    points = transforms.transform_points(
        matrix, np.array([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
    )
    assert_allclose(points, [[1.0, 1.0, 0.0], [-1.0, 0.0, 0.0]], atol=ATOL)
    with pytest.raises(transforms.TransformError):
        transforms.transform_points(matrix, np.zeros((2, 4)))
    with pytest.raises(transforms.TransformError):
        transforms.transform_points(matrix, np.zeros(3))


def test_apply_affine_keeps_a_uniform_scale():
    """Apply a scale-then-rotate matrix without the rigidity check."""
    matrix = transforms.make_transform(_rot_z(math.pi / 2), [0.0, 0.0, 1.0])
    matrix[:3, :3] *= 2.0
    points = transforms.apply_affine(matrix, np.array([[1.0, 0.0, 0.0]]))
    assert_allclose(points, [[0.0, 2.0, 1.0]], atol=ATOL)


def test_matmul_agrees_with_numpy_in_a_fixed_order():
    """Match NumPy's matrix product while summing in one fixed order."""
    rng = np.random.default_rng(9)
    for shape in ((4, 4), (3, 3), (3, 4)):
        left = rng.normal(size=shape)
        right = rng.normal(size=(shape[1], 5))
        assert_allclose(transforms.matmul(left, right), left @ right, atol=1e-14)
