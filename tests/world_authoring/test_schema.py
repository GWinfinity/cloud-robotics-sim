"""Tests for the world-authoring data contract models (world_authoring/schema.py)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from pydantic import ValidationError

from cloud_robotics_sim.world_authoring import expr, schema, transforms
from tests.world_authoring import programs

ATOL = 1e-9


def _receipt(kind: str | None) -> dict | None:
    if kind == "measurement":
        return programs.measured(1.0)["provenance_ref"]
    if kind == "fit":
        return programs.fitted(1.0, 0.0, 2.0)["provenance_ref"]
    if kind == "catalog":
        return programs.catalog(0.6)["provenance_ref"]
    return None


@pytest.mark.parametrize(
    ("source", "receipt", "message"),
    [
        (
            "measured",
            None,
            "source='measured' requires a MeasurementReceipt in provenance_ref, got none",
        ),
        (
            "measured",
            "fit",
            "source='measured' requires a MeasurementReceipt in provenance_ref, got FitReceipt",
        ),
        (
            "measured",
            "catalog",
            "requires a MeasurementReceipt in provenance_ref, got CatalogRef",
        ),
        (
            "fitted",
            None,
            "source='fitted' requires a FitReceipt in provenance_ref, got none",
        ),
        (
            "fitted",
            "catalog",
            "source='fitted' requires a FitReceipt in provenance_ref, got CatalogRef",
        ),
        (
            "catalog",
            None,
            "source='catalog' requires a CatalogRef in provenance_ref, got none",
        ),
        (
            "catalog",
            "measurement",
            "source='catalog' requires a CatalogRef in provenance_ref, got MeasurementReceipt",
        ),
        (
            "assumed",
            "measurement",
            "source='assumed' must not carry a provenance receipt",
        ),
        ("assumed", "fit", "must not carry a provenance receipt, got FitReceipt"),
        ("assumed", "catalog", "must not carry a provenance receipt, got CatalogRef"),
    ],
)
def test_source_must_match_its_receipt(source, receipt, message):
    """Refuse a parameter whose receipt does not back its declared source."""
    with pytest.raises(ValidationError, match=message):
        schema.ParamValue.model_validate(
            {
                "value": 1.0,
                "unit": "m",
                "source": source,
                "provenance_ref": _receipt(receipt),
            }
        )


@pytest.mark.parametrize(
    ("source", "receipt", "model"),
    [
        ("measured", "measurement", schema.MeasurementReceipt),
        ("fitted", "fit", schema.FitReceipt),
        ("catalog", "catalog", schema.CatalogRef),
        ("assumed", None, type(None)),
    ],
)
def test_valid_sources_carry_the_matching_receipt(source, receipt, model):
    """Accept each source with the receipt it requires."""
    param = schema.ParamValue.model_validate(
        {
            "value": 1.0,
            "unit": "m",
            "source": source,
            "provenance_ref": _receipt(receipt),
        }
    )
    assert isinstance(param.provenance_ref, model)
    assert param.value == "1.0"
    assert param.unit is schema.Unit.METER


@pytest.mark.parametrize(
    ("patch", "message"),
    [
        ({"valid_points": 0}, "greater than or equal to 1"),
        ({"valid_points": "120"}, "valid_points"),
        ({"valid_points": 12.0}, "valid_points"),
        ({"mask_coverage": 1.5}, "less than or equal to 1"),
        ({"mask_coverage": -0.1}, "greater than or equal to 0"),
        ({"residual": -0.001}, "greater than or equal to 0"),
        ({"measured_value": math.nan}, "measured_value"),
        ({"measured_value": math.inf}, "measured_value"),
        ({"algorithm": ""}, "at least 1 character"),
        ({"tool": "x"}, "Extra inputs are not permitted"),
    ],
)
def test_measurement_receipt_fields_are_bounded(patch, message):
    """Validate the evidence a measurement receipt has to carry."""
    with pytest.raises(ValidationError, match=message):
        schema.MeasurementReceipt.model_validate({**_receipt("measurement"), **patch})


@pytest.mark.parametrize(
    "data", [programs.measured(0.4), programs.fitted(0.4, 0.1, 0.9)]
)
def test_measured_and_fitted_values_must_be_constant(data):
    """Refuse a derived expression carrying an observation or fit receipt."""
    with pytest.raises(ValidationError, match="requires a constant value"):
        schema.ParamValue.model_validate({**data, "value": "other + 0.1"})


@pytest.mark.parametrize(
    "data", [programs.measured(0.4), programs.fitted(0.4, 0.1, 0.9)]
)
def test_unevaluable_constant_value_is_a_validation_error(data):
    """Report an unevaluable constant expression as a pydantic validation error."""
    with pytest.raises(ValidationError, match="constant value cannot be evaluated"):
        schema.ParamValue.model_validate({**data, "value": "1 / 0"})


@pytest.mark.parametrize(
    ("data", "bad_value", "field"),
    [
        (programs.measured(0.4), 0.41, "measured_value"),
        (programs.fitted(0.8, 0.5, 1.0), 0.7, "accepted_value"),
    ],
)
def test_value_must_match_the_receipt_value(data, bad_value, field):
    """Reject a parameter value that disagrees with the scalar its receipt records."""
    with pytest.raises(ValidationError, match=f"does not match receipt {field}"):
        schema.ParamValue.model_validate({**data, "value": bad_value})
    accepted = schema.ParamValue.model_validate({**data, "value": data["value"]})
    assert accepted.value.is_constant


def test_fit_receipt_reports_the_same_loss_components_before_and_after():
    """Compare a fit against the same named losses it started from."""
    with pytest.raises(ValidationError, match="same loss components"):
        schema.FitReceipt.model_validate(
            {**_receipt("fit"), "loss_after": {"silhouette": 0.1}}
        )
    with pytest.raises(ValidationError, match="loss_before"):
        schema.FitReceipt.model_validate({**_receipt("fit"), "loss_before": {}})


def test_catalog_reference_needs_a_locator():
    """Point at an entry or a page inside the catalog."""
    assert (
        schema.CatalogRef.model_validate(
            {"catalog": "ikea", "catalog_version": "2024", "page": "12"}
        ).entry_id
        is None
    )
    with pytest.raises(ValidationError, match="entry_id or a page"):
        schema.CatalogRef.model_validate({"catalog": "ikea", "catalog_version": "2024"})


def test_bounds_must_be_ordered_and_contain_constant_values():
    """Reject an inverted range and a constant that lies outside its bounds."""
    with pytest.raises(ValidationError, match="low <= high"):
        schema.ParamValue.model_validate(
            {"value": 1.0, "unit": "m", "source": "assumed", "bounds": [2.0, 1.0]}
        )
    with pytest.raises(ValidationError, match="outside bounds"):
        schema.ParamValue.model_validate(
            {"value": 1.5, "unit": "m", "source": "assumed", "bounds": [0.5, 1.0]}
        )
    schema.ParamValue.model_validate(
        {"value": 0.5, "unit": "m", "source": "assumed", "bounds": [0.5, 1.0]}
    )


def test_prior_sigma_must_be_positive_and_finite():
    """Reject a non-positive or non-finite prior width."""
    for sigma in (0, -0.1, math.inf, math.nan):
        with pytest.raises(ValidationError):
            schema.ParamValue.model_validate(
                {"value": 1.0, "unit": "m", "source": "assumed", "prior_sigma": sigma}
            )


def test_values_must_be_finite_expressions():
    """Reject non-finite numbers and anything that is not a number or a string."""
    for bad in (math.nan, math.inf, -math.inf, "1e999", True):
        with pytest.raises(ValidationError):
            schema.ParamValue.model_validate(
                {"value": bad, "unit": "m", "source": "assumed"}
            )


def test_derived_value_must_have_its_declared_unit():
    """Refuse a derived expression whose dimension disagrees with its unit."""
    length = schema.ParamValue.model_validate(programs.assumed(0.6))
    angle = schema.ParamValue.model_validate(
        {**programs.assumed("length"), "unit": "rad"}
    )
    with pytest.raises(
        schema.ParameterValueError, match="dimension 'm' but 'rad' is required"
    ):
        schema.resolve_parameters({"length": length, "angle": angle})


def test_resolve_parameters_follows_dependency_order():
    """Resolve a derived chain whatever order the table lists it in."""
    params = {
        "c": schema.ParamValue.model_validate(
            programs.assumed("a + b", "dimensionless")
        ),
        "b": schema.ParamValue.model_validate(
            programs.assumed("a * 2", "dimensionless")
        ),
        "a": schema.ParamValue.model_validate(programs.assumed(1, "dimensionless")),
    }
    assert schema.resolve_parameters(params) == {"c": 3.0, "b": 2.0, "a": 1.0}


def test_resolve_parameters_rejects_reference_cycles():
    """Name the cycle when parameters are defined in terms of each other."""
    params = {
        name: schema.ParamValue.model_validate(programs.assumed(value, "dimensionless"))
        for name, value in (("a", "b + 1"), ("b", "a + 1"), ("root", 0))
    }
    with pytest.raises(schema.ParameterCycleError, match="a -> b -> a"):
        schema.resolve_parameters(params)


def test_resolve_parameters_reports_unknown_references():
    """Name the missing parameter and the one that references it."""
    params = {
        name: schema.ParamValue.model_validate(programs.assumed(value, "m"))
        for name, value in (("door_w", "missing * 2"), ("cab_w", 0.6))
    }
    with pytest.raises(expr.UnknownParameterError, match="'missing'.*'door_w'"):
        schema.resolve_parameters(params)


def test_resolve_parameters_checks_bounds_of_derived_values():
    """Catch a derived value that leaves its bounds for a given table."""
    params = {
        name: schema.ParamValue.model_validate(data)
        for name, data in (
            ("x", programs.assumed(2.0)),
            ("y", {**programs.assumed("x * 2"), "bounds": [0.0, 3.0]}),
        )
    }
    with pytest.raises(
        schema.ParameterValueError, match="'y' resolves to 4.0, outside bounds"
    ):
        schema.resolve_parameters(params)


@pytest.mark.parametrize(
    "name", ["_a", "1a", "a-b", "a b", "", "min", "abs", "sin", "if", "örnik", "A" * 65]
)
def test_parameter_names_must_be_referenceable(name):
    """Reject names that cannot appear in an expression."""
    with pytest.raises(schema.ParameterNameError):
        schema.check_parameter_name(name)


@pytest.mark.parametrize("name", ["cab_w", "A1", "x", "door_w_2"])
def test_parameter_names_accept_plain_identifiers(name):
    """Accept ASCII identifiers that start with a letter."""
    schema.check_parameter_name(name)


def test_validate_parameter_table_checks_names_before_resolving():
    """Refuse a reserved word as a parameter key."""
    with pytest.raises(schema.ParameterNameError, match="'if'"):
        schema.validate_parameter_table(
            {"if": schema.ParamValue.model_validate(programs.assumed(1))}
        )


@pytest.mark.parametrize(
    ("unit", "dimension"),
    [
        (schema.Unit.METER, expr.LENGTH),
        (schema.Unit.RAD, expr.ANGLE),
        (schema.Unit.KG, expr.MASS),
        (schema.Unit.SECOND, expr.TIME),
        (schema.Unit.DIMENSIONLESS, expr.DIMENSIONLESS),
    ],
)
def test_units_map_to_their_dimension(unit, dimension):
    """Give every unit its physical dimension."""
    assert unit.dimension == dimension


def test_models_reject_unknown_fields_and_are_frozen():
    """Close the models against extra fields and later edits."""
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        schema.ParamValue.model_validate(
            {"value": 1.0, "unit": "m", "source": "assumed", "note": "x"}
        )
    param = schema.ParamValue.model_validate(
        {"value": 1.0, "unit": "m", "source": "assumed"}
    )
    with pytest.raises(ValidationError):
        param.value = 2.0  # type: ignore[misc]


def test_rigid_transform_normalizes_a_unit_quaternion_within_tolerance():
    """Accept a quaternion that is unit length up to 1e-6 and store it normalized."""
    pose = schema.RigidTransform(xyz_m=(0, 0, 1), quat_wxyz=(0.707107, 0, 0, 0.707107))
    assert math.sqrt(sum(q * q for q in pose.quat_wxyz)) == pytest.approx(
        1.0, abs=1e-12
    )
    assert pose.matrix()[2, 3] == 1.0


@pytest.mark.parametrize(
    ("quat", "message"),
    [
        ((1, 1, 0, 0), "unit length"),
        ((0, 0, 0, 0), "unit length"),
        ((0.5, 0.5, 0.5, 0.4), "unit length"),
        ((math.nan, 0, 0, 1), "finite"),
    ],
)
def test_rigid_transform_rejects_non_unit_quaternions(quat, message):
    """Reject quaternions that are not finite or not unit length."""
    with pytest.raises(ValidationError, match=message):
        schema.RigidTransform(xyz_m=(0, 0, 0), quat_wxyz=quat)


def test_a_half_turn_quaternion_about_the_diagonal_is_unit_length():
    """Accept (0.5, 0.5, 0.5, 0.5): a valid 120 degree rotation."""
    pose = schema.RigidTransform(xyz_m=(0, 0, 0), quat_wxyz=(0.5, 0.5, 0.5, 0.5))
    assert_allclose(
        transforms.matmul(pose.matrix()[:3, :3], pose.matrix()[:3, :3].T),
        np.eye(3),
        atol=ATOL,
    )


def test_rigid_transform_round_trips_through_matrices():
    """Convert a pose to a 4x4 matrix and back without changing it."""
    rng = np.random.default_rng(3)
    for _ in range(50):
        axis = rng.normal(size=3)
        matrix = transforms.make_transform(
            transforms.axis_angle_to_matrix(
                axis / np.linalg.norm(axis), float(rng.uniform(-3, 3))
            ),
            rng.normal(size=3),
        )
        pose = schema.RigidTransform.from_matrix(matrix)
        assert_allclose(pose.matrix(), matrix, atol=ATOL)
        # A matrix round trip is exact only up to floating-point error.
        assert_allclose(
            schema.RigidTransform.from_matrix(pose.matrix()).matrix(),
            pose.matrix(),
            atol=1e-12,
        )
        assert_allclose(
            transforms.matmul(pose.matrix(), pose.inverse().matrix()),
            np.eye(4),
            atol=ATOL,
        )


def test_identity_and_inverse_of_rigid_transforms():
    """Return the identity pose and the pose of the opposite direction."""
    assert_allclose(schema.RigidTransform.identity().matrix(), np.eye(4), atol=ATOL)
    pose = schema.RigidTransform.from_matrix(
        transforms.make_transform(_rot_z(0.7), [1.0, 2.0, 3.0])
    )
    assert_allclose(
        transforms.matmul(pose.matrix(), pose.inverse().matrix()), np.eye(4), atol=ATOL
    )
    assert_allclose(pose.inverse().inverse().matrix(), pose.matrix(), atol=ATOL)


def _rot_z(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _camera(rotation=None, xyz=(0.0, 0.0, 0.0), skew=0.0) -> schema.CameraCalibration:
    pose = (
        schema.RigidTransform.identity()
        if rotation is None
        else schema.RigidTransform.from_matrix(transforms.make_transform(rotation, xyz))
    )
    return schema.CameraCalibration.model_validate(
        {
            "width": 640,
            "height": 480,
            "K": [[100.0, skew, 320.0], [0.0, 100.0, 240.0], [0.0, 0.0, 1.0]],
            "world_from_cam": {
                "xyz_m": list(pose.xyz_m),
                "quat_wxyz": list(pose.quat_wxyz),
            },
        }
    )


def test_projection_matches_a_hand_computed_pixel():
    """Project a known camera-frame point to its analytic pixel."""
    camera = _camera()
    pixels, depth = camera.project_points([[0.5, -0.25, 2.0]])
    assert_allclose(pixels, [[345.0, 227.5]], atol=ATOL)
    assert_allclose(depth, [2.0], atol=ATOL)
    lifted = camera.unproject_pixels(pixels, depth)
    assert_allclose(lifted, [[0.5, -0.25, 2.0]], atol=ATOL)


def test_camera_uses_the_optical_convention():
    """Look along +z with +x to the right and +y down in the image."""
    camera = _camera()
    pixels, depth = camera.project_points([[0.0, 0.0, 2.0]])
    assert_allclose(pixels, [[320.0, 240.0]], atol=ATOL)
    assert_allclose(depth, [2.0])
    right, _ = camera.project_points([[0.1, 0.0, 2.0]])
    down, _ = camera.project_points([[0.0, 0.1, 2.0]])
    assert right[0, 0] > 320.0 and right[0, 1] == 240.0
    assert down[0, 1] > 240.0 and down[0, 0] == 320.0


def test_world_from_cam_is_camera_to_world():
    """Treat ``world_from_cam`` as the camera-to-world transform, never its inverse.

    A point 2 m in front of the lens, placed independently from the camera
    pose, must land on the principal point at depth 2.
    """
    rotation = transforms.rpy_to_matrix([0.3, 2.5, -0.4])
    xyz = np.array([1.0, -2.0, 3.0])
    camera = _camera(rotation, xyz=xyz)
    ahead = xyz + 2.0 * (rotation @ [0.0, 0.0, 1.0])
    pixels, depth = camera.project_points([ahead])
    assert_allclose(pixels, [[320.0, 240.0]], atol=ATOL)
    assert_allclose(depth, [2.0], atol=ATOL)
    right, _ = camera.project_points([ahead + 0.1 * (rotation @ [1.0, 0.0, 0.0])])
    down, _ = camera.project_points([ahead + 0.1 * (rotation @ [0.0, 1.0, 0.0])])
    assert right[0, 0] > 320.0 and right[0, 1] == pytest.approx(240.0)
    assert down[0, 1] > 240.0 and down[0, 0] == pytest.approx(320.0)
    # A pose of the opposite direction describes a different camera: the
    # same world point no longer lands on the principal point at depth 2.
    inverted = schema.CameraCalibration.model_validate(
        {**camera.model_dump(), "world_from_cam": camera.cam_from_world.model_dump()}
    )
    assert not _projects_to(inverted, ahead, pixels, depth)


def _projects_to(
    camera: schema.CameraCalibration,
    point: np.ndarray,
    pixels: np.ndarray,
    depth: np.ndarray,
) -> bool:
    try:
        got_pixels, got_depth = camera.project_points([point])
    except schema.CameraGeometryError:
        return False
    return bool(
        np.allclose(got_pixels, pixels, atol=ATOL)
        and np.allclose(got_depth, depth, atol=ATOL)
    )


def test_a_looking_down_camera_sees_the_floor_below_it():
    """Place a camera 5 m up, pitched upside down, so it looks straight down."""
    camera = _camera(transforms.rpy_to_matrix([math.pi, 0.0, 0.0]), xyz=(0.0, 0.0, 5.0))
    pixels, depth = camera.project_points([[0.0, 0.0, 0.0]])
    assert_allclose(pixels, [[320.0, 240.0]], atol=ATOL)
    assert_allclose(depth, [5.0], atol=ATOL)


def test_cam_from_world_is_the_inverse_of_world_from_cam():
    """Make the two named directions consistent with each other."""
    camera = _camera(_rot_z(0.4), xyz=(1.0, -2.0, 0.5), skew=3.0)
    assert_allclose(
        transforms.matmul(
            camera.world_from_cam.matrix(), camera.cam_from_world.matrix()
        ),
        np.eye(4),
        atol=ATOL,
    )


def test_project_and_unproject_round_trip_with_skew_and_rotation():
    """Lift pixels with a known depth back to the same world points."""
    camera = _camera(_rot_z(0.9), xyz=(0.3, -0.2, 1.1), skew=7.0)
    rng = np.random.default_rng(4)
    points = rng.normal(size=(200, 3)) + np.array([0.0, 0.0, 4.0])
    pixels, depth = camera.project_points(points)
    assert_allclose(camera.unproject_pixels(pixels, depth), points, atol=1e-9)


def test_projection_rejects_points_on_or_behind_the_image_plane():
    """Refuse to project points with non-positive depth."""
    camera = _camera()
    for point in ([0.0, 0.0, 0.0], [0.1, 0.1, -1.0]):
        with pytest.raises(schema.CameraGeometryError, match="behind the image plane"):
            camera.project_points([point])
    with pytest.raises(schema.CameraGeometryError, match="\\(n, 3\\)"):
        camera.project_points([0.0, 0.0, 1.0])
    with pytest.raises(schema.CameraGeometryError, match="finite"):
        camera.project_points([[math.nan, 0.0, 1.0]])


def test_unproject_rejects_bad_depth_and_shapes():
    """Refuse non-positive depth and mismatched pixel and depth arrays."""
    camera = _camera()
    pixels = [[320.0, 240.0], [100.0, 100.0]]
    for depth in ([1.0, 0.0], [1.0, -1.0], [1.0, math.nan], [1.0]):
        with pytest.raises(schema.CameraGeometryError):
            camera.unproject_pixels(pixels, depth)
    with pytest.raises(schema.CameraGeometryError, match="\\(n, 2\\)"):
        camera.unproject_pixels([320.0, 240.0, 1.0], [1.0])
    for bad_uv in (
        [[math.nan, 240.0], [100.0, 100.0]],
        [[320.0, math.inf], [100.0, 100.0]],
        [[320.0, 240.0], [-math.inf, 100.0]],
    ):
        with pytest.raises(schema.CameraGeometryError, match="pixels must be finite"):
            camera.unproject_pixels(bad_uv, [1.0, 1.0])


def _camera_payload() -> dict:
    return {
        "width": 640,
        "height": 480,
        "K": [[100.0, 0.0, 320.0], [0.0, 100.0, 240.0], [0.0, 0.0, 1.0]],
        "world_from_cam": {"xyz_m": [0, 0, 0], "quat_wxyz": [1, 0, 0, 0]},
    }


CAMERA_CASES = [
    (lambda p: p["K"][0].__setitem__(0, 0.0), "focal lengths must be positive"),
    (lambda p: p["K"][1].__setitem__(1, -10.0), "focal lengths must be positive"),
    (lambda p: p["K"][1].__setitem__(0, 1.0), "upper-triangular"),
    (lambda p: p["K"][2].__setitem__(0, 1.0), "last row"),
    (lambda p: p.__setitem__("width", 0), "greater than or equal to 1"),
    (lambda p: p.__setitem__("width", "640"), "width"),
    (lambda p: p.__setitem__("width", 640.0), "width"),
    (lambda p: p.__setitem__("height", 2.5), "height"),
    (lambda p: p.__setitem__("lens", "wide"), "Extra inputs are not permitted"),
]


@pytest.mark.parametrize(("mutate", "message"), CAMERA_CASES)
def test_camera_validation_rejects_bad_intrinsics(mutate, message):
    """Validate the pinhole intrinsics and the image size."""
    payload = _camera_payload()
    mutate(payload)
    with pytest.raises(ValidationError, match=message):
        schema.CameraCalibration.model_validate(payload)


def test_camera_intrinsics_round_trip_through_json():
    """Keep the intrinsics exact across a JSON round trip."""
    camera = _camera(_rot_z(0.2), xyz=(0.1, 0.2, 0.3), skew=1.5)
    again = schema.CameraCalibration.model_validate_json(camera.model_dump_json())
    assert again == camera
    assert_array_equal(again.intrinsics(), camera.intrinsics())
    assert camera.intrinsics().shape == (3, 3)
