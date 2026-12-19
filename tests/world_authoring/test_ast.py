"""Tests for the ProgramAST contract (world_authoring/ast.py)."""

from __future__ import annotations

import json
import re
import typing

import numpy as np
import pytest
from numpy.testing import assert_allclose
from pydantic import ValidationError

from cloud_robotics_sim.world_authoring import ast as wa_ast
from cloud_robotics_sim.world_authoring import geometry, schema
from tests.world_authoring import programs

HALF_PI = programs.HALF_PI


@pytest.fixture
def cabinet() -> wa_ast.ProgramAST:
    """Return the hinged cabinet program."""
    return wa_ast.ProgramAST.model_validate(programs.cabinet_program())


@pytest.fixture
def drawer() -> wa_ast.ProgramAST:
    """Return the box with a sliding drawer and a fixed lid."""
    return wa_ast.ProgramAST.model_validate(programs.drawer_program())


def _rejects(program: dict, message: str) -> None:
    """Assert that ``program`` is refused with ``message`` in the error."""
    with pytest.raises(ValidationError, match=re.escape(message)):
        wa_ast.ProgramAST.model_validate(program)


def _handle(program: dict) -> dict:
    """Return the transform node that places the door handle."""
    return program["parts"][1]["visual"][1]["children"][0]


def _body_box(program: dict) -> dict:
    """Return the box node of the cabinet body."""
    return program["parts"][0]["visual"][0]


def _door_visual(program: dict) -> list:
    """Return the visual solids of the door, to append extra nodes to."""
    return program["parts"][1]["visual"]


def _add_cycle(program: dict) -> None:
    """Make the door the parent of the body, next to a separate root."""
    program["parts"].append({"part_id": "stand", "visual": [programs.box((1, 1, 1))]})
    program["joints"].append(
        {"joint_id": "back", "parent": "door", "child": "body", "joint_type": "fixed"}
    )


def _duplicate_joint_id(program: dict) -> None:
    """Add a second joint that reuses the name ``hinge``."""
    program["parts"].append({"part_id": "lid", "visual": [programs.box((1, 1, 1))]})
    program["joints"].append(
        {
            "joint_id": "hinge",
            "parent": "body",
            "child": "lid",
            "joint_type": "fixed",
        }
    )


def _add_dimensionless_parameter(program: dict) -> None:
    """Declare a dimensionless parameter next to the lengths."""
    program["params"]["ratio"] = programs.assumed(0.5, "dimensionless")


TREE_CASES = [
    (
        "a second root part",
        lambda p: p["parts"].append(
            {"part_id": "orphan", "visual": [programs.box((1, 1, 1))]}
        ),
        "the kinematic tree needs exactly one root part, found 2: ['body', 'orphan']",
    ),
    ("a joint cycle", _add_cycle, "joint cycle through part 'body'"),
    (
        "a part with two parent joints",
        lambda p: p["joints"].append(
            {
                "joint_id": "strap",
                "parent": "body",
                "child": "door",
                "joint_type": "fixed",
            }
        ),
        "part 'door' is the child of both joint 'hinge' and joint 'strap'",
    ),
    (
        "an unknown parent part",
        lambda p: p["joints"][0].update(parent="ghost"),
        "joint 'hinge' refers to unknown parent part 'ghost'",
    ),
    (
        "an unknown child part",
        lambda p: p["joints"][0].update(child="ghost"),
        "joint 'hinge' refers to unknown child part 'ghost'",
    ),
    (
        "a duplicate part id",
        lambda p: p["parts"][1].update(part_id="body"),
        "duplicate part_id 'body'",
    ),
    ("a duplicate joint id", _duplicate_joint_id, "duplicate joint_id 'hinge'"),
    (
        "a joint from a part to itself",
        lambda p: p["joints"][0].update(child="body"),
        "parent and child must be different parts",
    ),
    ("no parts at all", lambda p: p.__setitem__("parts", []), "at least 1 item"),
]

UNIT_CASES = [
    (
        "an unknown parameter",
        lambda p: _body_box(p).__setitem__("size", ["nope", 0.4, 0.8]),
        "parts['body'].visual[0].size[0]: unknown parameter 'nope'",
    ),
    (
        "an angle in a metre field",
        lambda p: _body_box(p).__setitem__("size", ["half_pi", 0.4, 0.8]),
        "size[0]: expression 'half_pi' has dimension 'rad' but 'm' is required",
    ),
    (
        "a metre in an angle field",
        lambda p: _handle(p)["rotation"].__setitem__("rpy", [0, "cab_w", 0]),
        "rotation.rpy[1]: expression 'cab_w' has dimension 'm' but 'rad' is required",
    ),
    (
        "the product of two lengths in a metre field",
        lambda p: _body_box(p).__setitem__("size", ["cab_w * cab_d", 0.4, 0.8]),
        "expression 'cab_w * cab_d' has dimension 'm^2' but 'm' is required",
    ),
    (
        "a length added to an angle",
        lambda p: _body_box(p).__setitem__("size", ["cab_w + half_pi", 0.4, 0.8]),
        "cannot combine 'm' with 'rad'",
    ),
    (
        "the sine of a length",
        lambda p: _body_box(p).__setitem__("size", ["sin(cab_w)", 0.4, 0.8]),
        "sin() needs an angle in radians, got 'm'",
    ),
    (
        "a dimensionless parameter added to a length",
        lambda p: (
            _add_dimensionless_parameter(p),
            _body_box(p).__setitem__("size", ["cab_w + ratio", 0.4, 0.8]),
        ),
        "cannot combine 'm' with 'dimensionless'",
    ),
    (
        "a length used as a scale factor",
        lambda p: _handle(p).__setitem__("scale", "cab_w"),
        "children[0].scale: expression 'cab_w' has dimension 'm' but 'dimensionless' is required",
    ),
    (
        "an angle as a translation",
        lambda p: _handle(p).__setitem__("translate", ["half_pi", 0, "cab_h/2"]),
        "children[0].translate[0]: expression 'half_pi' has dimension 'rad' but 'm' is required",
    ),
    (
        "a revolute limit in metres",
        lambda p: p["joints"][0].update(upper="cab_w"),
        "joints['hinge'].upper: a revolute joint is limited in rad, but expression 'cab_w' has dimension 'm'",
    ),
]

NUMERIC_CASES = [
    (
        "a negative size",
        lambda p: _body_box(p).__setitem__("size", [-1, 0.4, 0.8]),
        "size[x] must be positive, got -1.0",
    ),
    (
        "a zero size",
        lambda p: _body_box(p).__setitem__("size", [0, 0.4, 0.8]),
        "size[x] must be positive, got 0.0",
    ),
    (
        "a negative radius",
        lambda p: _handle(p)["geometry"].update(radius=-0.01),
        ".radius must be positive, got -0.01",
    ),
    (
        "a zero cylinder height",
        lambda p: _handle(p)["geometry"].update(height=0),
        ".height must be positive, got 0.0",
    ),
    (
        "a zero sphere radius",
        lambda p: _door_visual(p).append(
            {"kind": "sphere", "radius": 0, "segments": 8}
        ),
        ".radius must be positive, got 0.0",
    ),
    (
        "a zero polygon depth",
        lambda p: _door_visual(p).append(
            programs.polygon_part(programs.square(0.1), depth=0)
        ),
        ".depth must be positive, got 0.0",
    ),
    (
        "a concave polygon",
        lambda p: _door_visual(p).append(
            programs.polygon_part([(0, 0), (2, 0), (2, 2), (1, 1), (0, 2)])
        ),
        "is not a strictly convex polygon",
    ),
    (
        "a collinear polygon",
        lambda p: _door_visual(p).append(
            programs.polygon_part([(0, 0), (1, 0), (2, 0)])
        ),
        "is not a strictly convex polygon",
    ),
    (
        "a repeated vertex",
        lambda p: _door_visual(p).append(
            programs.polygon_part(programs.square(0.1) + [programs.square(0.1)[0]])
        ),
        "has a zero-length edge",
    ),
    (
        "a zero scale",
        lambda p: _handle(p).__setitem__("scale", 0),
        ".scale must be positive, got 0.0",
    ),
    (
        "a negative scale",
        lambda p: _handle(p).__setitem__("scale", -1),
        ".scale must be positive, got -1.0",
    ),
    (
        "a lower limit above the upper limit",
        lambda p: p["joints"][0].update(lower=2.0),
        "joints['hinge']: lower limit 2.0 is above upper limit",
    ),
    (
        "a rest position outside the limits",
        lambda p: p["joints"][0].update(q0=2.0),
        "joints['hinge']: rest position 2.0 lies outside limits",
    ),
    (
        "a non-unit joint axis",
        lambda p: p["joints"][0].update(axis=[0, 0, -2]),
        "joint 'hinge': axis must be unit length, got norm 2",
    ),
]


def test_a_valid_program_resolves_its_parameters(cabinet):
    """Resolve every parameter of the cabinet, including the derived door width."""
    values = cabinet.resolve_parameters()
    assert cabinet.root_part_id == "body"
    assert values["door_w"] == pytest.approx(0.58)
    assert values["cab_h"] == pytest.approx(0.8)
    assert values["hinge_max"] == pytest.approx(1.7453292519943295)
    assert [part.part_id for part in cabinet.parts] == ["body", "door"]
    assert cabinet.joints[0].joint_type is schema.JointType.REVOLUTE


def test_a_shared_parameter_drives_every_dependent():
    """Let one ``cab_w`` set the body width, the door width and the handle position."""
    narrow = wa_ast.ProgramAST.model_validate(programs.cabinet_program())
    wide = wa_ast.ProgramAST.model_validate(
        programs.edited(
            programs.cabinet_program(),
            lambda p: p["params"].update(cab_w=programs.catalog(1.0)),
        )
    )
    narrow_values, wide_values = narrow.resolve_parameters(), wide.resolve_parameters()
    for values in (narrow_values, wide_values):
        # The relation between the shared parameter and its dependent is exact.
        assert values["door_w"] - (values["cab_w"] - 2 * values["gap"]) == 0.0
    assert narrow_values["door_w"] == pytest.approx(0.58)
    assert wide_values["door_w"] == pytest.approx(0.98)

    def door_width(program: wa_ast.ProgramAST, values: dict) -> float:
        low, high = (
            geometry.build_part_geometry(program, values)["door"].visual[0].bounds()
        )
        return float(high[0] - low[0])

    assert door_width(narrow, narrow_values) == pytest.approx(0.58)
    assert door_width(wide, wide_values) == pytest.approx(0.98)


def test_expressions_are_stored_in_canonical_form(cabinet):
    """Serialize expressions as minimal canonical text."""
    data = json.loads(cabinet.model_dump_json())
    assert data["parts"][1]["visual"][0]["translate"] == [
        "door_w / 2",
        "-door_t / 2",
        "cab_h / 2",
    ]
    assert data["params"]["door_w"]["value"] == "cab_w - 2 * gap"
    assert data["params"]["cab_d"]["provenance_ref"]["kind"] == "measurement"


def test_json_round_trip_is_stable(cabinet):
    """Recreate an identical program from its own JSON."""
    text = cabinet.model_dump_json()
    again = wa_ast.ProgramAST.model_validate_json(text)
    assert again == cabinet
    assert again.model_dump_json() == text
    assert wa_ast.ProgramAST.model_validate(cabinet.model_dump()) == cabinet


def test_json_schema_is_generated_for_tool_descriptions():
    """Expose the contract as JSON Schema for MCP tool descriptions."""
    json_schema = wa_ast.ProgramAST.model_json_schema()
    boxed = json.dumps(json_schema)
    for tag in (
        "box",
        "cylinder",
        "sphere",
        "extruded_polygon",
        "convex_part",
        "transform",
        "union_parts",
    ):
        assert tag in boxed
    for tag in ("axis_angle", "rpy", "measurement", "fit", "catalog"):
        assert tag in boxed


@pytest.mark.parametrize(
    ("what", "mutate", "message"), TREE_CASES, ids=[c[0] for c in TREE_CASES]
)
def test_the_tree_must_have_one_root_and_no_cycles(what, mutate, message):
    """Refuse ``what``."""
    _rejects(programs.edited(programs.cabinet_program(), mutate), message)


@pytest.mark.parametrize(
    ("what", "mutate", "message"), UNIT_CASES, ids=[c[0] for c in UNIT_CASES]
)
def test_every_expression_must_fit_the_unit_of_its_field(what, mutate, message):
    """Refuse ``what``."""
    _rejects(programs.edited(programs.cabinet_program(), mutate), message)


@pytest.mark.parametrize(
    ("what", "mutate", "message"), NUMERIC_CASES, ids=[c[0] for c in NUMERIC_CASES]
)
def test_numeric_constraints_hold_for_the_declared_values(what, mutate, message):
    """Refuse ``what``."""
    _rejects(programs.edited(programs.cabinet_program(), mutate), message)


def test_prismatic_limits_are_in_metres():
    """Refuse an angle as the travel limit of a prismatic joint."""

    def use_angle(program: dict) -> None:
        program["params"]["tilt"] = programs.assumed(0.5, "rad")
        program["joints"][0]["upper"] = "tilt"

    _rejects(
        programs.edited(programs.drawer_program(), use_angle),
        "a prismatic joint is limited in m",
    )


def test_a_clockwise_polygon_is_accepted_and_normalized(drawer):
    """Accept either winding of a convex polygon."""
    triangle = [(0.0, 0.0), (0.2, 0.0), (0.0, 0.2)]
    for points in (triangle, triangle[::-1]):
        program = programs.edited(
            programs.drawer_program(),
            lambda p: p["parts"][1].__setitem__(
                "visual", [programs.polygon_part(points)]
            ),
        )
        validated = wa_ast.ProgramAST.model_validate(program)
        mesh = geometry.build_part_geometry(validated, validated.resolve_parameters())[
            "drawer"
        ].visual[0]
        # Triangle area 0.2 * 0.2 / 2, extruded by 0.1.
        assert mesh.volume() == pytest.approx(0.002, abs=1e-12)


def test_fixed_joints_carry_no_motion_fields():
    """Refuse limits, actuator fields and an axis on a fixed joint."""

    def make_fixed(program: dict) -> None:
        program["joints"][0]["joint_type"] = "fixed"

    _rejects(
        programs.edited(programs.cabinet_program(), make_fixed),
        "a fixed joint must not declare lower, upper, q0, effort, velocity",
    )

    def keep_only_axis(program: dict) -> None:
        make_fixed(program)
        for field in ("lower", "upper", "q0", "effort", "velocity"):
            del program["joints"][0][field]

    _rejects(
        programs.edited(programs.cabinet_program(), keep_only_axis),
        "a fixed joint must not declare an axis",
    )

    def bare_fixed(program: dict) -> None:
        keep_only_axis(program)
        del program["joints"][0]["axis"]

    fixed = wa_ast.ProgramAST.model_validate(
        programs.edited(programs.cabinet_program(), bare_fixed)
    )
    assert fixed.joints[0].joint_type is schema.JointType.FIXED
    assert wa_ast.joint_limits(fixed.joints[0], fixed.resolve_parameters()) is None
    assert wa_ast.joint_rest_position(fixed.joints[0], {}) == 0.0


def _bare_fixed_with_axis(axis: list[str]) -> dict:
    def mutate(program: dict) -> None:
        program["joints"][0].update(joint_type="fixed", axis=axis)
        for field in ("lower", "upper", "q0", "effort", "velocity"):
            del program["joints"][0][field]

    return programs.edited(programs.cabinet_program(), mutate)


@pytest.mark.parametrize(
    "axis", [["0.0", "0.0", "1.0"], ["0", "0.0", "1.000"], ["0 + 0.0", "0.0", "1.0"]]
)
def test_a_fixed_joint_takes_the_default_axis_in_any_spelling(axis):
    """A URDF import hands a fixed joint the default axis; its spelling is not an error."""
    fixed = wa_ast.ProgramAST.model_validate(_bare_fixed_with_axis(axis))
    assert fixed.joints[0].joint_type is schema.JointType.FIXED


@pytest.mark.parametrize(
    "axis", [["1.0", "0.0", "0.0"], ["0.0", "0.0", "-1.0"], ["cab_w", "0.0", "1.0"]]
)
def test_a_fixed_joint_still_refuses_another_axis(axis):
    """Any other axis, constant or parametric, is still refused."""
    _rejects(_bare_fixed_with_axis(axis), "a fixed joint must not declare an axis")


@pytest.mark.parametrize(
    ("patch", "message"),
    [
        ({"effort": 0}, "greater than 0"),
        ({"effort": -1.0}, "greater than 0"),
        ({"effort": float("inf")}, "finite"),
        ({"velocity": -2.0}, "greater than 0"),
        ({"damping": -0.1}, "greater than or equal to 0"),
        ({"stiffness": -1.0}, "greater than or equal to 0"),
        ({"lower": None}, "given together"),
        ({"upper": None}, "given together"),
    ],
)
def test_joint_actuator_and_limit_fields_are_bounded(patch, message):
    """Refuse an unbounded or inconsistent joint field."""
    _rejects(
        programs.edited(
            programs.cabinet_program(), lambda p: p["joints"][0].update(patch)
        ),
        message,
    )


@pytest.mark.parametrize("segments", [2, 129, 12.0, True, "12"])
def test_segment_counts_are_integers_in_range(segments):
    """Refuse a segment count outside 3 to 128 or not given as an integer."""

    def set_segments(program: dict) -> None:
        _handle(program)["geometry"]["segments"] = segments

    with pytest.raises(ValidationError):
        wa_ast.ProgramAST.model_validate(
            programs.edited(programs.cabinet_program(), set_segments)
        )


@pytest.mark.parametrize("density", [0, -1.0, float("inf"), "wood"])
def test_density_must_be_a_positive_finite_number(density):
    """Refuse a density that is not a positive finite number."""
    with pytest.raises(ValidationError):
        wa_ast.ProgramAST.model_validate(
            programs.edited(
                programs.cabinet_program(),
                lambda p: p["parts"][0].update(density_kg_m3=density),
            )
        )


@pytest.mark.parametrize("part_id", ["a/b", "", " door", "a" * 65, "a b"])
def test_part_ids_are_safe_slugs(part_id):
    """Refuse ids that could not be used as a stable file or tool name."""
    with pytest.raises(ValidationError):
        wa_ast.ProgramAST.model_validate(
            programs.edited(
                programs.cabinet_program(),
                lambda p: p["parts"][1].update(part_id=part_id),
            )
        )


def test_convex_part_references_a_content_hash():
    """Require ``sha256:`` plus 64 hexadecimal digits as a mesh reference."""
    for bad in (
        "abc",
        "sha256:123",
        "md5:" + "ab" * 32,
        "sha256:" + "AB" * 32,
        "sha256:" + "g" * 64,
    ):
        with pytest.raises(ValidationError):
            wa_ast.ProgramAST.model_validate(
                programs.edited(
                    programs.drawer_program(),
                    lambda p: p["parts"][2].__setitem__(
                        "visual", [{"kind": "convex_part", "mesh_ref": bad}]
                    ),
                )
            )


def test_unknown_fields_and_node_kinds_are_refused(cabinet):
    """Close the node types against typos and unlisted kinds."""
    program = cabinet.model_dump()
    program["parts"][0]["widht"] = 1
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        wa_ast.ProgramAST.model_validate(program)
    program = cabinet.model_dump()
    program["parts"][0]["visual"][0]["kind"] = "mesh"
    with pytest.raises(
        ValidationError, match="does not match any of the expected tags"
    ):
        wa_ast.ProgramAST.model_validate(program)


def test_the_schema_version_is_pinned(cabinet):
    """Refuse a program written for another version of the contract."""
    program = cabinet.model_dump()
    program["schema_version"] = 2
    with pytest.raises(ValidationError):
        wa_ast.ProgramAST.model_validate(program)


def test_parameter_evidence_is_enforced_inside_a_program(cabinet):
    """Refuse a ``measured`` parameter that carries no measurement receipt."""
    program = cabinet.model_dump()
    program["params"]["gap"] = {"value": 0.01, "unit": "m", "source": "measured"}
    with pytest.raises(
        ValidationError, match=r"(?s)params.gap.*requires a MeasurementReceipt"
    ):
        wa_ast.ProgramAST.model_validate(program)


def test_a_parameter_reference_cycle_is_refused(cabinet):
    """Refuse parameters that are defined in terms of each other."""
    program = cabinet.model_dump()
    program["params"]["gap"]["value"] = "door_w / 2"
    with pytest.raises(ValidationError, match="cycle: gap -> door_w -> gap"):
        wa_ast.ProgramAST.model_validate(program)


def test_a_program_is_frozen_and_closed(cabinet):
    """Refuse edits that would bypass validation."""
    with pytest.raises(ValidationError):
        cabinet.parts = ()  # type: ignore[misc]
    with pytest.raises(ValidationError):
        cabinet.joints[0].effort = -1.0  # type: ignore[misc]


def test_numeric_constraints_are_rechecked_for_new_parameter_values(cabinet):
    """Re-run the numeric checks when an optimizer proposes other values."""
    values = cabinet.resolve_parameters()
    wa_ast.validate_resolved_values(cabinet, values)
    with pytest.raises(
        wa_ast.ResolvedValueError, match=r"size\[x\] must be positive, got -0.6"
    ):
        wa_ast.validate_resolved_values(cabinet, {**values, "cab_w": -0.6})
    with pytest.raises(wa_ast.ResolvedValueError, match="unknown parameter 'cab_w'"):
        wa_ast.validate_resolved_values(
            cabinet, {name: v for name, v in values.items() if name != "cab_w"}
        )


def test_expression_bindings_name_their_path_and_unit(cabinet):
    """Walk every expression of a node with the unit its field declares."""
    handle = cabinet.parts[1].visual[1]
    bindings = {b.path: b.unit for b in wa_ast.iter_expr_bindings(handle)}
    assert bindings == {
        "children[0].translate[0]": schema.Unit.METER,
        "children[0].translate[1]": schema.Unit.METER,
        "children[0].translate[2]": schema.Unit.METER,
        "children[0].rotation.rpy[0]": schema.Unit.RAD,
        "children[0].rotation.rpy[1]": schema.Unit.RAD,
        "children[0].rotation.rpy[2]": schema.Unit.RAD,
        "children[0].geometry.radius": schema.Unit.METER,
        "children[0].geometry.height": schema.Unit.METER,
    }


def test_an_optional_expression_field_may_be_absent():
    """Skip expression fields that are not given."""
    box = wa_ast.Box.model_validate({"size": [1, 2, 3]})
    assert [b.path for b in wa_ast.iter_expr_bindings(box)] == [
        "size[0]",
        "size[1]",
        "size[2]",
    ]
    transform = wa_ast.Transform.model_validate({"geometry": box})
    assert [b.path for b in wa_ast.iter_expr_bindings(transform)] == [
        "geometry.size[0]",
        "geometry.size[1]",
        "geometry.size[2]",
    ]


def test_nested_transforms_express_a_rotation_about_a_pivot():
    """Rotate about a pivot with three nested transforms.

    A node applies its own ``translate`` after its ``rotation``, so the shift
    onto the pivot has to be an inner node of its own; the result is
    ``p + R * (x - p)``.
    """
    cube = programs.box((0.2, 0.2, 0.2))
    spin = {"kind": "axis_angle", "axis": "z", "angle": HALF_PI}
    # A cube centred on the origin, swung a quarter turn about the pivot at
    # (1, 0, 0): its centre lands at (1, 0, 0) + Rz(90) * (-1, 0, 0) = (1, -1, 0).
    around_pivot = programs.placed(
        programs.placed(programs.placed(cube, (-1.0, 0.0, 0.0)), rotation=spin),
        (1.0, 0.0, 0.0),
    )
    in_place = programs.placed(programs.placed(cube, rotation=spin), (1.0, -1.0, 0.0))
    program = wa_ast.ProgramAST.model_validate(
        {
            "params": {},
            "parts": [{"part_id": "part", "visual": [around_pivot, in_place]}],
        }
    )
    pivoted, direct = geometry.build_part_geometry(program, {})["part"].visual
    low, high = pivoted.bounds()
    assert_allclose(low, [0.9, -1.1, -0.1], atol=1e-12)
    assert_allclose(high, [1.1, -0.9, 0.1], atol=1e-12)
    assert_allclose(
        np.sort(pivoted.vertices, axis=0), np.sort(direct.vertices, axis=0), atol=1e-12
    )


def test_a_two_level_pivot_is_not_the_same_rotation():
    """Show why the pivot needs three levels: two only rotate about the origin."""
    cube = programs.box((0.2, 0.2, 0.2))
    spin = {"kind": "axis_angle", "axis": "z", "angle": HALF_PI}
    two_level = programs.placed(
        programs.placed(cube, (2.0, 0.0, 0.0)), (-1.0, 0.0, 0.0), rotation=spin
    )
    program = wa_ast.ProgramAST.model_validate(
        {"params": {}, "parts": [{"part_id": "part", "visual": [two_level]}]}
    )
    low, high = geometry.build_part_geometry(program, {})["part"].visual[0].bounds()
    # R * (x + (2, 0, 0)) + (-1, 0, 0): the cube ends up centred at (-1, 2, 0),
    # not at p + R * (q - p) = (1, 1, 0).
    assert_allclose(low, [-1.1, 1.9, -0.1], atol=1e-12)
    assert_allclose(high, [-0.9, 2.1, 0.1], atol=1e-12)


def test_a_union_needs_at_least_one_child():
    """Refuse an empty union."""
    with pytest.raises(ValidationError, match="at least 1 item"):
        wa_ast.UnionParts.model_validate({"kind": "union_parts", "children": []})


def test_rotation_kinds_are_closed():
    """Accept the two rotation kinds and refuse any other."""
    spin = wa_ast.Transform.model_validate(
        {
            "geometry": programs.box((1, 1, 1)),
            "rotation": {"kind": "axis_angle", "axis": "y", "angle": 0.5},
        }
    )
    assert isinstance(spin.rotation, wa_ast.AxisAngleRotation)
    tilted = wa_ast.Transform.model_validate(
        {
            "geometry": programs.box((1, 1, 1)),
            "rotation": {"kind": "rpy", "rpy": [0.1, 0.2, 0.3]},
        }
    )
    assert isinstance(tilted.rotation, wa_ast.RpyRotation)
    with pytest.raises(
        ValidationError, match="does not match any of the expected tags"
    ):
        wa_ast.Transform.model_validate(
            {
                "geometry": programs.box((1, 1, 1)),
                "rotation": {"kind": "quaternion", "quat": [1, 0, 0, 0]},
            }
        )


#: The unit of a joint's limits follows its joint type and is checked separately.
LIMIT_FIELDS = {("Joint", "lower"), ("Joint", "upper"), ("Joint", "q0")}
NODE_MODELS = [
    wa_ast.Box,
    wa_ast.Cylinder,
    wa_ast.Sphere,
    wa_ast.ExtrudedPolygon,
    wa_ast.ConvexPart,
    wa_ast.AxisAngleRotation,
    wa_ast.RpyRotation,
    wa_ast.Transform,
    wa_ast.UnionParts,
    wa_ast.Part,
    wa_ast.Joint,
    wa_ast.ProgramAST,
]


@pytest.mark.parametrize("model", NODE_MODELS, ids=lambda model: model.__name__)
def test_every_expression_field_declares_its_unit(model):
    """Keep unit metadata on every expression field so none escapes the check.

    Optional fields are the trap: ``Annotated[Expr, Unit] | None`` puts the
    metadata on the union member and pydantic drops it from the field. The
    guard therefore looks at the metadata pydantic actually kept.
    """
    hints = typing.get_type_hints(model, include_extras=True)
    for name, info in model.model_fields.items():
        if "expr.Expr" not in repr(hints.get(name)):
            continue
        if (model.__name__, name) in LIMIT_FIELDS:
            continue
        assert any(
            isinstance(item, schema.UnitOf) for item in info.metadata
        ), f"{model.__name__}.{name} has no unit metadata"


def test_the_unit_guard_covers_the_optional_transform_fields():
    """Prove that the optional ``translate`` and ``scale`` fields are checked."""
    for field in ("translate", "scale"):
        assert any(
            isinstance(item, schema.UnitOf)
            for item in wa_ast.Transform.model_fields[field].metadata
        )


def test_walking_a_whole_program_yields_every_geometry_expression(cabinet):
    """Visit the expression fields of every part and joint, and none of the parameters."""
    bindings = list(wa_ast.iter_expr_bindings(cabinet))
    # body: box size x3 for the visual and x3 for the collision (6); door: the
    # panel placement twice (3 + 3 each) and the handle (3 + 3 + radius +
    # height) (20); hinge: origin, orientation and axis, three each (9).
    assert len(bindings) == 6 + 20 + 9
    assert all(binding.path.startswith(("parts[", "joints[")) for binding in bindings)
    assert not any("params" in binding.path for binding in bindings)


def test_a_movable_joint_may_omit_limits_and_actuator_fields(drawer):
    """Accept a movable joint without limits; it then rests at zero unbounded."""

    def strip(program: dict) -> None:
        for field in ("lower", "upper", "q0", "effort", "velocity"):
            del program["joints"][0][field]

    bare = wa_ast.ProgramAST.model_validate(
        programs.edited(programs.drawer_program(), strip)
    )
    values = bare.resolve_parameters()
    slide = bare.joints[0]
    assert slide.joint_type is schema.JointType.PRISMATIC
    assert wa_ast.joint_limits(slide, values) is None
    assert wa_ast.joint_rest_position(slide, values) == 0.0
    assert_allclose(
        geometry.forward_kinematics(bare, values, {"slide": 0.7})["drawer"][:3, 3],
        [0.0, -0.7, -0.125],
        atol=1e-12,
    )
