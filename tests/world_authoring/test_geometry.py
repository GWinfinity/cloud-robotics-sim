"""Tests for deterministic geometry and forward kinematics (world_authoring/geometry.py)."""

from __future__ import annotations

import math

import numpy as np
import pytest
import trimesh
from numpy.testing import assert_allclose

from cloud_robotics_sim.world_authoring import ast as wa_ast
from cloud_robotics_sim.world_authoring import geometry, transforms
from tests.world_authoring import programs

ATOL = 1e-12
HALF_PI = programs.HALF_PI

TETRA = geometry.Mesh(
    np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
    np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], dtype=np.int64),
)


@pytest.fixture
def cabinet() -> wa_ast.ProgramAST:
    """Return the hinged cabinet program."""
    return wa_ast.ProgramAST.model_validate(programs.cabinet_program())


@pytest.fixture
def cabinet_values(cabinet) -> dict:
    """Return the resolved parameters of the cabinet."""
    return cabinet.resolve_parameters()


@pytest.fixture
def drawer() -> wa_ast.ProgramAST:
    """Return the box with a sliding drawer and a fixed lid."""
    return wa_ast.ProgramAST.model_validate(programs.drawer_program())


@pytest.fixture
def drawer_values(drawer) -> dict:
    """Return the resolved parameters of the drawer box."""
    return drawer.resolve_parameters()


def _one_part(params: dict, solids: list, **collision: list) -> geometry.PartGeometry:
    """Build the geometry of a single part made of ``solids``."""
    part = {"part_id": "part", "visual": solids}
    if "collision" in collision:
        part["collision"] = collision["collision"]
    program = wa_ast.ProgramAST.model_validate({"params": params, "parts": [part]})
    return geometry.build_part_geometry(program, program.resolve_parameters())["part"]


def _closed(mesh: geometry.Mesh) -> trimesh.Trimesh:
    """Wrap a mesh for the independent trimesh topology checks."""
    return trimesh.Trimesh(mesh.vertices, mesh.faces, process=False)


def _rot_z(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


PRIMITIVES = [
    programs.box((0.6, 0.4, 0.8)),
    {"kind": "cylinder", "radius": 0.05, "height": 0.3, "segments": 12},
    {"kind": "sphere", "radius": 0.1, "segments": 12},
    programs.polygon_part([(0.0, 0.0), (0.2, 0.0), (0.2, 0.1)]),
]


def test_box_has_eight_corners_twelve_triangles_and_an_exact_volume():
    """Build a box from its analytic corners."""
    mesh = _one_part({}, [programs.box((0.6, 0.4, 0.8))]).visual[0]
    assert mesh.vertices.shape == (8, 3)
    assert mesh.faces.shape == (12, 3)
    low, high = mesh.bounds()
    assert_allclose(low, [-0.3, -0.2, -0.4], atol=ATOL)
    assert_allclose(high, [0.3, 0.2, 0.4], atol=ATOL)
    assert mesh.volume() == pytest.approx(0.192, abs=1e-14)
    reference = trimesh.creation.box(extents=[0.6, 0.4, 0.8])
    assert_allclose(
        np.sort(reference.vertices, axis=0), np.sort(mesh.vertices, axis=0), atol=ATOL
    )


@pytest.mark.parametrize(
    "solid", PRIMITIVES, ids=["box", "cylinder", "sphere", "prism"]
)
def test_every_primitive_is_closed_and_faces_outward(solid):
    """Produce a watertight shell with consistent, outward-facing triangles."""
    mesh = _one_part({}, [solid]).visual[0]
    closed = _closed(mesh)
    assert closed.is_watertight
    assert closed.is_winding_consistent
    assert closed.volume > 0.0
    assert mesh.volume() == pytest.approx(closed.volume, rel=1e-9)


def test_primitives_agree_with_trimesh_on_their_bounds():
    """Match the bounding boxes of independent trimesh primitives."""
    cylinder = _one_part({}, [PRIMITIVES[1]]).visual[0]
    reference = trimesh.creation.cylinder(radius=0.05, height=0.3, sections=12)
    assert_allclose(cylinder.bounds()[0], reference.bounds[0], atol=ATOL)
    assert_allclose(cylinder.bounds()[1], reference.bounds[1], atol=ATOL)
    sphere = _one_part({}, [{"kind": "sphere", "radius": 0.1, "segments": 24}]).visual[
        0
    ]
    icosphere = trimesh.creation.icosphere(subdivisions=2, radius=0.1)
    assert_allclose(sphere.bounds()[0], icosphere.bounds[0], atol=1e-9)
    assert_allclose(sphere.bounds()[1], icosphere.bounds[1], atol=1e-9)


@pytest.mark.parametrize("segments", [3, 6, 12, 64])
def test_cylinder_volume_matches_its_tessellated_formula(segments):
    """Equal an n-gon prism of the same radius and height."""
    mesh = _one_part(
        {}, [{"kind": "cylinder", "radius": 0.05, "height": 0.3, "segments": segments}]
    ).visual[0]
    assert mesh.vertices.shape == (2 * segments + 2, 3)
    assert mesh.faces.shape == (4 * segments, 3)
    expected = 0.5 * segments * 0.05**2 * math.sin(2 * math.pi / segments) * 0.3
    assert mesh.volume() == pytest.approx(expected, rel=1e-9)


def test_sphere_vertices_lie_on_the_sphere_and_its_volume_is_close():
    """Place every vertex at the radius and approximate the analytic volume."""
    mesh = _one_part({}, [{"kind": "sphere", "radius": 0.1, "segments": 64}]).visual[0]
    assert_allclose(np.linalg.norm(mesh.vertices, axis=1), 0.1, atol=1e-12)
    assert mesh.volume() == pytest.approx(4.0 / 3.0 * math.pi * 0.1**3, rel=5e-3)
    assert _closed(mesh).is_watertight


def test_extruded_polygon_is_a_prism_of_the_polygon_area():
    """Give the prism the polygon's area times its depth."""
    points = [(0.0, 0.0), (0.3, 0.0), (0.3, 0.2), (0.0, 0.2)]
    mesh = _one_part({}, [programs.polygon_part(points, depth=0.3)]).visual[0]
    assert mesh.volume() == pytest.approx(programs.prism_volume(points, 0.3), abs=1e-14)
    low, high = mesh.bounds()
    assert_allclose(low, [0.0, 0.0, -0.15], atol=ATOL)
    assert_allclose(high, [0.3, 0.2, 0.15], atol=ATOL)


def test_clockwise_and_counterclockwise_polygons_build_the_same_prism():
    """Normalize the winding of a convex polygon."""
    counter = [(0.0, 0.0), (0.2, 0.0), (0.0, 0.2)]
    clockwise = _one_part({}, [programs.polygon_part(counter[::-1])]).visual[0]
    counter_mesh = _one_part({}, [programs.polygon_part(counter)]).visual[0]
    assert clockwise.same_as(counter_mesh)


def test_a_transform_scales_then_rotates_then_translates():
    """Apply scale, rotation and translation in that order."""
    solid = programs.placed(
        programs.box((0.2, 0.2, 0.2)),
        (0.0, 0.0, 1.0),
        rotation={"kind": "rpy", "rpy": [0.0, HALF_PI, 0.0]},
        scale=2.0,
    )
    low, high = _one_part({}, [solid]).visual[0].bounds()
    assert_allclose(low, [-0.2, -0.2, 0.8], atol=ATOL)
    assert_allclose(high, [0.2, 0.2, 1.2], atol=ATOL)


def test_a_union_keeps_shells_for_rendering_and_pieces_for_collision():
    """Merge a union into one multi-shell visual mesh, keep every convex piece."""
    left = programs.placed(programs.box((0.2, 0.2, 0.2)), (-0.1, 0.0, 0.0))
    right = programs.placed(programs.box((0.2, 0.2, 0.2)), (0.1, 0.0, 0.0))
    union = {"kind": "union_parts", "children": [left, right]}
    part = _one_part({}, [union, left, right], collision=[union])
    assert [mesh.vertices.shape for mesh in part.visual] == [(16, 3), (8, 3), (8, 3)]
    assert part.visual[0].faces.shape == (24, 3)
    assert [mesh.vertices.shape for mesh in part.collision] == [(8, 3), (8, 3)]
    assert sum(mesh.volume() for mesh in part.collision) == pytest.approx(
        2 * 0.008, abs=1e-14
    )


def test_a_convex_part_is_looked_up_and_placed():
    """Resolve a mesh reference through the resolver and place it."""
    seen = []

    def resolver(mesh_ref: str) -> geometry.Mesh:
        seen.append(mesh_ref)
        return TETRA

    solid = programs.placed(programs.mesh_ref_part(), (1.0, 0.0, 0.0), scale=2.0)
    program = wa_ast.ProgramAST.model_validate(
        {"params": {}, "parts": [{"part_id": "part", "visual": [solid]}]}
    )
    mesh = geometry.build_part_geometry(program, {}, mesh_resolver=resolver)[
        "part"
    ].visual[0]
    low, high = mesh.bounds()
    assert_allclose(low, [1.0, 0.0, 0.0], atol=ATOL)
    assert_allclose(high, [3.0, 2.0, 2.0], atol=ATOL)
    assert seen == [programs.MESH_REF]


def _missing_mesh(mesh_ref: str) -> geometry.Mesh:
    raise KeyError(mesh_ref)


def _not_a_mesh(mesh_ref: str) -> dict:
    return {"vertices": []}


def test_a_convex_part_needs_a_resolver_that_returns_a_mesh():
    """Refuse a convex part without a usable mesh."""
    program = wa_ast.ProgramAST.model_validate(
        {
            "params": {},
            "parts": [{"part_id": "part", "visual": [programs.mesh_ref_part()]}],
        }
    )
    with pytest.raises(geometry.MissingMeshError, match="needs a mesh_resolver"):
        geometry.build_part_geometry(program, {})
    with pytest.raises(geometry.MissingMeshError, match="no mesh stored"):
        geometry.build_part_geometry(program, {}, mesh_resolver=_missing_mesh)
    with pytest.raises(geometry.MeshError, match="not a Mesh"):
        geometry.build_part_geometry(program, {}, mesh_resolver=_not_a_mesh)


def test_geometry_is_deterministic_and_read_only(cabinet, cabinet_values):
    """Build the same program twice and get identical, immutable arrays."""
    first = geometry.build_part_geometry(cabinet, cabinet_values)
    second = geometry.build_part_geometry(cabinet, cabinet_values)
    for part_id, part in first.items():
        other = second[part_id]
        for mesh, twin in zip(
            part.visual + part.collision, other.visual + other.collision
        ):
            assert mesh.content_hash == twin.content_hash
            assert mesh.same_as(twin)
            assert not mesh.vertices.flags.writeable
            assert not mesh.faces.flags.writeable
            with pytest.raises(ValueError):
                mesh.vertices[0, 0] = 0.0


def test_the_root_part_is_the_identity_frame(drawer, drawer_values):
    """Express every part frame in the frame of the root part."""
    frames = geometry.forward_kinematics(drawer, drawer_values)
    assert set(frames) == {"body", "drawer", "lid"}
    assert_allclose(frames["body"], np.eye(4), atol=ATOL)


def test_a_fixed_joint_places_its_child_at_the_origin(drawer, drawer_values):
    """Apply only the origin of a fixed joint."""
    frames = geometry.forward_kinematics(drawer, drawer_values)
    assert_allclose(frames["lid"][:3, 3], [0.0, 0.0, 0.26], atol=ATOL)
    assert_allclose(frames["lid"][:3, :3], np.eye(3), atol=ATOL)


def test_a_prismatic_joint_slides_along_its_axis_in_metres(drawer, drawer_values):
    """Translate a prismatic child along its axis by the joint position."""
    rest = geometry.forward_kinematics(drawer, drawer_values)["drawer"]
    pulled = geometry.forward_kinematics(drawer, drawer_values, {"slide": 0.3})[
        "drawer"
    ]
    assert_allclose(rest[:3, 3], [0.0, 0.0, -0.125], atol=ATOL)
    assert_allclose(pulled[:3, 3], [0.0, -0.3, -0.125], atol=ATOL)
    assert_allclose(pulled[:3, :3], np.eye(3), atol=ATOL)


def test_a_revolute_joint_rotates_about_its_axis_in_radians(cabinet, cabinet_values):
    """Swing the door open in front of the cabinet for a positive angle."""
    values = cabinet_values
    closed = geometry.forward_kinematics(cabinet, values)["door"]
    opened = geometry.forward_kinematics(cabinet, values, {"hinge": HALF_PI})["door"]
    assert_allclose(closed[:3, 3], [-0.3, -0.2, 0.0], atol=ATOL)
    assert_allclose(closed[:3, :3], np.eye(3), atol=ATOL)
    assert_allclose(opened[:3, :3], _rot_z(-HALF_PI), atol=1e-12)
    centre = transforms.transform_points(
        opened, [[values["door_w"] / 2, -values["door_t"] / 2, values["cab_h"] / 2]]
    )[0]
    assert_allclose(centre, [-0.31, -0.49, 0.4], atol=1e-12)
    assert centre[1] < -values["cab_d"] / 2


def test_joints_without_a_position_rest_at_q0():
    """Leave joints that are not listed at their rest position."""
    program = wa_ast.ProgramAST.model_validate(
        programs.edited(
            programs.drawer_program(), lambda p: p["joints"][0].update(q0=0.1)
        )
    )
    frames = geometry.forward_kinematics(program, program.resolve_parameters())
    assert_allclose(frames["drawer"][:3, 3], [0.0, -0.1, -0.125], atol=ATOL)


def test_joint_positions_outside_the_limits_are_rejected(cabinet, cabinet_values):
    """Refuse a position that is outside the joint limits or not finite."""
    with pytest.raises(wa_ast.ResolvedValueError, match="outside limits"):
        geometry.forward_kinematics(cabinet, cabinet_values, {"hinge": 2.0})
    with pytest.raises(wa_ast.ResolvedValueError, match="finite"):
        geometry.forward_kinematics(cabinet, cabinet_values, {"hinge": math.nan})


def test_geometry_in_the_root_frame_follows_the_joints(cabinet, cabinet_values):
    """Place a part's meshes with its ``root_from_part`` frame."""
    local = geometry.build_part_geometry(cabinet, cabinet_values)["door"]
    closed = local.transformed(
        geometry.forward_kinematics(cabinet, cabinet_values)["door"]
    )
    opened = local.transformed(
        geometry.forward_kinematics(cabinet, cabinet_values, {"hinge": HALF_PI})["door"]
    )
    assert_allclose(closed.visual[0].bounds()[0], [-0.3, -0.22, 0.0], atol=ATOL)
    assert_allclose(closed.visual[0].bounds()[1], [0.28, -0.2, 0.8], atol=ATOL)
    assert_allclose(opened.visual[0].bounds()[0], [-0.32, -0.78, 0.0], atol=ATOL)
    assert_allclose(opened.visual[0].bounds()[1], [-0.3, -0.2, 0.8], atol=ATOL)


def test_mesh_validates_its_arrays():
    """Refuse malformed vertex and face arrays."""
    with pytest.raises(geometry.MeshError, match=r"\(n, 3\)"):
        geometry.Mesh(np.zeros((2, 3)), TETRA.faces)
    with pytest.raises(geometry.MeshError, match="finite"):
        geometry.Mesh(
            np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [math.nan, 0.0, 0.0]]),
            TETRA.faces[:1],
        )
    with pytest.raises(geometry.MeshError, match=r"\(m, 3\)"):
        geometry.Mesh(TETRA.vertices, np.zeros((1, 2), dtype=np.int64))
    with pytest.raises(geometry.MeshError, match="out of range"):
        geometry.Mesh(TETRA.vertices, np.array([[0, 1, 9]], dtype=np.int64))


def test_mesh_comparison_hash_and_concatenation():
    """Compare meshes with a tolerance, hash their content and concatenate shells."""
    moved = TETRA.transformed(transforms.make_transform(translation=[1e-9, 0.0, 0.0]))
    assert not TETRA.same_as(moved)
    assert TETRA.same_as(moved, tolerance=1e-8)
    assert TETRA.content_hash == geometry.Mesh(TETRA.vertices, TETRA.faces).content_hash
    assert TETRA.content_hash != moved.content_hash
    twice = geometry.concat_meshes([TETRA, TETRA])
    assert twice.vertices.shape == (8, 3)
    assert twice.faces.shape == (8, 3)
    assert twice.faces.max() == 7
    assert twice.volume() == pytest.approx(2 * TETRA.volume(), abs=1e-15)
    assert twice.same_as(geometry.concat_meshes([TETRA, TETRA]))
    with pytest.raises(geometry.MeshError, match="empty"):
        geometry.concat_meshes([])


def test_meshes_of_different_shapes_are_not_the_same():
    """Refuse to compare a single shell with a double shell."""
    twice = geometry.concat_meshes([TETRA, TETRA])
    assert not TETRA.same_as(twice)
    assert not twice.same_as(TETRA)


def test_building_with_missing_parameter_values_is_refused(cabinet, cabinet_values):
    """Report a parameter that is missing from the values, with its location."""
    incomplete = {
        name: value for name, value in cabinet_values.items() if name != "cab_w"
    }
    with pytest.raises(
        wa_ast.ResolvedValueError, match=r"size\[0\]: unknown parameter 'cab_w'"
    ):
        geometry.build_part_geometry(cabinet, incomplete)
