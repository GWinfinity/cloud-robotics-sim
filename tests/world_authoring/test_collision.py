"""Tests for ``world_authoring/collision.py`` and ``isolation.py``.

The meshes come from ``meshes.py``: closed solids built by hand, with volumes
and distances known in closed form. CoACD itself is exercised in
``test_decomposition.py``.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import linprog
from scipy.spatial.transform import Rotation

from cloud_robotics_sim.world_authoring import collision as col
from cloud_robotics_sim.world_authoring import transforms
from cloud_robotics_sim.world_authoring.errors import WorldAuthoringError
from cloud_robotics_sim.world_authoring.geometry import Mesh, concat_meshes
from cloud_robotics_sim.world_authoring.isolation import (
    IsolationError,
    IsolationTimeoutError,
    run_isolated,
)
from cloud_robotics_sim.world_authoring.schema import ParamSource

from .meshes import box, cylinder, l_prism, open_box, slab_cup


def _placed(
    mesh: Mesh,
    rotation_deg: tuple[float, float, float],
    shift: tuple[float, float, float],
) -> Mesh:
    """Rotate ``mesh`` about the origin, then shift it."""
    rotation = Rotation.from_euler("xyz", rotation_deg, degrees=True).as_matrix()
    return mesh.transformed(transforms.make_transform(rotation, shift))


def _unindexed(mesh: Mesh) -> Mesh:
    """Give every triangle its own three vertices, as many importers do."""
    return Mesh(
        mesh.vertices[mesh.faces].reshape(-1, 3),
        np.arange(3 * len(mesh.faces)).reshape(-1, 3),
    )


def _moved(mesh: Mesh, axis: tuple[float, float, float], distance: float) -> Mesh:
    """Translate ``mesh`` by ``distance`` along the unit ``axis``."""
    return mesh.transformed(
        transforms.make_transform(translation=tuple(a * distance for a in axis))
    )


# ---------------------------------------------------------------------------
# Integrity
# ---------------------------------------------------------------------------


class TestCheckMesh:
    """Mesh integrity: closed, consistently wound, finite."""

    def test_closed_box_passes(self) -> None:
        report = col.check_mesh(box((2.0, 3.0, 4.0)))
        assert report.ok and report.closed and report.consistently_wound
        assert (report.faces, report.shells, report.degenerate_faces) == (12, 1, 0)
        assert report.signed_volume == pytest.approx(24.0)
        assert report.issues() == []

    def test_concave_and_hollow_solids_pass(self) -> None:
        """Closure does not depend on convexity: an L and a cup are solids too."""
        prism = col.check_mesh(l_prism())
        cup = col.check_mesh(open_box((0.2, 0.2, 0.1), 0.02))
        assert prism.ok and prism.signed_volume == pytest.approx(1.5)
        assert cup.ok
        assert cup.signed_volume == pytest.approx(0.2 * 0.2 * 0.1 - 0.16 * 0.16 * 0.08)
        polygon_area = 64 * 0.25 / 2 * math.sin(2 * math.pi / 64)
        assert col.check_mesh(cylinder(0.5, 1.0, 64)).signed_volume == pytest.approx(
            polygon_area
        )

    def test_two_shells_are_still_closed(self) -> None:
        near, far = box((1, 1, 1)), box((1, 1, 1), center=(5.0, 0.0, 0.0))
        report = col.check_mesh(concat_meshes([near, far]))
        assert report.ok and report.shells == 2
        assert report.signed_volume == pytest.approx(2.0)

    @pytest.mark.parametrize("index", range(12))
    def test_a_missing_face_opens_the_surface(self, index: int) -> None:
        mesh = box((1, 1, 1))
        report = col.check_mesh(
            Mesh(mesh.vertices, np.delete(mesh.faces, index, axis=0))
        )
        assert not report.ok and report.boundary_edges == 3
        assert "boundary edge(s)" in " ".join(report.issues())

    def test_a_flipped_face_breaks_the_winding(self) -> None:
        mesh = box((1, 1, 1))
        faces = mesh.faces.copy()
        faces[2] = faces[2][[0, 2, 1]]
        report = col.check_mesh(Mesh(mesh.vertices, faces))
        assert not report.ok and not report.consistently_wound
        # each of the three edges of the flipped triangle is now traversed
        # twice in the same direction
        assert (report.winding_errors, report.boundary_edges) == (3, 0)

    def test_inward_faces_give_a_negative_volume(self) -> None:
        mesh = box((1, 1, 1))
        report = col.check_mesh(Mesh(mesh.vertices, mesh.faces[:, [0, 2, 1]]))
        assert report.closed and report.consistently_wound
        assert report.signed_volume == pytest.approx(-1.0) and not report.ok
        assert "non-positive signed volume" in " ".join(report.issues())

    def test_degenerate_face_is_reported(self) -> None:
        """A sliver triangle along an edge has no area and is counted as degenerate."""
        mesh = box((2, 2, 2))
        midpoint = (mesh.vertices[0] + mesh.vertices[1]) / 2.0
        vertices = np.vstack([mesh.vertices, midpoint])
        report = col.check_mesh(Mesh(vertices, np.vstack([mesh.faces, [[0, 1, 8]]])))
        assert report.degenerate_faces == 1 and not report.ok

    def test_non_manifold_edge(self) -> None:
        """Three triangles sharing one edge cannot enclose a volume."""
        vertices = np.array(
            [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1]], dtype=float
        )
        faces = np.array([[0, 1, 2], [1, 0, 3], [1, 0, 4]])
        report = col.check_mesh(Mesh(vertices, faces))
        assert report.non_manifold_edges == 1 and not report.closed
        assert "non-manifold edge(s)" in " ".join(report.issues())


class TestWeldSeams:
    """Joining coincident vertices across seams."""

    def test_an_unindexed_mesh_becomes_closed(self) -> None:
        loose = _unindexed(box((1, 2, 3)))
        assert col.check_mesh(loose).boundary_edges == 36
        welded = col.weld_seams(loose)
        report = col.check_mesh(welded)
        assert report.ok and welded.vertices.shape == (8, 3)
        assert report.signed_volume == pytest.approx(6.0)

    def test_vertices_within_tolerance_merge(self) -> None:
        loose = _unindexed(box((1, 1, 1)))
        noisy = Mesh(loose.vertices + np.full(loose.vertices.shape, 1e-9), loose.faces)
        rng = np.random.default_rng(3)
        jittered = Mesh(
            noisy.vertices + rng.uniform(-1e-9, 1e-9, noisy.vertices.shape), noisy.faces
        )
        assert col.check_mesh(col.weld_seams(jittered, tolerance=1e-6)).ok
        # a tolerance far below the import noise leaves the seams open
        assert not col.check_mesh(col.weld_seams(jittered, tolerance=1e-12)).ok

    def test_tolerance_must_be_positive(self) -> None:
        with pytest.raises(ValueError, match="positive"):
            col.weld_seams(box((1, 1, 1)), tolerance=0.0)

    def test_total_collapse_is_an_error(self) -> None:
        with pytest.raises(col.MeshIntegrityError, match="every face"):
            col.weld_seams(box((1, 1, 1)), tolerance=10.0)


# ---------------------------------------------------------------------------
# Half-spaces and convexity
# ---------------------------------------------------------------------------


def _flat_closed_sliver() -> Mesh:
    """A topologically closed mesh whose faces all lie on one line."""
    vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    return Mesh(vertices, np.array([[0, 1, 2], [2, 1, 0]]))


class TestHalfSpaces:
    """Face planes and the half-space test."""

    def test_planes_of_a_box(self) -> None:
        normals, offsets, points = col.face_planes(box((2.0, 2.0, 2.0)))
        assert normals.shape == (12, 3) and offsets.shape == (12,)
        assert np.allclose(np.linalg.norm(normals, axis=1), 1.0)
        assert np.allclose(np.einsum("ij,ij->i", normals, points), offsets)
        assert np.isclose(np.abs(offsets).max(), 1.0)

    def test_a_mesh_without_area_has_no_plane(self) -> None:
        with pytest.raises(col.CollisionError, match="no face with an area"):
            col.face_planes(_flat_closed_sliver())

    def test_margin_sign_tells_inside_from_outside(self) -> None:
        cube = box((2.0, 2.0, 2.0))
        points = np.array(
            [[0, 0, 0], [0.5, 0, 0], [1.0, 0, 0], [3.0, 0, 0], [2.0, 2.0, 0]]
        )
        margin = col.halfspace_margin(cube, points)
        # the margin is the signed distance to the nearest face plane, not to
        # the solid: next to an edge it is smaller than the Euclidean distance
        assert margin == pytest.approx([-1.0, -0.5, 0.0, 2.0, 1.0])

    def test_points_inside(self) -> None:
        cube = box((2.0, 2.0, 2.0))
        points = np.array([[0, 0, 0], [3, 0, 0], [1.0, 0, 0], [-1.0 + 1e-12, 0, 0]])
        assert col.points_inside(cube, points).tolist() == [True, False, True, True]
        assert col.points_inside(cube, points, tolerance=-1e-6).tolist() == [
            True,
            False,
            False,
            False,
        ]


class TestConvexity:
    """The convexity check on convex and concave meshes."""

    def test_a_box_is_convex(self) -> None:
        report = col.check_convex(box((1.0, 2.0, 3.0)))
        assert report.is_convex and report.max_violation <= 1e-12
        assert (report.planes, report.skipped_faces) == (12, 0)

    def test_concave_and_hollow_meshes_are_not(self) -> None:
        assert not col.check_convex(l_prism()).is_convex
        assert not col.check_convex(open_box((0.2, 0.2, 0.1), 0.02)).is_convex

    def test_inward_faces_are_not_a_convex_solid(self) -> None:
        mesh = box((1, 1, 1))
        assert not col.check_convex(
            Mesh(mesh.vertices, mesh.faces[:, [0, 2, 1]])
        ).is_convex

    def test_tolerance_is_in_metres(self) -> None:
        mesh = box((1.0, 1.0, 1.0))
        vertices = mesh.vertices.copy()
        vertices[0, 0] -= 5e-6
        bumped = Mesh(vertices, mesh.faces)
        assert not col.check_convex(bumped).is_convex
        assert col.check_convex(bumped, tolerance=1e-5).is_convex

    def test_no_face_with_an_area(self) -> None:
        with pytest.raises(col.CollisionError, match="no face with an area"):
            col.check_convex(_flat_closed_sliver())


class TestConvexHull:
    """The convex hull of a mesh."""

    def test_hull_of_the_l_prism(self) -> None:
        """The hull fills the notch: a pentagon of area 3.5 times the depth."""
        hull = col.convex_hull(l_prism())
        report = col.check_mesh(hull)
        assert report.ok and col.check_convex(hull).is_convex
        assert report.signed_volume == pytest.approx(3.5 * 0.5)
        assert hull.vertices.shape[0] == 10

    def test_hull_keeps_every_vertex_inside_or_on_it(self) -> None:
        cup = open_box((0.2, 0.2, 0.1), 0.02)
        hull = col.convex_hull(cup)
        assert np.all(col.halfspace_margin(hull, cup.vertices) <= 1e-12)

    def test_flat_cloud_has_no_hull(self) -> None:
        with pytest.raises(col.CollisionError, match="convex hull failed"):
            col.convex_hull(_flat_closed_sliver())


# ---------------------------------------------------------------------------
# Intersection
# ---------------------------------------------------------------------------


class TestIntersection:
    """The separating-axis test between convex pairs."""

    def test_overlap_depth_is_the_translation_that_separates(self) -> None:
        first, second = box((1, 1, 1)), box((1, 1, 1), center=(0.5, 0.0, 0.0))
        report = col.convex_intersection(first, second)
        assert report.intersects and report.depth == pytest.approx(0.5)
        assert np.allclose(np.abs(report.axis), (1.0, 0.0, 0.0))
        assert report.axes_tested >= 6
        assert not col.convex_intersection(
            first, _moved(second, report.axis, 0.5 + 1e-6)
        ).intersects

    def test_touching_faces_count_as_intersecting_with_no_depth(self) -> None:
        report = col.convex_intersection(
            box((1, 1, 1)), box((1, 1, 1), center=(1.0, 0.0, 0.0))
        )
        assert report.intersects and report.depth == 0.0

    def test_apart_solids_report_the_separating_axis(self) -> None:
        report = col.convex_intersection(
            box((1, 1, 1)), box((1, 1, 1), center=(3.0, 0.0, 0.0))
        )
        assert not report.intersects and report.depth is None
        assert np.allclose(np.abs(report.axis), (1.0, 0.0, 0.0))

    def test_tolerance_decides_whether_a_sliver_gap_is_contact(self) -> None:
        first, second = box((1, 1, 1)), box((1, 1, 1), center=(1.0 + 5e-10, 0.0, 0.0))
        assert col.convex_intersection(first, second, tolerance=1e-9).intersects
        assert not col.convex_intersection(first, second, tolerance=1e-12).intersects

    @pytest.mark.parametrize("angle", [0.0, 45.0, 30.0])
    def test_crossing_rods_intersect_although_no_vertex_is_inside(
        self, angle: float
    ) -> None:
        """The counterexample a vertex test misses: two long boxes crossing."""
        along_x = box((2.0, 0.2, 0.2))
        along_y = _placed(box((0.2, 2.0, 0.2)), (0.0, 0.0, angle), (0.0, 0.0, 0.0))
        assert not col.points_inside(along_y, along_x.vertices).any()
        assert not col.points_inside(along_x, along_y.vertices).any()

        report = col.convex_intersection(along_x, along_y)

        assert report.intersects
        # the only short way out is lifting one rod off the other
        assert report.depth == pytest.approx(0.2)
        assert np.allclose(np.abs(report.axis), (0.0, 0.0, 1.0))
        lifted = _moved(along_y, report.axis, report.depth + 1e-6)
        assert not col.convex_intersection(along_x, lifted).intersects

    def test_a_contained_projection_does_not_fake_a_small_depth(self) -> None:
        """A thin slab through the middle of a block: the projections overlap
        over the slab's thickness, but the slab has to travel almost the whole
        width of the block before it is free.
        """
        block = box((1.0, 1.0, 1.0))
        slab = box((0.1, 3.0, 3.0))
        report = col.convex_intersection(block, slab)
        assert report.depth == pytest.approx(0.55)
        assert np.allclose(np.abs(report.axis), (1.0, 0.0, 0.0))
        assert not col.convex_intersection(
            block, _moved(slab, report.axis, report.depth + 1e-6)
        ).intersects

    @pytest.mark.parametrize("chunk", [1, 7, 100000])
    def test_the_chunk_size_does_not_change_the_answer(self, chunk: int) -> None:
        first, second = box((1, 1, 1)), box((1, 1, 1), center=(0.3, 0.2, -0.1))
        assert col.convex_intersection(
            first, second, chunk=chunk
        ) == col.convex_intersection(first, second)

    def test_aabb_prefilter(self) -> None:
        first, second = box((1, 1, 1)), box((1, 1, 1), center=(1.0, 0.0, 0.0))
        assert col.aabb_overlap(first, second)
        assert col.aabb_overlap(first, second, tolerance=0.5)
        assert not col.aabb_overlap(first, second, tolerance=-0.5)


def _lp_margin(first: Mesh, second: Mesh) -> float:
    """Radius of the largest ball inside both solids, by linear programming.

    An oracle independent of the separation axis test: it looks for a centre
    ``x`` and a radius ``t`` with ``n . x + t <= d`` on every face plane of
    both meshes. The radius is negative for solids that are apart.
    """
    normals_a, offsets_a, _ = col.face_planes(first)
    normals_b, offsets_b, _ = col.face_planes(second)
    constraints = np.vstack(
        [
            np.hstack([normals_a, np.ones((len(offsets_a), 1))]),
            np.hstack([normals_b, np.ones((len(offsets_b), 1))]),
        ]
    )
    result = linprog(
        np.array([0.0, 0.0, 0.0, -1.0]),  # largest radius
        A_ub=constraints,
        b_ub=np.concatenate([offsets_a, offsets_b]),
        bounds=[(None, None)] * 3 + [(None, 1.0)],
        method="highs",
    )
    assert result.status == 0
    return float(-result.fun)


def test_sat_agrees_with_a_linear_programming_oracle() -> None:
    """On random poses the SAT verdict and depth match the LP inradius."""
    rng = np.random.default_rng(20261219)
    checked = 0
    for _ in range(120):
        first = _placed(
            box((1.0, 0.4, 0.3)), tuple(rng.uniform(0, 180, 3)), (0.0, 0.0, 0.0)
        )
        second = _placed(
            box((0.5, 0.7, 0.2)),
            tuple(rng.uniform(0, 180, 3)),
            tuple(rng.uniform(-0.8, 0.8, 3)),
        )
        radius = _lp_margin(first, second)
        if abs(radius) < 1e-6:  # too close to call either way
            continue
        report = col.convex_intersection(first, second, tolerance=0.0)
        assert report.intersects == (radius > 0.0), (radius, report)
        if report.intersects:
            # a ball of this radius lies in both solids: moving one of them by
            # less than the radius cannot take it out of the other
            assert report.depth >= radius - 1e-9
        checked += 1
    assert checked >= 100


# ---------------------------------------------------------------------------
# Distance
# ---------------------------------------------------------------------------


class TestDistance:
    """Distance from points to a convex solid."""

    @pytest.mark.parametrize(
        ("point", "expected"),
        [
            ((0.0, 0.0, 0.0), 0.0),  # inside
            ((2.0, 0.0, 0.0), 1.0),  # next to a face
            ((0.5, 0.0, 3.0), 2.0),  # above a face
            ((2.0, 2.0, 0.0), math.sqrt(2)),  # next to an edge
            ((2.0, 2.0, 2.0), math.sqrt(3)),  # next to a vertex
            ((-2.0, -2.0, -2.0), math.sqrt(3)),
            ((1.0, 1.0, 0.5), 0.0),  # inside, next to an edge
        ],
    )
    def test_distance_to_a_box(
        self, point: tuple[float, float, float], expected: float
    ) -> None:
        cube = box((2.0, 2.0, 2.0))
        assert col.distance_to_convex(cube, np.array([point]))[0] == pytest.approx(
            expected
        )

    def test_distance_to_a_tetrahedron(self) -> None:
        """Closest point on a slanted face, away from its vertices and edges."""
        vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float)
        faces = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]])
        point = np.array([[1.0, 1.0, 1.0]])
        assert col.distance_to_convex(Mesh(vertices, faces), point)[0] == pytest.approx(
            2.0 / math.sqrt(3.0)
        )

    def test_no_sample_on_the_surface_is_closer_than_the_answer(self) -> None:
        """Dense surface samples of a random hull never beat the closed-form distance."""
        rng = np.random.default_rng(7)
        cloud = Mesh(rng.uniform(-1, 1, (30, 3)), np.array([[0, 1, 2]]))
        hull = col.convex_hull(cloud)
        points = rng.uniform(-2, 2, (40, 3))
        distance = col.distance_to_convex(hull, points)
        triangles = hull.vertices[hull.faces]
        weights = rng.dirichlet((1, 1, 1), size=(4000, len(triangles)))
        surface = np.einsum("sfi,fik->sfk", weights, triangles).reshape(-1, 3)
        nearest = np.array(
            [np.linalg.norm(surface - point, axis=1).min() for point in points]
        )
        outside = distance > 0.0
        assert np.all(nearest[outside] >= distance[outside] - 1e-9)
        assert np.all(nearest[outside] <= distance[outside] + 0.02)


# ---------------------------------------------------------------------------
# Container openings
# ---------------------------------------------------------------------------


def _cup_spec(**overrides: object) -> col.ContainerSpec:
    fields: dict[str, object] = dict(
        cavity_center=(0.0, 0.0, 0.06),
        cavity_size=(0.16, 0.16, 0.08),
        opening_center=(0.0, 0.0, 0.1),
        opening_axis=(0.0, 0.0, 1.0),
        short_side=0.16,
    )
    fields.update(overrides)
    return col.ContainerSpec(**fields)  # type: ignore[arg-type]


CUP = slab_cup((0.2, 0.2, 0.1), 0.02)


class TestOpening:
    """Whether a container can be loaded through its opening."""

    def test_ball_radius_from_the_opening(self) -> None:
        assert col.ball_radius_for(0.16) == pytest.approx(0.024)
        assert col.ball_radius_for(0.16, fraction=0.4) == pytest.approx(0.032)
        with pytest.raises(ValueError, match="short_side"):
            col.ball_radius_for(0.0)
        with pytest.raises(ValueError, match="fraction"):
            col.ball_radius_for(0.16, fraction=1.0)

    def test_walls_leave_the_cavity_open(self) -> None:
        """A cup built from a floor and four walls passes the pre-check."""
        report = col.check_opening(CUP, _cup_spec())
        assert report.passes and report.fits and report.path_clear
        assert (report.cavity_occupied, report.blocked_at) == (0.0, None)
        assert report.ball_radius == pytest.approx(0.024) and report.samples > 100

    def test_a_single_hull_seals_the_cup(self) -> None:
        """The sealed design must fail, or the passing test would prove nothing."""
        sealed = col.convex_hull(concat_meshes(CUP))
        assert col.check_mesh(sealed).ok  # a perfectly valid closed mesh...
        report = col.check_opening([sealed], _cup_spec())
        assert not report.passes and report.cavity_occupied == 1.0
        assert not report.path_clear and report.blocked_at is not None
        # the ball is stopped just above the opening plane, at its own radius
        assert report.blocked_at[:2] == (0.0, 0.0)
        assert 0.1 < report.blocked_at[2] <= 0.1 + report.ball_radius

    def test_a_lid_blocks_the_path_but_leaves_the_cavity_free(self) -> None:
        lid = box((0.2, 0.2, 0.01), center=(0.0, 0.0, 0.105))
        report = col.check_opening([*CUP, lid], _cup_spec())
        assert (report.cavity_occupied, report.path_clear, report.passes) == (
            0.0,
            False,
            False,
        )
        assert report.blocked_at is not None and report.blocked_at[2] > 0.11

    def test_a_ball_too_large_for_the_cavity_fails(self) -> None:
        report = col.check_opening(CUP, _cup_spec(), ball_radius=0.09)
        assert (report.fits, report.passes, report.samples, report.cavity_occupied) == (
            False,
            False,
            0,
            1.0,
        )

    def test_a_tilted_opening_axis(self) -> None:
        """The path follows the opening axis, not the vertical."""
        spec = _cup_spec(opening_axis=(0.0, 0.6, 0.8))
        assert col.check_opening(CUP, spec).path_clear
        # the same cup with its opening declared from the side cannot be entered
        sideways = _cup_spec(
            opening_axis=(1.0, 0.0, 0.0), opening_center=(0.1, 0.0, 0.06)
        )
        assert not col.check_opening(CUP, sideways).path_clear

    def test_input_errors(self) -> None:
        with pytest.raises(col.CollisionError, match="no collision piece"):
            col.check_opening([], _cup_spec())
        with pytest.raises(ValueError, match="positive"):
            col.check_opening(CUP, _cup_spec(), ball_radius=0.0)

    def test_containable_needs_the_physics_test(self) -> None:
        good = col.check_opening(CUP, _cup_spec())
        assert not col.allow_containable(good, None)
        assert col.allow_containable(good, col.DropTestResult(balls=10, inside=10))
        assert not col.allow_containable(good, col.DropTestResult(balls=10, inside=8))
        assert not col.allow_containable(good, col.DropTestResult(balls=0, inside=0))
        sealed = col.check_opening(
            [box((0.2, 0.2, 0.1), center=(0.0, 0.0, 0.05))], _cup_spec()
        )
        assert not sealed.passes
        assert not col.allow_containable(
            sealed, col.DropTestResult(balls=10, inside=10)
        )

    def test_spec_defaults_to_an_assumed_opening(self) -> None:
        assert _cup_spec().source is ParamSource.ASSUMED
        assert _cup_spec(source=ParamSource.MEASURED).source is ParamSource.MEASURED

    def test_drop_test_result_ratio(self) -> None:
        assert not col.DropTestResult(balls=10, inside=8).passed
        assert col.DropTestResult(balls=10, inside=9).passed
        assert not col.DropTestResult(balls=0, inside=0).passed


# ---------------------------------------------------------------------------
# Isolated jobs
# ---------------------------------------------------------------------------


class TestIsolation:
    """A worker in a child process under a hard time limit."""

    def test_a_worker_exchanges_files_with_its_job_directory(
        self, tmp_path: Path
    ) -> None:
        script = (
            "import json, sys\n"
            "from pathlib import Path\n"
            "job = Path(sys.argv[1])\n"
            "(job / 'out.txt').write_text(job.joinpath('in.txt').read_text().upper())\n"
            "print(json.dumps({'extra': sys.argv[2:]}))\n"
        )
        (tmp_path / "in.txt").write_text("hello", encoding="utf-8")

        result = run_isolated(script, tmp_path, "a", "b", timeout_s=60.0)

        assert (
            result.seconds < 60.0 and result.stdout.strip() == '{"extra": ["a", "b"]}'
        )
        assert (tmp_path / "out.txt").read_text(encoding="utf-8") == "HELLO"

    def test_a_worker_that_exceeds_its_limit_is_killed(self) -> None:
        import time

        started = time.perf_counter()
        with pytest.raises(
            IsolationTimeoutError, match="limit of 0.5 s and was killed"
        ) as info:
            run_isolated("import time\ntime.sleep(30)\n", Path("."), timeout_s=0.5)
        assert time.perf_counter() - started < 20.0
        assert info.value.seconds >= 0.5

    def test_a_failing_worker_reports_its_stderr(self) -> None:
        script = (
            "import sys\nprint('boom: no such mesh', file=sys.stderr)\nsys.exit(3)\n"
        )
        with pytest.raises(IsolationError, match="status 3 after") as info:
            run_isolated(script, Path("."), timeout_s=60.0)
        assert "boom: no such mesh" in str(info.value)

    def test_the_worker_loads_neither_the_package_nor_genesis(
        self, tmp_path: Path
    ) -> None:
        """A short job must not pay for the core and Genesis."""
        script = (
            "import sys\n"
            "from pathlib import Path\n"
            "heavy = sorted(m for m in sys.modules if m.split('.')[0] in "
            "{'cloud_robotics_sim', 'genesis', 'torch'})\n"
            "Path(sys.argv[1], 'modules.txt').write_text(repr(heavy))\n"
        )
        run_isolated(script, tmp_path, timeout_s=60.0)
        assert (tmp_path / "modules.txt").read_text(encoding="utf-8") == "[]"


def test_errors_share_the_package_base() -> None:
    """Every collision error is a package error."""
    assert issubclass(col.CollisionError, WorldAuthoringError)
    assert issubclass(col.MeshIntegrityError, col.CollisionError)
    assert issubclass(col.DecompositionError, col.CollisionError)
    assert issubclass(IsolationError, WorldAuthoringError)
    assert issubclass(IsolationTimeoutError, IsolationError)
