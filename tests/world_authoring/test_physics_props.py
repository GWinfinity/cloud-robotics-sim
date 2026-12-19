"""Tests for ``world_authoring/physics_props.py``.

Every reference value is a closed-form result: box and cylinder formulas, a
hollow cup and an L-shape assembled from boxes. The boolean union tests need
the optional ``manifold3d`` package and are skipped without it.
"""

from __future__ import annotations

import math
import sys
from unittest import mock

import numpy as np
import pytest

from cloud_robotics_sim.world_authoring import physics_props as pp
from cloud_robotics_sim.world_authoring import transforms
from cloud_robotics_sim.world_authoring.geometry import Mesh, PartGeometry
from tests.optional_deps import manifold_only

from .meshes import box, cylinder, l_prism, open_box, slab_cup

RHO = 700.0
DENSITY = pp.Density(RHO, pp.DensitySource.DENSITY_PRIOR)


def _box_inertia(mass: float, a: float, b: float, c: float) -> np.ndarray:
    return np.diag(
        [
            mass * (b * b + c * c) / 12,
            mass * (a * a + c * c) / 12,
            mass * (a * a + b * b) / 12,
        ]
    )


def _l_boxes() -> tuple[Mesh, Mesh]:
    """Two overlapping boxes whose union is the L of ``meshes.l_prism``.

    The upright arm reaches down into the long arm over ``x in [0, 1]``,
    ``y in [0.75, 1]``, and every edge of that region is a multiple of
    ``1/64``, so the default voxel grid of the union cuts the union exactly.
    """
    long_arm = box((2.0, 1.0, 0.5), center=(1.0, 0.5, 0.25))
    short_arm = box((1.0, 1.25, 0.5), center=(0.5, 1.375, 0.25))
    return long_arm, short_arm


class TestExactIntegrals:
    """Volume, centre of mass and inertia of closed meshes against closed forms."""

    def test_box(self) -> None:
        properties = pp.solid_mass_properties(
            box((2.0, 3.0, 4.0), center=(1.0, 2.0, 3.0)), DENSITY
        )
        assert properties.method == "exact"
        assert properties.mass == pytest.approx(RHO * 24.0)
        assert properties.volume == pytest.approx(24.0)
        assert properties.center_of_mass == pytest.approx((1.0, 2.0, 3.0))
        # the tensor about the centre of mass does not depend on where the box is
        assert properties.inertia_matrix() == pytest.approx(
            _box_inertia(RHO * 24.0, 2, 3, 4)
        )

    def test_parallel_axis(self) -> None:
        """``about`` moves the tensor to a parallel frame through a given origin."""
        properties = pp.solid_mass_properties(
            box((2.0, 3.0, 4.0), center=(1.0, 2.0, 3.0)), DENSITY
        )
        centre = np.array([1.0, 2.0, 3.0])
        expected = _box_inertia(RHO * 24.0, 2, 3, 4) + RHO * 24.0 * (
            float(centre @ centre) * np.eye(3) - np.outer(centre, centre)
        )
        assert properties.about((0.0, 0.0, 0.0)) == pytest.approx(expected)
        assert properties.about((1.0, 2.0, 3.0)) == pytest.approx(
            properties.inertia_matrix()
        )

    def test_a_far_away_solid_keeps_its_precision(self) -> None:
        """Integrating about the mesh's own centroid avoids cancelling large numbers."""
        far = box((1.0, 1.0, 1.0), center=(1e6, -1e6, 5e5))
        properties = pp.solid_mass_properties(far, DENSITY)
        assert properties.center_of_mass == pytest.approx(
            (1e6, -1e6, 5e5), rel=0, abs=1e-6
        )
        assert properties.inertia_matrix() == pytest.approx(_box_inertia(RHO, 1, 1, 1))

    def test_cylinder(self) -> None:
        """A fine polygonal prism approaches the cylinder formulas."""
        properties = pp.solid_mass_properties(cylinder(0.5, 1.0, 256), DENSITY)
        mass = RHO * math.pi * 0.25
        matrix = properties.inertia_matrix()
        assert properties.mass == pytest.approx(mass, rel=1e-3)
        assert matrix[2, 2] == pytest.approx(mass * 0.125, rel=1e-3)
        assert matrix[0, 0] == pytest.approx(mass * (3 * 0.25 + 1.0) / 12, rel=1e-3)
        assert matrix[0, 0] == pytest.approx(matrix[1, 1])
        assert properties.center_of_mass[2] == pytest.approx(0.5)

    def test_hollow_cup(self) -> None:
        """A single concave shell is integrated exactly, cavity included."""
        properties = pp.solid_mass_properties(open_box((0.2, 0.2, 0.1), 0.02), DENSITY)
        floor, walls = 0.2 * 0.2 * 0.02, 2 * 0.2 * 0.02 * 0.08 + 2 * 0.16 * 0.02 * 0.08
        assert properties.volume == pytest.approx(floor + walls)
        assert properties.center_of_mass[2] == pytest.approx(
            (floor * 0.01 + walls * 0.06) / (floor + walls)
        )
        assert properties.center_of_mass[:2] == pytest.approx((0.0, 0.0))

    def test_l_prism(self) -> None:
        """The L is a square minus a notch, in its moments of every order."""
        properties = pp.solid_mass_properties(l_prism(), DENSITY)
        assert properties.mass == pytest.approx(RHO * 1.5)
        assert properties.center_of_mass == pytest.approx((5 / 6, 5 / 6, 0.25))
        m_square, m_notch, m_l = RHO * 2.0, RHO * 0.5, RHO * 1.5
        c_square, c_notch = np.array([1.0, 1.0, 0.25]), np.array([1.5, 1.5, 0.25])
        c_l = np.array([5 / 6, 5 / 6, 0.25])
        # about the origin: square minus notch; then moved to the centre of mass
        expected = (
            _box_inertia(m_square, 2, 2, 0.5)
            + _offset(m_square, c_square)
            - _box_inertia(m_notch, 1, 1, 0.5)
            - _offset(m_notch, c_notch)
            - _offset(m_l, c_l)
        )
        assert properties.inertia_matrix() == pytest.approx(expected)

    def test_a_mesh_that_is_not_a_solid_is_refused(self) -> None:
        mesh = box((1, 1, 1))
        opened = Mesh(mesh.vertices, np.delete(mesh.faces, 0, axis=0))
        with pytest.raises(
            pp.MassPropertiesError, match="closed solid: 3 boundary edge"
        ):
            pp.solid_mass_properties(opened, DENSITY)

    def test_an_inward_solid_is_refused(self) -> None:
        mesh = box((1, 1, 1))
        with pytest.raises(pp.MassPropertiesError, match="non-positive signed volume"):
            pp.solid_mass_properties(
                Mesh(mesh.vertices, mesh.faces[:, [0, 2, 1]]), DENSITY
            )


def _offset(mass: float, centre: np.ndarray) -> np.ndarray:
    return mass * (float(centre @ centre) * np.eye(3) - np.outer(centre, centre))


class TestCombined:
    """Mass properties of a part made of several pieces."""

    def test_touching_pieces_are_summed_exactly(self) -> None:
        pieces = [
            pp.SolidPiece(box((1, 1, 1)), DENSITY),
            pp.SolidPiece(box((1, 1, 1), center=(1.0, 0, 0)), DENSITY),
        ]
        properties = pp.combined_mass_properties(pieces)
        assert properties.method == "exact"
        assert properties.mass == pytest.approx(2 * RHO)
        assert properties.center_of_mass == pytest.approx((0.5, 0.0, 0.0))
        assert properties.inertia_matrix() == pytest.approx(
            _box_inertia(2 * RHO, 2, 1, 1)
        )

    def test_overlapping_boxes_count_the_overlap_once(self) -> None:
        """Two unit cubes overlapping over half a unit cube form a 1.5 x 1 x 1 block."""
        pieces = [
            pp.SolidPiece(box((1, 1, 1)), DENSITY),
            pp.SolidPiece(box((1, 1, 1), center=(0.5, 0, 0)), DENSITY),
        ]
        properties = pp.combined_mass_properties(pieces, resolution=48)
        assert properties.method == "voxel_union"
        assert properties.notes["overlapping_pairs"] == [[0, 1]]
        # summing the two pieces would give 2 * RHO
        assert properties.mass == pytest.approx(1.5 * RHO)
        assert properties.center_of_mass == pytest.approx((0.25, 0.0, 0.0))
        assert properties.inertia_matrix() == pytest.approx(
            _box_inertia(1.5 * RHO, 1.5, 1, 1)
        )

    def test_an_l_made_of_two_overlapping_boxes(self) -> None:
        pieces = [pp.SolidPiece(mesh, DENSITY) for mesh in _l_boxes()]
        properties = pp.combined_mass_properties(pieces, resolution=128)
        assert properties.method == "voxel_union"
        assert properties.notes["overlapping_pairs"] == [[0, 1]]
        assert properties.mass == pytest.approx(RHO * 1.5)
        assert properties.center_of_mass == pytest.approx((5 / 6, 5 / 6, 0.25))
        reference = pp.solid_mass_properties(l_prism(), DENSITY)
        assert properties.inertia_matrix() == pytest.approx(reference.inertia_matrix())

    def test_a_rotated_union_converges(self) -> None:
        """Off-grid boundaries are approximated; the error shrinks with the resolution."""
        rotation = transforms.make_transform(
            transforms.axis_angle_to_matrix(np.array([0.0, 0.0, 1.0]), math.radians(45))
        )
        pieces = [
            pp.SolidPiece(box((1, 1, 1)).transformed(rotation), DENSITY),
            pp.SolidPiece(
                box((1, 1, 1), center=(0.5, 0, 0)).transformed(rotation), DENSITY
            ),
        ]
        coarse = pp.combined_mass_properties(pieces, resolution=32)
        fine = pp.combined_mass_properties(pieces, resolution=192)
        assert coarse.mass == pytest.approx(fine.mass, rel=0.03)
        assert fine.mass == pytest.approx(1.5 * RHO, rel=0.01)
        for properties in (coarse, fine):
            # the union is symmetric about the diagonal through both centres
            assert properties.center_of_mass[0] == pytest.approx(
                properties.center_of_mass[1]
            )
            assert properties.center_of_mass[0] == pytest.approx(
                0.25 / math.sqrt(2), abs=0.01
            )

    def test_pieces_of_different_densities(self) -> None:
        steel = pp.Density(7850.0, pp.DensitySource.CATALOG, "steel")
        pieces = [
            pp.SolidPiece(box((1, 1, 1)), DENSITY),
            pp.SolidPiece(box((1, 1, 1), center=(0.5, 0, 0)), steel),
        ]
        properties = pp.combined_mass_properties(pieces, resolution=48)
        # the earlier piece owns the overlap
        assert properties.mass == pytest.approx(RHO + 0.5 * 7850.0)
        assert properties.notes["density"][1]["material"] == "steel"

    def test_non_convex_pieces_are_summed_with_a_warning_in_the_notes(self) -> None:
        pieces = [
            pp.SolidPiece(open_box((0.2, 0.2, 0.1), 0.02), DENSITY, name="cup"),
            pp.SolidPiece(
                box((0.05, 0.05, 0.05), center=(0.0, 0.0, 0.5)), DENSITY, name="ball"
            ),
        ]
        properties = pp.combined_mass_properties(pieces)
        assert properties.method == "exact"
        assert properties.notes["overlap"] == "unchecked"
        assert properties.notes["non_convex"] == ["cup"]

    @pytest.mark.parametrize(
        "pieces, resolution, message",
        [
            ([], 96, "no solid"),
            ([pp.SolidPiece(box((1, 1, 1)))], 4, "at least 8"),
        ],
    )
    def test_input_errors(
        self, pieces: list[pp.SolidPiece], resolution: int, message: str
    ) -> None:
        with pytest.raises(pp.MassPropertiesError, match=message):
            pp.combined_mass_properties(pieces, resolution=resolution)


class TestPart:
    """Mass properties of a part from its geometry."""

    def test_collision_pieces_are_the_solid(self) -> None:
        geometry = PartGeometry(
            visual=(box((5, 5, 5)),), collision=tuple(slab_cup((0.2, 0.2, 0.1), 0.02))
        )
        properties = pp.part_mass_properties(geometry, material_ref="abs")
        assert properties.method == "exact"
        assert properties.notes["density"][0] == {
            "value_kg_m3": 1050.0,
            "source": "catalog",
            "material": "abs",
        }
        floor, walls = 0.2 * 0.2 * 0.02, 2 * 0.2 * 0.02 * 0.08 + 2 * 0.16 * 0.02 * 0.08
        assert properties.mass == pytest.approx(1050.0 * (floor + walls))
        assert properties.center_of_mass[2] == pytest.approx(
            (floor * 0.01 + walls * 0.06) / (floor + walls)
        )

    def test_a_part_without_collision_falls_back_to_its_visual_mesh(self) -> None:
        geometry = PartGeometry(visual=(box((1, 2, 3)),), collision=())
        properties = pp.part_mass_properties(geometry, density_kg_m3=500.0)
        assert properties.mass == pytest.approx(3000.0)
        assert properties.notes["density"][0]["source"] == "density_prior"

    def test_a_part_without_geometry_is_refused(self) -> None:
        with pytest.raises(pp.MassPropertiesError, match="no geometry"):
            pp.part_mass_properties(PartGeometry(visual=(), collision=()))


class TestDensity:
    """Density resolution and its provenance."""

    def test_resolution_order(self) -> None:
        assert (
            pp.resolve_density(density_kg_m3=300.0).source
            is pp.DensitySource.DENSITY_PRIOR
        )
        assert pp.resolve_density("steel") == pp.MATERIAL_DENSITIES["steel"]
        adapted = pp.Density(1200.0, pp.DensitySource.CATALOG, "from_library")
        assert (
            pp.resolve_density(
                "custom", lookup=lambda name: adapted if name == "custom" else None
            )
            is adapted
        )
        unknown = pp.resolve_density("unobtainium")
        assert (unknown.source, unknown.material) == (
            pp.DensitySource.ASSUMED,
            "unobtainium",
        )
        assert unknown.value == pp.DEFAULT_DENSITY.value
        assert pp.resolve_density() is pp.DEFAULT_DENSITY

    def test_an_explicit_density_wins_over_the_material(self) -> None:
        assert pp.resolve_density("steel", density_kg_m3=2.0).value == 2.0

    @pytest.mark.parametrize("value", [0.0, -1.0, math.inf, math.nan])
    def test_a_density_must_be_finite_and_positive(self, value: float) -> None:
        with pytest.raises(pp.MassPropertiesError, match="finite and positive"):
            pp.resolve_density(density_kg_m3=value)

    def test_a_catalog_density_needs_its_material(self) -> None:
        with pytest.raises(pp.MassPropertiesError, match="catalog density needs"):
            pp.Density(1.0, pp.DensitySource.CATALOG)

    def test_record(self) -> None:
        assert pp.MATERIAL_DENSITIES["oak"].record() == {
            "value_kg_m3": 750.0,
            "source": "catalog",
            "material": "oak",
        }


class TestInertia:
    """Whether an inertia tensor is physically possible."""

    def test_a_thin_plate_sits_on_the_triangle_inequality(self) -> None:
        plate = pp.solid_mass_properties(box((1.0, 1.0, 1e-4)), DENSITY)
        matrix = plate.inertia_matrix()
        report = pp.check_inertia(matrix)
        assert report.ok
        low, middle, high = report.principal
        assert low + middle == pytest.approx(high, rel=1e-6)
        assert low == pytest.approx(middle)

    @pytest.mark.parametrize(
        "matrix",
        [
            np.diag([1.0, 1.0, 3.0]),  # breaks the triangle inequality
            np.diag([1.0, 2.0, -3.0]),  # negative
            np.array(
                [[1.0, 0.0, 0.0], [0.5, 1.0, 0.0], [0.0, 0.0, 1.0]]
            ),  # not symmetric
            np.zeros((3, 3)),  # a massless tensor
            np.full((3, 3), np.nan),
        ],
    )
    def test_impossible_tensors_are_rejected(self, matrix: np.ndarray) -> None:
        report = pp.check_inertia(matrix)
        assert not report.ok and report.issues

    def test_properties_refuse_an_impossible_tensor(self) -> None:
        with pytest.raises(pp.InertiaError, match="positive definite"):
            pp.MassProperties(
                1.0, (0.0, 0.0, 0.0), ((0.0, 0.0, 0.0),) * 3, 1.0, "exact"
            )
        with pytest.raises(pp.InertiaError, match="mass must be finite and positive"):
            pp.MassProperties(
                0.0,
                (0.0, 0.0, 0.0),
                ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 2.0)),
                1.0,
                "exact",
            )

    def test_urdf_and_record(self) -> None:
        properties = pp.solid_mass_properties(box((1.0, 2.0, 3.0)), DENSITY)
        matrix = properties.inertia_matrix()
        assert properties.urdf_inertia() == pytest.approx(
            {
                "ixx": matrix[0, 0],
                "ixy": 0.0,
                "ixz": 0.0,
                "iyy": matrix[1, 1],
                "iyz": 0.0,
                "izz": matrix[2, 2],
            }
        )
        record = properties.record()
        assert (record["method"], record["volume"]) == ("exact", 6.0)
        assert record["density"]["source"] == "density_prior"


class TestManifoldUnion:
    """The exact boolean union, where manifold3d is installed."""

    @manifold_only
    def test_boolean_union_is_exact(self) -> None:
        pieces = [pp.SolidPiece(mesh, DENSITY) for mesh in _l_boxes()]
        properties = pp.manifold_union_mass_properties(pieces)
        assert properties.method == "manifold_union"
        assert properties.mass == pytest.approx(RHO * 1.5, rel=1e-5)
        assert properties.center_of_mass == pytest.approx(
            (5 / 6, 5 / 6, 0.25), abs=1e-6
        )

    @manifold_only
    def test_cross_check_reports_the_voxel_error(self) -> None:
        pieces = [pp.SolidPiece(mesh, DENSITY) for mesh in _l_boxes()]
        voxel = pp.combined_mass_properties(pieces, resolution=96)
        report = pp.cross_check_with_manifold(voxel, pieces)
        assert set(report) == {"mass", "volume", "center_of_mass", "inertia"}
        assert report["mass"] < 1e-6 and report["inertia"] < 1e-4

    def test_the_boolean_union_needs_one_density(self) -> None:
        steel = pp.Density(7850.0, pp.DensitySource.CATALOG, "steel")
        pieces = [
            pp.SolidPiece(box((1, 1, 1)), DENSITY),
            pp.SolidPiece(box((1, 1, 1)), steel),
        ]
        with pytest.raises(pp.MassPropertiesError, match="one density"):
            pp.manifold_union_mass_properties(pieces)

    def test_the_boolean_union_needs_a_piece(self) -> None:
        with pytest.raises(pp.MassPropertiesError, match="no solid"):
            pp.manifold_union_mass_properties([])

    def test_without_manifold3d_the_reason_is_named(self) -> None:
        with mock.patch.dict(sys.modules, {"manifold3d": None}):
            with pytest.raises(pp.MassPropertiesError, match="manifold3d"):
                pp.manifold_union_mass_properties(
                    [pp.SolidPiece(box((1, 1, 1)), DENSITY)]
                )
