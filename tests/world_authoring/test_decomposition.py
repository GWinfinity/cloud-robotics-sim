"""Tests for convex decomposition with CoACD (``collision.decompose_convex``).

CoACD's search is multi-threaded and its pieces are not guaranteed to be the
same from one process to the next, so these tests check properties of the
pieces (closed, convex, covering the solid, leaving the notch empty) rather
than exact hashes, except where a run is repeated inside one process.
"""

from __future__ import annotations

import time

import numpy as np
import pytest

from cloud_robotics_sim.world_authoring import collision as col
from cloud_robotics_sim.world_authoring.geometry import Mesh
from tests.optional_deps import coacd_only

from .meshes import box, cylinder, l_prism, open_box


def _options(**overrides: object) -> col.CoacdOptions:
    """Cheap parameters for tiny test meshes, run in-process."""
    fields: dict[str, object] = dict(
        threshold=0.05,
        max_convex_hull=8,
        max_ch_vertex=32,
        resolution=500,
        mcts_nodes=10,
        mcts_iterations=20,
        time_limit_s=None,
    )
    fields.update(overrides)
    return col.CoacdOptions(**fields)  # type: ignore[arg-type]


def _assert_valid_pieces(result: col.Decomposition, largest: int) -> None:
    assert 1 <= len(result.parts) <= largest
    for part in result.parts:
        assert col.check_mesh(part).ok
        assert col.check_convex(part, tolerance=1e-7).is_convex
    hashes = [part.content_hash for part in result.parts]
    assert hashes == sorted(hashes)
    assert result.volume_ratio == pytest.approx(1.0, rel=0.03)


def _unindexed(mesh: Mesh) -> Mesh:
    return Mesh(
        mesh.vertices[mesh.faces].reshape(-1, 3),
        np.arange(3 * len(mesh.faces)).reshape(-1, 3),
    )


class TestDecompose:
    """Convex decomposition with coacd."""

    def test_a_mesh_that_is_not_a_closed_solid_is_refused(self) -> None:
        """A non-manifold mesh would make CoACD remesh it for hours."""
        with pytest.raises(col.MeshIntegrityError, match="refusing .* boundary edge"):
            col.decompose_convex(_unindexed(box((1, 1, 1))), _options())

    def test_an_inward_mesh_is_refused(self) -> None:
        mesh = box((1, 1, 1))
        with pytest.raises(col.MeshIntegrityError, match="non-positive signed volume"):
            col.decompose_convex(
                Mesh(mesh.vertices, mesh.faces[:, [0, 2, 1]]), _options()
            )

    @pytest.mark.parametrize(
        "overrides",
        [
            {"threshold": 0.0},
            {"threshold": 1.5},
            {"max_convex_hull": 0},
            {"max_ch_vertex": 3},
            {"resolution": 10},
            {"mcts_nodes": 0},
            {"mcts_iterations": 0},
            {"mcts_max_depth": 0},
            {"max_faces": 3},
            {"time_limit_s": 0.0},
            {"time_limit_s": -1.0},
        ],
    )
    def test_out_of_range_options_are_rejected(
        self, overrides: dict[str, object]
    ) -> None:
        with pytest.raises(ValueError):
            col.decompose_convex(l_prism(), _options(**overrides))

    @coacd_only
    def test_the_l_prism_is_split_and_the_notch_stays_empty(self) -> None:
        result = col.decompose_convex(l_prism(), _options())
        _assert_valid_pieces(result, largest=8)
        notch = np.array([[1.5, 1.5, 0.25]])
        for part in result.parts:
            assert not col.points_inside(part, notch)[0]
        assert (result.dropped, result.decimation) == (0, None)
        assert result.seconds > 0.0

    @coacd_only
    def test_repeated_runs_in_one_process_give_the_same_pieces(self) -> None:
        first = col.decompose_convex(l_prism(), _options())
        second = col.decompose_convex(l_prism(), _options())
        assert [part.content_hash for part in first.parts] == [
            part.content_hash for part in second.parts
        ]

    @coacd_only
    def test_record_describes_the_run(self) -> None:
        result = col.decompose_convex(l_prism(), _options())
        record = result.record()
        assert record["tool"] == "coacd"
        assert record["pieces"] == len(result.parts)
        assert record["piece_hashes"] == [part.content_hash for part in result.parts]
        assert record["piece_vertices"] == [
            part.vertices.shape[0] for part in result.parts
        ]
        assert (
            record["options"]["seed"] == 0
            and record["options"]["preprocess_mode"] == "off"
        )
        assert (
            record["options"]["time_limit_s"] is None and record["decimation"] is None
        )

    @coacd_only
    def test_a_decomposition_that_takes_too_long_is_killed(self) -> None:
        started = time.perf_counter()
        with pytest.raises(
            col.DecompositionError, match="exceeded 0.3 s and was killed"
        ):
            col.decompose_convex(l_prism(), _options(time_limit_s=0.3))
        assert time.perf_counter() - started < 10.0

    @coacd_only
    def test_an_isolated_run_returns_valid_pieces(self) -> None:
        result = col.decompose_convex(l_prism(), _options(time_limit_s=120.0))
        _assert_valid_pieces(result, largest=8)
        assert result.options.time_limit_s == 120.0
        assert result.record()["options"]["time_limit_s"] == 120.0

    @coacd_only
    def test_the_default_options_run_isolated(self) -> None:
        """Without options the decomposition runs in a child process with a limit."""
        result = col.decompose_convex(l_prism())
        assert result.options == col.CoacdOptions()
        assert result.options.time_limit_s is not None
        _assert_valid_pieces(result, largest=32)

    @coacd_only
    def test_a_big_mesh_is_clustered_down_first(self) -> None:
        fine = cylinder(0.5, 1.0, 1500)
        assert len(fine.faces) == 6000
        result = col.decompose_convex(fine, _options(max_faces=300))
        assert result.decimation is not None
        record = result.decimation.record()
        assert (record["method"], record["faces_in"]) == ("vertex_clustering", 6000)
        assert record["faces_out"] <= 300 and record["pitch"] > 0.0
        # the clustering keeps the volume it had to restore within a few percent
        assert record["volume_ratio"] == pytest.approx(1.0, abs=0.1)
        _assert_valid_pieces(result, largest=8)

    def test_clustering_that_cannot_reach_the_cap_fails_loudly(self) -> None:
        """A box has no closed representation with four faces."""
        with pytest.raises(
            col.DecompositionError, match="could not reduce the mesh to 4 faces"
        ):
            col.decompose_convex(box((1, 1, 1)), _options(max_faces=4))

    @coacd_only
    @pytest.mark.slow
    def test_a_hollow_cup_keeps_its_cavity(self) -> None:
        """The decomposition of a single-shell cup leaves the cavity open."""
        cup = open_box((0.2, 0.2, 0.1), 0.02)
        result = col.decompose_convex(cup, _options(max_convex_hull=16))
        _assert_valid_pieces(result, largest=16)
        spec = col.ContainerSpec(
            cavity_center=(0.0, 0.0, 0.06),
            cavity_size=(0.16, 0.16, 0.08),
            opening_center=(0.0, 0.0, 0.1),
            opening_axis=(0.0, 0.0, 1.0),
            short_side=0.16,
        )
        assert col.check_opening(result.parts, spec).passes


def test_coacd_kwargs_match_the_record() -> None:
    """What is passed to coacd is what the record says."""
    options = col.CoacdOptions(threshold=0.1, max_faces=500, time_limit_s=None)
    kwargs = options.coacd_kwargs()
    assert kwargs["threshold"] == 0.1 and kwargs["preprocess_mode"] == "off"
    assert "max_faces" not in kwargs and "time_limit_s" not in kwargs
    assert options.record() == {**kwargs, "max_faces": 500, "time_limit_s": None}
