"""Behavioral tests for the sparse-grid MPM solver.

Coverage: exact free fall (uniform velocity field -> semi-implicit Euler),
topology tracking (active leaves == host-replicated stencil footprint),
fixed-capacity overflow through the errno protocol, multi-env independence,
liquid containment, and mixed-material / mixed-batch scenes. The
particle-for-particle dense-MPM parity tests live in ``../tests_parity``
and the finite-difference gradchecks in ``../tests_grad`` (own directories,
own processes: a win32 process tolerates only a limited number of GL
context and solver-kernel compilation cycles).

Run standalone (this module owns the one ``gs.init`` of the process):
``pytest plugins/solvers/sparse_mpm/tests -q``
"""

# ruff: noqa: E402, I001
from __future__ import annotations

import gc
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pytest
import genesis as gs

from plugins.solvers.sparse_mpm import SparseMPMOptions, install

if not gs._initialized:
    # f64 so the finite-difference gradcheck is meaningful
    gs.init(backend=gs.cpu, precision="64")

# Every gs.Scene builds an offscreen GL context (the rasterizer is
# unconditional) and scene <-> sim reference cycles defer its release to a
# later gc pass; a dozen accumulated contexts crash pyglet's win32 window
# creation natively (0xc000001d). Destroy each test's scenes explicitly.
_scenes_to_destroy = []


@pytest.fixture(autouse=True)
def _destroy_scenes_after_test():
    yield
    while _scenes_to_destroy:
        scene = _scenes_to_destroy.pop()
        try:
            scene.destroy()
        except Exception:
            pass
    # destroy() defers the GL-context release to the collection of the
    # scene <-> sim reference cycle; force that collection now, or the
    # deferred contexts accumulate across tests until pyglet's win32 window
    # creation crashes natively (access violation in _create)
    gc.collect()


_DT = 1e-3
_DX = 1.0 / 64.0
_DOMAIN_LO = (0.0, 0.0, 0.0)
_DOMAIN_HI = (1.0, 1.0, 1.0)
_BLOCK_LO = (0.4, 0.4, 0.4)
_BLOCK_HI = (0.6, 0.6, 0.6)
_SPACING = 0.025


def _make_solver(n_envs: int = 0, gravity=(0.0, 0.0, -9.81), dt=_DT, **overrides):
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(dt=dt, substeps=1, gravity=gravity),
        show_viewer=False,
    )
    # quadrants 1.4.0 does not return field memory on scene teardown (RSS
    # grows by the field bytes per scene for the process lifetime), so the
    # tests size the leaf pool for the actual block footprint (~30 leaves)
    # instead of the 1024 default — 16 scenes x 14.7 MB would otherwise
    # exhaust the process long before the suite ends
    overrides.setdefault("max_leaves_per_env", 256)
    options = SparseMPMOptions(
        dx=_DX, lower_bound=_DOMAIN_LO, upper_bound=_DOMAIN_HI, **overrides
    )
    solver = install(scene, options)
    _scenes_to_destroy.append(scene)
    return scene, solver


def _build_block(scene, solver, n_envs: int = 0, **block_kwargs):
    block_kwargs.setdefault("spacing", _SPACING)
    solver.add_block(_BLOCK_LO, _BLOCK_HI, **block_kwargs)
    scene.build(n_envs=n_envs)
    return solver


def _expected_leaf_count(pos: np.ndarray, dx: float, leaf_log2: int) -> int:
    """Host replica of the mark kernel: distinct leaves over all stencils."""
    base = np.floor(pos / dx - 0.5).astype(np.int64)
    leaves = set()
    for o0 in (0, 2):
        for o1 in (0, 2):
            for o2 in (0, 2):
                offs = np.array([o0, o1, o2])
                for lc in (base + offs) >> leaf_log2:
                    leaves.add(tuple(lc))
    return len(leaves)


def test_free_fall_matches_semi_implicit_euler():
    """Uniform velocity: C stays 0, stress stays 0, v/pos follow semi-implicit Euler.

    genesis's build() may run one warmup substep (kernel compilation; it is
    skipped when the kernels are already cached), so the analytic
    continuation below starts from the captured post-build state, whatever
    the warmup left it at.
    """
    gravity = np.array([0.0, 0.0, -9.81])
    scene, solver = _make_solver(gravity=tuple(gravity))
    _build_block(scene, solver, material="elastic")
    pos0 = solver.get_particles_pos().copy()
    vel0 = solver.get_particles_vel().copy()

    n_steps = 20
    for _ in range(n_steps):
        scene.step()

    vel_expected = vel0 + n_steps * _DT * gravity
    pos_expected = (
        pos0 + n_steps * _DT * vel0 + gravity * (_DT**2 * n_steps * (n_steps + 1) / 2.0)
    )
    vel = solver.get_particles_vel()
    pos = solver.get_particles_pos()
    np.testing.assert_allclose(vel, np.broadcast_to(vel_expected, vel.shape), atol=1e-6)
    np.testing.assert_allclose(pos, pos_expected, atol=1e-6)


def test_topology_tracks_particle_footprint():
    """Active leaves equal the host-replicated stencil footprint; nothing moves."""
    scene, solver = _make_solver(gravity=(0.0, 0.0, 0.0))
    _build_block(scene, solver, material="elastic")
    pos0 = solver.get_particles_pos().copy()

    scene.step()

    expected = _expected_leaf_count(pos0, _DX, 3)
    counts = solver.get_leaf_counts()
    assert counts.shape == (1,)
    assert counts[0] == expected
    # Zero gravity, zero velocity, stress-free: the block stays put exactly.
    np.testing.assert_array_equal(solver.get_particles_pos(), pos0)


def test_leaf_capacity_overflow_raises():
    """A leaf pool smaller than the footprint flags errno, not corruption.

    build() runs one warmup substep, so the overflow may surface during
    build itself; check_errno afterwards covers the other ordering.
    """
    scene, solver = _make_solver(gravity=(0.0, 0.0, 0.0), max_leaves_per_env=1)
    solver.add_block(_BLOCK_LO, _BLOCK_HI, _SPACING, material="elastic")
    with pytest.raises(Exception, match="leaf pool capacity"):
        scene.build(n_envs=0)
        solver.check_errno()


def test_multi_env_independence():
    """Identical envs evolve identically: no cross-env grid sharing."""
    scene, solver = _make_solver(n_envs=3)
    _build_block(scene, solver, n_envs=3, material="elastic")
    for _ in range(10):
        scene.step()
    pos = solver.get_particles_pos()
    assert pos.shape[0] == 3
    for b in range(1, 3):
        np.testing.assert_allclose(pos[b], pos[0], atol=1e-5)
    counts = solver.get_leaf_counts()
    assert counts.shape == (3,)
    assert (counts > 0).all()


def test_liquid_block_stays_in_domain():
    """A liquid block under gravity stays finite and inside the domain box."""
    scene, solver = _make_solver()
    _build_block(scene, solver, material="liquid")
    for _ in range(50):
        scene.step()
    pos = solver.get_particles_pos()
    assert np.isfinite(pos).all()
    assert (pos >= np.asarray(_DOMAIN_LO)).all()
    assert (pos <= np.asarray(_DOMAIN_HI)).all()
    counts = solver.get_leaf_counts()
    assert (counts <= 256).all()


def test_mixed_batch_envs_evolve_independently():
    """Per-env trip counts: a perturbed env must not perturb its neighbours.

    Env 1 of a B=2 batch gets an extra velocity after build (larger stencil
    footprint, different leaf count); env 0 must match a B=1 reference run.
    """
    # B=1 reference
    ref_scene, ref_solver = _make_solver(n_envs=0)
    _build_block(ref_scene, ref_solver, n_envs=0, material="elastic")

    scene, solver = _make_solver(n_envs=2)
    _build_block(scene, solver, n_envs=2, material="elastic")
    vel = solver._vel.to_numpy()
    vel[:, 1, 0] += 0.5
    solver._vel.from_numpy(vel)

    for _ in range(10):
        ref_scene.step()
        scene.step()

    pos = solver.get_particles_pos()
    np.testing.assert_allclose(pos[0], ref_solver.get_particles_pos(), atol=1e-5)
    counts = solver.get_leaf_counts()
    assert (counts > 0).all()
    assert np.isfinite(pos).all()


def test_mixed_materials_in_one_scene():
    """Two blocks with different materials and parameters coexist in one solver.

    Per-particle dispatch: each add call carries its own material id, E/nu/rho
    and material-specific params; the uploaded per-particle fields must
    reflect both blocks.
    """
    scene, solver = _make_solver(dt=2e-4)
    n_elastic = solver.add_block(
        (0.3, 0.3, 0.4), (0.45, 0.45, 0.55), 0.025, material="elastic", E=1e5, nu=0.3
    )
    solver.add_block(
        (0.55, 0.55, 0.4),
        (0.7, 0.7, 0.55),
        0.025,
        material="sand",
        E=3e5,
        nu=0.2,
        friction_angle=30.0,
    )
    scene.build(n_envs=0)

    lam = solver._p_lam.to_numpy()
    mu = solver._p_mu.to_numpy()
    mat = solver._p_mat.to_numpy()
    params = solver._p_params.to_numpy()
    assert mat[:n_elastic].max() == 0 and mat[n_elastic:].min() == 3
    # elastic block: lam/mu from E=1e5, nu=0.3; sand block: E=3e5, nu=0.2
    np.testing.assert_allclose(lam[:n_elastic], 1e5 * 0.3 / (1.3 * 0.4), rtol=1e-6)
    np.testing.assert_allclose(mu[n_elastic:], 3e5 / 2.4, rtol=1e-6)
    assert params[n_elastic:, 0].min() > 0.0  # sand alpha from friction_angle=30

    z0_elastic = solver.get_particles_pos()[:n_elastic, 2].mean()
    z0_sand = solver.get_particles_pos()[n_elastic:, 2].mean()
    for _ in range(50):
        scene.step()
    pos = solver.get_particles_pos()
    assert np.isfinite(pos).all()
    assert (pos >= np.asarray(_DOMAIN_LO)).all() and (
        pos <= np.asarray(_DOMAIN_HI)
    ).all()
    # both blocks fell under gravity
    assert pos[:n_elastic, 2].mean() < z0_elastic
    assert pos[n_elastic:, 2].mean() < z0_sand
