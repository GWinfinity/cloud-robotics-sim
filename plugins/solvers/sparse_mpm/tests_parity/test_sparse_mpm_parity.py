"""Particle-for-particle parity tests: sparse-grid MPM vs genesis's dense MPM.

Each test builds the genesis dense-MPM reference scene and the sparse solver
with the same particles, volumes and post-warmup state, then compares 20
steps of evolution. This module lives in its own directory so the plugin
test runner gives it a separate process: the reference scenes carry genesis's
dense grid fields and every scene pays the solver-kernel compilation memory
again on teardown (see tests_grad's docstring), so the parity scenes get a
fresh budget here.

Run standalone (this module owns the one ``gs.init`` of the process):
``pytest plugins/solvers/sparse_mpm/tests_parity -q``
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
    gs.init(backend=gs.cpu, precision="64")

# Every gs.Scene builds an offscreen GL context (the rasterizer is
# unconditional) and scene <-> sim reference cycles defer its release to a
# later gc pass; accumulated contexts crash pyglet's win32 window creation
# natively. Destroy each test's scenes explicitly and force the collection.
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
    gc.collect()


_DT = 1e-3
_DX = 1.0 / 64.0
_DOMAIN_LO = (0.0, 0.0, 0.0)
_DOMAIN_HI = (1.0, 1.0, 1.0)
_BLOCK_LO = (0.4, 0.4, 0.4)
_BLOCK_HI = (0.6, 0.6, 0.6)


def _make_solver(gravity=(0.0, 0.0, -9.81), dt=_DT):
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(dt=dt, substeps=1, gravity=gravity),
        show_viewer=False,
    )
    # Small leaf pool: the solver's scenes each leak their field memory on
    # teardown (quadrants 1.4.0), and the parity blocks need ~30 leaves
    options = SparseMPMOptions(
        dx=_DX,
        lower_bound=_DOMAIN_LO,
        upper_bound=_DOMAIN_HI,
        max_leaves_per_env=256,
    )
    solver = install(scene, options)
    _scenes_to_destroy.append(scene)
    return scene, solver


def _ref_scene(ref_material, dt):
    """Genesis dense-MPM reference scene with the block entity.

    The MPM domain is tightened around the block: the default
    (-1,-1,0)..(1,1,1) grid at density 64 is ~1M cells (~33 MB of fields
    leaked per scene), and the particles never come near a boundary this
    close during the rollout, so the dynamics are identical.
    """
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(dt=dt, substeps=1, gravity=(0.0, 0.0, -9.81)),
        mpm_options=gs.options.MPMOptions(
            lower_bound=(0.25, 0.25, 0.25), upper_bound=(0.75, 0.75, 0.75)
        ),
        show_viewer=False,
    )
    scene.add_entity(
        gs.morphs.Box(lower=_BLOCK_LO, upper=_BLOCK_HI),
        material=ref_material,
    )
    _scenes_to_destroy.append(scene)
    return scene


def _run_dense_parity(ref_material, material: str, dt: float = 2e-4, **ours_kwargs):
    """Particle-for-particle alignment with genesis's dense MPM solver.

    The genesis scene is built first; its sampled particle positions, particle
    volume, and post-warmup state are fed to the sparse solver verbatim (both
    builds run one warmup substep, so the sparse state is overwritten with the
    reference's post-warmup state), leaving atomic scatter order and the
    sparse topology as the only differences.
    """
    gravity = (0.0, 0.0, -9.81)

    ref_scene = _ref_scene(ref_material, dt)
    ref_scene.build(n_envs=0)
    ref_solver = ref_scene.sim.mpm_solver
    ref_particles = ref_solver.mpm_state.particles
    ref_state = {
        "pos": ref_particles.pos.to_numpy().copy(),
        "vel": ref_particles.vel.to_numpy().copy(),
        "C": ref_particles.C.to_numpy().copy(),
        "F": ref_particles.F.to_numpy().copy(),
        "Jp": ref_particles.Jp.to_numpy().copy(),
    }
    ref_vol = float(ref_solver._particle_volume)
    ref_spacing = ref_vol ** (1.0 / 3.0)
    n_p = ref_state["pos"].shape[0]

    # --- sparse solver, same particles, same post-warmup state ---
    scene, solver = _make_solver(gravity=gravity, dt=dt)
    solver.add_particles(
        ref_state["pos"][:, 0, :], ref_spacing, material=material, **ours_kwargs
    )
    scene.build(n_envs=0)
    assert solver._n_p == n_p
    solver.set_state(ref_state)
    np.testing.assert_array_equal(solver.get_particles_pos(), ref_state["pos"][:, 0, :])

    n_steps = 20
    for _ in range(n_steps):
        ref_scene.step()
        scene.step()

    ref_pos = ref_particles.pos.to_numpy()[:, 0, :]
    pos = solver.get_particles_pos()
    max_diff = float(np.abs(pos - ref_pos).max())
    assert (
        max_diff < 1e-3
    ), f"sparse vs dense MPM ({material}) diverged: max |dp| = {max_diff}"


def test_matches_genesis_dense_mpm():
    """Neo-Hookean elastic vs genesis's dense MPM (E/nu/rho explicit)."""
    _run_dense_parity(
        gs.materials.MPM.Elastic(E=3e5, nu=0.2, rho=1000.0, model="neohooken"),
        material="elastic",
        E=3e5,
        nu=0.2,
        rho=1000.0,
    )


def test_matches_genesis_dense_mpm_corotation():
    """Corotation elastic (SVD path) vs genesis's dense MPM."""
    _run_dense_parity(
        gs.materials.MPM.Elastic(E=3e5, nu=0.2, rho=1000.0, model="corotation"),
        material="elastic",
        model="corotation",
        E=3e5,
        nu=0.2,
        rho=1000.0,
    )


def test_matches_genesis_dense_mpm_sand():
    """Drucker-Prager sand (SVD + Jp projection) vs genesis's dense MPM."""
    _run_dense_parity(
        gs.materials.MPM.Sand(E=3e5, nu=0.2, rho=1000.0, friction_angle=45.0),
        material="sand",
        E=3e5,
        nu=0.2,
        rho=1000.0,
        friction_angle=45.0,
    )


def test_matches_genesis_dense_mpm_snow():
    """Hardening snow (SVD + yield clamp) vs genesis's dense MPM."""
    _run_dense_parity(
        gs.materials.MPM.Snow(E=3e5, nu=0.2, rho=1000.0),
        material="snow",
        E=3e5,
        nu=0.2,
        rho=1000.0,
    )


def test_matches_genesis_dense_mpm_liquid():
    """Non-viscous liquid vs genesis's dense MPM."""
    _run_dense_parity(
        gs.materials.MPM.Liquid(E=3e5, nu=0.2, rho=1000.0),
        material="liquid",
        E=3e5,
        nu=0.2,
        rho=1000.0,
    )


def test_matches_genesis_dense_mpm_liquid_viscous():
    """Viscous liquid (SVD path) vs genesis's dense MPM."""
    _run_dense_parity(
        gs.materials.MPM.Liquid(E=3e5, nu=0.2, rho=1000.0, viscous=True),
        material="liquid",
        viscous=True,
        E=3e5,
        nu=0.2,
        rho=1000.0,
    )


def test_matches_genesis_dense_mpm_elasto_plastic_vm():
    """Von Mises elasto-plastic vs genesis's dense MPM."""
    _run_dense_parity(
        gs.materials.MPM.ElastoPlastic(
            E=3e5, nu=0.2, rho=1000.0, use_von_mises=True, von_mises_yield_stress=1e4
        ),
        material="elasto_plastic",
        use_von_mises=True,
        von_mises_yield_stress=1e4,
        E=3e5,
        nu=0.2,
        rho=1000.0,
    )


def test_matches_genesis_dense_mpm_elasto_plastic_clamp():
    """Yield-clamp elasto-plastic vs genesis's dense MPM."""
    _run_dense_parity(
        gs.materials.MPM.ElastoPlastic(E=3e5, nu=0.2, rho=1000.0, use_von_mises=False),
        material="elasto_plastic",
        use_von_mises=False,
        E=3e5,
        nu=0.2,
        rho=1000.0,
    )


def test_matches_genesis_dense_mpm_muscle():
    """Muscle with nonzero actuation vs genesis's dense MPM (neohooken base).

    Mirrors _run_dense_parity with the actuation set on both sides after the
    reference build (genesis's actu lives outside the captured particle
    state).
    """
    gravity = (0.0, 0.0, -9.81)
    dt = 2e-4

    ref_scene = _ref_scene(
        gs.materials.MPM.Muscle(E=3e5, nu=0.2, rho=1000.0, model="neohooken"), dt
    )
    ref_scene.build(n_envs=0)
    ref_solver = ref_scene.sim.mpm_solver
    ref_particles = ref_solver.mpm_state.particles
    n_p = ref_particles.pos.shape[0]
    ref_solver.set_particles_actu(np.full(n_p, 0.5))
    ref_state = {
        "pos": ref_particles.pos.to_numpy().copy(),
        "vel": ref_particles.vel.to_numpy().copy(),
        "C": ref_particles.C.to_numpy().copy(),
        "F": ref_particles.F.to_numpy().copy(),
        "Jp": ref_particles.Jp.to_numpy().copy(),
    }
    ref_spacing = float(ref_solver._particle_volume) ** (1.0 / 3.0)

    scene, solver = _make_solver(gravity=gravity, dt=dt)
    solver.add_particles(
        ref_state["pos"][:, 0, :],
        ref_spacing,
        material="muscle",
        E=3e5,
        nu=0.2,
        rho=1000.0,
        actuation=0.5,
    )
    scene.build(n_envs=0)
    assert solver._n_p == n_p
    solver.set_state(ref_state)

    for _ in range(20):
        ref_scene.step()
        scene.step()

    ref_pos = ref_particles.pos.to_numpy()[:, 0, :]
    pos = solver.get_particles_pos()
    max_diff = float(np.abs(pos - ref_pos).max())
    assert (
        max_diff < 1e-3
    ), f"sparse vs dense MPM (muscle) diverged: max |dp| = {max_diff}"
