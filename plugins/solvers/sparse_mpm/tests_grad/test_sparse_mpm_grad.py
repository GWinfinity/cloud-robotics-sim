"""Gradient tests for the sparse-grid MPM solver (finite-difference gradcheck).

This module lives in its own directory so the plugin test runner gives it a
separate process. Two resource constraints shape it:

- Every ``gs.Scene.build()`` creates an offscreen GL context, and a win32
  process tolerates only a few dozen context create/destroy cycles before
  pyglet crashes natively in ``CreateWindowExW``.
- The solver's kernels are large (SVD + all material branches inlined), and
  each scene's solver instance pays their compilation memory again
  (~85 MB RSS per scene, not reclaimed on teardown — genesis's module-level
  kernels with frozen-struct args share it across scenes, our data-oriented
  method kernels do not).

So the gradchecks pack every material into ONE scene as spatially separated
blocks (stencils never share a grid cell, so the blocks evolve and
differentiate independently) and every finite-difference probe of a test
reuses one non-grad runner scene: the whole module costs a handful of
scenes instead of one per probe.

Run standalone (this module owns the one ``gs.init`` of the process):
``pytest plugins/solvers/sparse_mpm/tests_grad -q``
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


_DT = 2e-4
_DX = 1.0 / 64.0
_SPACING = 0.025
_N_BLOCK = 27  # 3 x 3 x 3 particles per material block

_W = None  # loss weights, initialized per test


def _lattice(center):
    """3 x 3 x 3 particle lattice of side _SPACING centered at ``center``."""
    axis = (np.arange(3) - 1) * _SPACING
    grid = np.meshgrid(axis, axis, axis, indexing="ij")
    return np.stack([g.reshape(-1) for g in grid], axis=1) + np.asarray(center)


def _make_scene(grad: bool, n_blocks: int):
    """Scene holding ``n_blocks`` material blocks along x in a 1.5 m domain.

    Block centres sit 0.2 m (8 cells) apart, so no two blocks share a stencil
    cell: their dynamics — and their gradients — are independent.
    """
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=_DT, substeps=1, gravity=(0.0, 0.0, -9.81), requires_grad=grad
        ),
        show_viewer=False,
    )
    solver = install(
        scene,
        SparseMPMOptions(
            dx=_DX,
            lower_bound=(0.0, 0.0, 0.0),
            upper_bound=(0.2 * n_blocks + 0.1, 1.0, 1.0),
            max_leaves_per_env=512,
        ),
    )
    _scenes_to_destroy.append(scene)
    return scene, solver


def _add_blocks(solver, block_kwargs):
    """One 27-particle block per entry of ``block_kwargs`` (add order)."""
    for i, kwargs in enumerate(block_kwargs):
        center = (0.15 + 0.2 * i, 0.5, 0.5)
        solver.add_particles(
            _lattice(center), _SPACING, E=3e5, nu=0.2, rho=1000.0, **kwargs
        )


def _base_state(n_blocks: int, jp0, seed: int = 7):
    """Jittered state for the packed blocks plus the loss weights (global).

    ``jp0`` is a per-block list (sand starts at 0, everything else at 1).
    """
    global _W
    import torch

    rng = np.random.default_rng(seed)
    n0 = n_blocks * _N_BLOCK
    pos = np.concatenate(
        [_lattice((0.15 + 0.2 * i, 0.5, 0.5)) for i in range(n_blocks)], axis=0
    )
    jp = np.concatenate([np.full(_N_BLOCK, jp0[i]) for i in range(n_blocks)])
    base = {
        "pos": (pos + rng.normal(0, 1e-4, pos.shape))[:, None, :].copy(),
        "vel": rng.normal(0, 0.05, (n0, 1, 3)),
        "C": np.zeros((n0, 1, 3, 3)),
        "F": np.broadcast_to(np.eye(3), (n0, 1, 3, 3)).copy(),
        "Jp": jp[:, None].copy(),
        "actu": np.zeros((n0, 1)),
    }
    _W = torch.from_numpy(rng.normal(0, 1.0, (n0, 1, 3))).double()
    return base


def _loss_from_pos(pos):
    # pos is (n, 3) at n_envs=0: index W with [:, 0, :] to avoid an
    # (n, 1, 3) x (n, 3) broadcast into an (n, n, 3) outer sum
    return float((pos * _W.numpy()[:, 0, :]).sum())


class _PackedGradcheck:
    """One grad scene + one reused FD runner scene for a set of blocks.

    The grad rollout records 3 steps from the base state and differentiates
    ``sum(pos_final * W)``; the FD probes then rerun the same 3 steps on the
    non-grad runner with one state entry perturbed. The blocks are
    independent (see _make_scene), so each block's adjoints and FD probes
    involve that block's particles only.
    """

    def __init__(self, block_kwargs, jp0, actu0=0.0):
        self._n_blocks = len(block_kwargs)
        self._base = _base_state(self._n_blocks, jp0)
        self._base["actu"][:] = actu0

        scene_g, self.solver_g = _make_scene(grad=True, n_blocks=self._n_blocks)
        _add_blocks(self.solver_g, block_kwargs)
        scene_g.build(n_envs=0)
        self._run(scene_g, self.solver_g, self._base)
        import torch

        st = scene_g.get_state().solvers["SparseMPMSolver"]
        loss = (st.pos * _W).sum()
        torch.autograd.backward(loss)
        self.g_pos = self.solver_g._pos.grad.to_numpy().copy()
        self.g_vel = self.solver_g._vel.grad.to_numpy().copy()
        self.g_actu = self.solver_g._p_actu.grad.to_numpy().copy()

        self._scene_fd, self._solver_fd = _make_scene(
            grad=False, n_blocks=self._n_blocks
        )
        _add_blocks(self._solver_fd, block_kwargs)
        self._scene_fd.build(n_envs=0)

    @staticmethod
    def _run(scene, solver, state):
        solver.set_state({k: v.copy() for k, v in state.items()})
        for _ in range(3):
            scene.step()

    def loss_fd(self, overrides=None):
        state = {k: v.copy() for k, v in self._base.items()}
        if overrides:
            for key, idx, delta in overrides:
                state[key][idx] += delta
        self._run(self._scene_fd, self._solver_fd, state)
        return _loss_from_pos(self._solver_fd.get_particles_pos())

    def check(self, key, idx, analytic, tag="", eps=1e-5):
        lp = self.loss_fd([(key, idx, eps)])
        lm = self.loss_fd([(key, idx, -eps)])
        fd = (lp - lm) / (2 * eps)
        an = analytic[idx]
        assert abs(fd - an) <= 1e-3 * max(
            1.0, abs(an)
        ), f"{tag}d(loss)/d({key}{idx}): analytic {an:.8e} vs FD {fd:.8e}"


def test_svd_materials_differentiable_smoke():
    """A differentiable scene accepts the SVD materials: the rollout records,
    backward runs, and the adjoints are finite and nonzero.
    """
    import torch

    scene, solver = _make_scene(grad=True, n_blocks=1)
    solver.add_particles(
        _lattice((0.15, 0.5, 0.5)), _SPACING, material="sand", E=3e5, nu=0.2, rho=1000.0
    )
    scene.build(n_envs=0)
    for _ in range(3):
        scene.step()
    st = scene.get_state().solvers["SparseMPMSolver"]
    loss = (st.pos**2).sum()
    torch.autograd.backward(loss)
    g_pos = solver._pos.grad.to_numpy()
    g_F = solver._F.grad.to_numpy()
    assert np.isfinite(g_pos).all() and not np.allclose(g_pos, 0.0)
    assert np.isfinite(g_F).all()


def test_gradients_match_finite_differences():
    """Hand-written transfer adjoints + autodiffed material vs central FD (f64).

    loss = sum(pos_final * W); analytic gradients come from
    torch.autograd.backward on the recorded rollout, FD from non-grad
    rollouts perturbed around the same initial state.
    """
    base = _base_state(1, [1.0])
    scene_g, solver_g = _make_scene(grad=True, n_blocks=1)
    solver_g.add_particles(
        _lattice((0.15, 0.5, 0.5)),
        _SPACING,
        material="elastic",
        E=3e5,
        nu=0.2,
        rho=1000.0,
    )
    scene_g.build(n_envs=0)
    _PackedGradcheck._run(scene_g, solver_g, base)
    import torch

    st = scene_g.get_state().solvers["SparseMPMSolver"]
    loss = (st.pos * _W).sum()
    torch.autograd.backward(loss)
    g_pos = solver_g._pos.grad.to_numpy().copy()
    g_vel = solver_g._vel.grad.to_numpy().copy()
    g_lam = solver_g._p_lam.grad.to_numpy().copy()
    assert np.isfinite(g_pos).all() and not np.allclose(g_pos, 0.0)

    scene_fd, solver_fd = _make_scene(grad=False, n_blocks=1)
    solver_fd.add_particles(
        _lattice((0.15, 0.5, 0.5)),
        _SPACING,
        material="elastic",
        E=3e5,
        nu=0.2,
        rho=1000.0,
    )
    scene_fd.build(n_envs=0)

    def loss_fd(overrides=None):
        state = {k: v.copy() for k, v in base.items()}
        if overrides:
            for key, idx, delta in overrides:
                state[key][idx] += delta
        _PackedGradcheck._run(scene_fd, solver_fd, state)
        return _loss_from_pos(solver_fd.get_particles_pos())

    # eps=1e-5: the atomic scatter order varies run to run (~1e-10 relative
    # forward noise in f64), which FD amplifies by 1/(2*eps); a wrong
    # adjoint would be off by O(1) relative, far above this floor
    eps = 1e-5
    for key, idx, analytic in [
        ("pos", (3, 0, 2), g_pos),
        ("pos", (17, 0, 0), g_pos),
        ("vel", (9, 0, 1), g_vel),
    ]:
        fd = (loss_fd([(key, idx, eps)]) - loss_fd([(key, idx, -eps)])) / (2 * eps)
        an = analytic[idx]
        assert abs(fd - an) <= 1e-3 * max(
            1.0, abs(an)
        ), f"d(loss)/d({key}{idx}): analytic {an:.8e} vs FD {fd:.8e}"

    # lam of one particle: a constant field, perturbed directly on the runner
    i_lam = 11
    lam_base = float(solver_fd._p_lam.to_numpy()[i_lam])

    def loss_with_lam(delta):
        lam = solver_fd._p_lam.to_numpy()
        lam[i_lam] = lam_base + delta
        solver_fd._p_lam.from_numpy(lam)
        try:
            return loss_fd()
        finally:
            lam[i_lam] = lam_base
            solver_fd._p_lam.from_numpy(lam)

    fd_lam = (loss_with_lam(eps) - loss_with_lam(-eps)) / (2 * eps)
    an_lam = g_lam[i_lam]
    assert abs(fd_lam - an_lam) <= 1e-3 * max(
        1.0, abs(an_lam)
    ), f"d(loss)/d(lam[{i_lam}]): analytic {an_lam:.8e} vs FD {fd_lam:.8e}"


_SVD_BLOCKS = [
    ("corotation", dict(material="elastic", model="corotation"), 1.0),
    ("liquid", dict(material="liquid"), 1.0),
    ("sand", dict(material="sand", friction_angle=45.0), 0.0),
    ("snow", dict(material="snow"), 1.0),
    ("liquid_viscous", dict(material="liquid", viscous=True), 1.0),
    (
        "elasto_plastic_vm",
        dict(material="elasto_plastic", use_von_mises=True, von_mises_yield_stress=1e4),
        1.0,
    ),
    (
        "elasto_plastic_clamp",
        dict(material="elasto_plastic", use_von_mises=False),
        1.0,
    ),
]


def test_gradients_match_finite_differences_svd_materials():
    """Autodiffed material branches + the custom SVD adjoint vs central FD.

    All seven SVD-material blocks share one grad scene and one FD runner
    (spatially separated, independent); sand starts from Jp = 0. The
    piecewise branches (clamps, yield surfaces) are measure-zero kinks the
    1e-5 probes do not straddle.
    """
    check = _PackedGradcheck(
        [kwargs for _, kwargs, _ in _SVD_BLOCKS],
        [jp0 for _, _, jp0 in _SVD_BLOCKS],
    )
    assert np.isfinite(check.g_pos).all() and not np.allclose(check.g_pos, 0.0)
    for i, (name, _, _) in enumerate(_SVD_BLOCKS):
        p = i * _N_BLOCK
        check.check("pos", (p + 3, 0, 2), check.g_pos, tag=f"[{name}] ")
        check.check("vel", (p + 9, 0, 1), check.g_vel, tag=f"[{name}] ")


def test_gradients_match_finite_differences_muscle():
    """Muscle adjoints vs FD, probing the actuation gradient explicitly.

    Both muscle models share one scene (actu = 0.3); the actuation stress
    E * actu * F @ (m_dir x m_dir) @ F^T is linear in actu, so
    d(loss)/d(actu) is nonzero away from actu = 0.
    """
    check = _PackedGradcheck(
        [
            dict(material="muscle", model="neohooken"),
            dict(material="muscle", model="corotation"),
        ],
        [1.0, 1.0],
        actu0=0.3,
    )
    assert np.isfinite(check.g_pos).all() and not np.allclose(check.g_pos, 0.0)
    assert np.isfinite(check.g_actu).all() and not np.allclose(check.g_actu, 0.0)
    for i, model in enumerate(["neohooken", "corotation"]):
        p = i * _N_BLOCK
        check.check("pos", (p + 3, 0, 2), check.g_pos, tag=f"[muscle-{model}] ")
        check.check("actu", (p + 5, 0), check.g_actu, tag=f"[muscle-{model}] ")
