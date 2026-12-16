"""Sparse-grid MPM solver plugin: fixed-capacity device-side topology.

A material-point-method solver whose background grid is a per-env sparse
voxel structure instead of genesis's dense ``(grid, envs)`` array: a
fixed-capacity leaf pool (``leaf_dim**3`` cells per leaf) behind an
open-addressing hash table, rebuilt on device at every substep from the
particle stencils — particles flow, leaves exist only where they reach.

Design references:

- The transfer scheme (quadratic B-spline stencil, MLS-MPM affine momentum,
  grid update with gravity + cube boundary) mirrors genesis-world 1.5.0's
  dense MPM solver (``mpm_solver.py`` / ``legacy_coupler.py``) so results
  align with it within atomic-order rounding.
- The topology policy mirrors Newton/Warp's fixed-capacity in-place NanoVDB
  rebuild (Warp 1.16): capacity is preallocated, the rebuild rewrites the
  same buffers every substep (no per-step allocation, graph-capture safe),
  and overflow raises through the errno protocol (``register_errors``)
  instead of corrupting memory — the same policy upstream Steel adopted in
  0.3.0 (``REBUILD_VOXEL_CAPACITY_EXCEEDED``).
- The 60-bit leaf-key packing follows xuvdb's ``pack_key``.

v3 scope: all of genesis's material branches (neo-Hookean and corotation
elastic, liquid with/without viscosity, sand, snow, elasto-plastic with von
Mises or yield clamp) plus muscle, differentiable end to end — the
differentiable path follows genesis's split (autodiff materials, custom
SVD/scatter adjoints). No CPIC/rigid coupling yet.
"""

# mypy: ignore-errors
from __future__ import annotations

import math
from typing import TYPE_CHECKING

import genesis as gs
import genesis.utils.geom as gu
import numpy as np
import quadrants as qd
import torch
from genesis.engine.solvers.base_solver import Solver
from genesis.grad.bridge import no_grad, register_custom_backward
from genesis.utils.data import ArrayItem, DataKind

from .options import SparseMPMOptions

if TYPE_CHECKING:
    from genesis.engine.scene import Scene
    from genesis.engine.simulator import Simulator


# errno bits (one bit per error, see 'Solver.register_errors'); bit 0 is
# reserved for the backward pass of gradient-tracking solvers
# (genesis's BackwardErrorCode.INVALID_GRAD_NAN), so ours start above it
ERR_LEAF_CAPACITY = 0b10
ERR_HASH_FULL = 0b100
ERR_VELOCITY_NAN = 0b1000

# Material type ids (per-particle '_p_mat')
MAT_ELASTIC = 0
MAT_LIQUID = 1
MAT_ELASTIC_CORO = 2
MAT_SAND = 3
MAT_SNOW = 4
MAT_LIQUID_VISCOUS = 5
MAT_EP_VM = 6
MAT_EP_CLAMP = 7
MAT_MUSCLE = 8
MAT_MUSCLE_CORO = 9

_MATERIAL_IDS = {
    "elastic": MAT_ELASTIC,
    "liquid": MAT_LIQUID,
    "sand": MAT_SAND,
    "snow": MAT_SNOW,
    "elasto_plastic": MAT_EP_VM,
    "muscle": MAT_MUSCLE,
}

# Leaf keys pack three leaf coordinates offset into [0, 2**20) into an i64
# (xuvdb's pack_key layout); -1 marks an empty hash slot and is never a key.
_KEY_OFF = 1 << 19
_KEY_LIMIT = 1 << 20
_EMPTY_KEY = -1
# Multiplicative hash constant (64-bit golden ratio 0x9E3779B97F4A7C15,
# written as its signed i64 value: the unsigned literal exceeds int64)
_GOLDEN = -7046029254386353131


class _SparseMPMEntityMarker:
    """Dummy marker used to make ``n_entities > 0`` so the simulator resets our state."""

    def _destroy(self) -> None:
        pass

    pass


class SparseMPMState:
    """Dynamic state queried from a SparseMPMSolver (torch tensors)."""

    def __init__(self, solver: "SparseMPMSolver"):
        self._scene = solver._scene
        n_p, B = solver._n_p, solver._B
        dev, dtype = gs.device, gs.tc_float
        self.pos = torch.zeros((n_p, B, 3), dtype=dtype, device=dev)
        self.vel = torch.zeros((n_p, B, 3), dtype=dtype, device=dev)
        self.C = torch.zeros((n_p, B, 3, 3), dtype=dtype, device=dev)
        self.F = torch.zeros((n_p, B, 3, 3), dtype=dtype, device=dev)
        self.Jp = torch.zeros((n_p, B), dtype=dtype, device=dev)
        self.actu = torch.zeros((n_p, B), dtype=dtype, device=dev)

    def serializable(self) -> None:
        self._scene = None
        self.pos = self.pos.detach()
        self.vel = self.vel.detach()
        self.C = self.C.detach()
        self.F = self.F.detach()
        self.Jp = self.Jp.detach()
        self.actu = self.actu.detach()


@qd.data_oriented
class SparseMPMSolver(Solver):
    """MLS-MPM on a sparse voxel grid with fixed-capacity device-side topology.

    Notes:
    -----
    - Differentiable end to end (genesis's 1.4.7 protocol): the
      differentiable substep splits P2G into compute-F-tmp -> SVD (custom
      adjoint, genesis's 'func_backward_svd') -> material (autodiff) ->
      scatter (custom adjoint); the topology kernels are '@no_grad' and
      replayed from the boundary checkpoints.
    - Particles are added from the host before ``scene.build()`` through
      ``add_block``; the particle set is static afterwards.
    - The per-substep sequence is: reset topology -> mark leaves (hash
      insert, the claiming thread zeroes its leaf) -> P2G scatter -> grid
      update (gravity + boundary) -> G2P gather + advect + commit.
    """

    is_differentiable = True
    # 1.4.7 CheckpointMixin: 'data' declares the particle state the
    # simulator's boundary checkpoints save and restore around the
    # backward replay of each substep (see Simulator._reverse).
    is_checkpointable = True

    def __init__(self, scene: "Scene", sim: "Simulator", options: SparseMPMOptions):
        super().__init__(sim, options)
        self._scene = scene
        self._options = options
        self._dx = float(options.dx)
        self._inv_dx = 1.0 / self._dx
        self._leaf_log2 = int(options.leaf_log2)
        self._leaf_dim = options.leaf_dim
        self._cells = options.leaf_cells
        self._L = int(options.max_leaves_per_env)
        self._H = int(options.hash_capacity)
        self._lower = tuple(float(v) for v in options.lower_bound)
        self._upper = tuple(float(v) for v in options.upper_bound)
        self._restitution = float(options.boundary_restitution)

        # Host-side particle accumulation (add_block before build)
        self._host_pos: list[np.ndarray] = []
        self._host_vel: list[np.ndarray] = []
        self._host_lam: list[np.ndarray] = []
        self._host_mu: list[np.ndarray] = []
        self._host_mass: list[np.ndarray] = []
        self._host_pvol: list[np.ndarray] = []
        self._host_mat: list[np.ndarray] = []
        self._host_params: list[np.ndarray] = []
        self._host_jp0: list[np.ndarray] = []
        self._host_needs_svd: list[np.ndarray] = []
        self._host_actu: list[np.ndarray] = []
        self._host_mdir: list[np.ndarray] = []
        self._built = False
        self._n_p = 0
        self._B = 1

    @property
    def is_active(self) -> bool:
        return True

    @property
    def n_frames(self) -> int:
        """Particle state uses next/curr commit, not frames."""
        return 1

    # ------------------------------------------------------------------
    # Particle authoring (before build)
    # ------------------------------------------------------------------

    def add_block(
        self,
        lower: tuple[float, float, float],
        upper: tuple[float, float, float],
        spacing: float,
        *,
        material: str = "elastic",
        model: str = "neohooken",
        E: float = 3e5,
        nu: float = 0.2,
        rho: float = 1000.0,
        velocity: tuple[float, float, float] = (0.0, 0.0, 0.0),
        friction_angle: float = 45.0,
        yield_lower: float = 2.5e-2,
        yield_higher: float = 4.5e-3,
        viscous: bool = False,
        use_von_mises: bool = True,
        von_mises_yield_stress: float = 10000.0,
        actuation: float = 0.0,
        muscle_direction: tuple[float, float, float] = (0.0, 0.0, 1.0),
    ) -> int:
        """Sample a box of particles on a regular lattice; returns the count.

        Particle volume is ``spacing**3`` and mass ``rho * spacing**3``; the
        material arguments are those of ``add_particles``.
        """
        if self._built:
            raise RuntimeError("add_block must be called before scene.build()")
        if material not in _MATERIAL_IDS:
            raise ValueError(
                f"material must be one of {sorted(_MATERIAL_IDS)}, got {material!r}"
            )
        if spacing <= 0:
            raise ValueError(f"spacing must be positive, got {spacing}")
        if E <= 0 or rho <= 0:
            raise ValueError(f"E and rho must be positive, got E={E}, rho={rho}")
        if not -1.0 < nu < 0.5:
            raise ValueError(f"nu must be in (-1, 0.5), got {nu}")

        lower_a = np.asarray(lower, dtype=np.float64)
        upper_a = np.asarray(upper, dtype=np.float64)
        if (lower_a >= upper_a).any():
            raise ValueError(f"lower must be below upper, got {lower} / {upper}")
        lo_dom = np.asarray(self._lower)
        hi_dom = np.asarray(self._upper)
        if (lower_a < lo_dom).any() or (upper_a > hi_dom).any():
            raise ValueError(
                f"block {lower}..{upper} escapes the domain {self._lower}..{self._upper}"
            )

        counts = np.maximum(np.floor((upper_a - lower_a) / spacing).astype(np.int64), 1)
        axes = [lower_a[d] + (np.arange(counts[d]) + 0.5) * spacing for d in range(3)]
        grid = np.meshgrid(*axes, indexing="ij")
        pos = np.stack([g.reshape(-1) for g in grid], axis=1)
        return self.add_particles(
            pos,
            spacing,
            material=material,
            model=model,
            E=E,
            nu=nu,
            rho=rho,
            velocity=velocity,
            friction_angle=friction_angle,
            yield_lower=yield_lower,
            yield_higher=yield_higher,
            viscous=viscous,
            use_von_mises=use_von_mises,
            von_mises_yield_stress=von_mises_yield_stress,
            actuation=actuation,
            muscle_direction=muscle_direction,
        )

    def add_particles(
        self,
        positions: np.ndarray,
        spacing: float,
        *,
        material: str = "elastic",
        model: str = "neohooken",
        E: float = 3e5,
        nu: float = 0.2,
        rho: float = 1000.0,
        velocity: tuple[float, float, float] = (0.0, 0.0, 0.0),
        friction_angle: float = 45.0,
        yield_lower: float = 2.5e-2,
        yield_higher: float = 4.5e-3,
        viscous: bool = False,
        use_von_mises: bool = True,
        von_mises_yield_stress: float = 10000.0,
        actuation: float = 0.0,
        muscle_direction: tuple[float, float, float] = (0.0, 0.0, 1.0),
    ) -> int:
        """Add particles at explicit positions (n, 3); returns the count.

        ``spacing`` sets the particle volume (``spacing**3``) and mass
        (``rho * spacing**3``), independent of how the positions were sampled
        — pass genesis's ``_particle_volume``-derived spacing to align with a
        dense-MPM scene particle for particle.

        Materials mirror genesis's MPM materials: ``elastic`` (``model`` is
        ``"neohooken"`` or ``"corotation"``), ``liquid`` (``viscous=False``
        zeroes mu, genesis's default), ``sand`` (Drucker-Prager,
        ``friction_angle`` in degrees), ``snow`` (yield clamp + hardening),
        ``elasto_plastic`` (``use_von_mises`` selects the von Mises return
        mapping with ``von_mises_yield_stress``, else the ``yield_lower`` /
        ``yield_higher`` clamp) and ``muscle`` (an elastic base — ``model``
        again — plus genesis's actuation stress
        ``E * actu * F @ (m_dir x m_dir) @ F^T``; ``actuation`` is the initial
        per-particle actuation, ``muscle_direction`` the fiber direction).
        Sand starts with ``Jp = 0`` (genesis's ``_default_Jp``), every other
        material with ``Jp = 1``.
        """
        if self._built:
            raise RuntimeError("add_particles must be called before scene.build()")
        if material not in _MATERIAL_IDS:
            raise ValueError(
                f"material must be one of {sorted(_MATERIAL_IDS)}, got {material!r}"
            )
        if material in ("elastic", "muscle"):
            if model == "neohooken":
                mat_id = MAT_ELASTIC if material == "elastic" else MAT_MUSCLE
            elif model == "corotation":
                mat_id = MAT_ELASTIC_CORO if material == "elastic" else MAT_MUSCLE_CORO
            else:
                raise ValueError(
                    f"{material} model must be 'neohooken' or 'corotation', got {model!r}"
                )
        elif material == "liquid":
            mat_id = MAT_LIQUID_VISCOUS if viscous else MAT_LIQUID
        elif material == "elasto_plastic":
            mat_id = MAT_EP_VM if use_von_mises else MAT_EP_CLAMP
        else:
            mat_id = _MATERIAL_IDS[material]
        if von_mises_yield_stress <= 0:
            raise ValueError(
                f"von_mises_yield_stress must be positive, got {von_mises_yield_stress}"
            )
        if spacing <= 0:
            raise ValueError(f"spacing must be positive, got {spacing}")
        if E <= 0 or rho <= 0:
            raise ValueError(f"E and rho must be positive, got E={E}, rho={rho}")
        if not -1.0 < nu < 0.5:
            raise ValueError(f"nu must be in (-1, 0.5), got {nu}")
        if friction_angle <= 0:
            raise ValueError(f"friction_angle must be positive, got {friction_angle}")
        if yield_lower < 0 or yield_higher < 0:
            raise ValueError(
                f"yield bounds must be non-negative, got {yield_lower} / {yield_higher}"
            )

        pos = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
        lo_dom = np.asarray(self._lower)
        hi_dom = np.asarray(self._upper)
        if (pos < lo_dom).any() or (pos > hi_dom).any():
            raise ValueError(
                f"particles escape the domain {self._lower}..{self._upper}"
            )
        n = pos.shape[0]

        lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
        mu = E / (2.0 * (1.0 + nu))
        # Per-material extra parameters, packed (genesis's derived values):
        # sand -> (alpha from friction_angle, 0, 0); snow / elasto_plastic
        # clamp -> (yield_lower, yield_higher, 0); elasto_plastic von Mises ->
        # (yield stress, 0, 0); muscle -> (stiffness E, 0, 0).
        params = np.zeros((n, 3))
        if mat_id == MAT_SAND:
            sin_phi = math.sin(math.radians(friction_angle))
            params[:, 0] = math.sqrt(2.0 / 3.0) * 2.0 * sin_phi / (3.0 - sin_phi)
        elif mat_id in (MAT_SNOW, MAT_EP_CLAMP):
            params[:, 0] = yield_lower
            params[:, 1] = yield_higher
        elif mat_id == MAT_EP_VM:
            params[:, 0] = von_mises_yield_stress
        elif mat_id in (MAT_MUSCLE, MAT_MUSCLE_CORO):
            params[:, 0] = E
        jp0 = 0.0 if mat_id == MAT_SAND else 1.0
        # The SVD of F_tmp is computed for the materials whose stress or
        # plastic update reads U / S / V (genesis's 'needs_svd')
        needs_svd = mat_id not in (MAT_ELASTIC, MAT_LIQUID, MAT_MUSCLE)
        mdir = np.asarray(muscle_direction, dtype=np.float64)
        if mat_id in (MAT_MUSCLE, MAT_MUSCLE_CORO) and not np.linalg.norm(mdir) > 0:
            raise ValueError(
                f"muscle_direction must be non-zero, got {muscle_direction}"
            )

        self._host_pos.append(pos)
        self._host_vel.append(
            np.broadcast_to(np.asarray(velocity, dtype=np.float64), (n, 3)).copy()
        )
        self._host_lam.append(np.full(n, lam))
        self._host_mu.append(np.full(n, 0.0 if mat_id == MAT_LIQUID else mu))
        self._host_mass.append(np.full(n, rho * spacing**3))
        self._host_pvol.append(np.full(n, spacing**3))
        self._host_mat.append(np.full(n, mat_id, dtype=np.int32))
        self._host_params.append(params)
        self._host_jp0.append(np.full(n, jp0))
        self._host_needs_svd.append(np.full(n, int(needs_svd), dtype=np.int32))
        self._host_actu.append(np.full(n, float(actuation)))
        self._host_mdir.append(np.broadcast_to(mdir, (n, 3)).copy())
        return n

    # ------------------------------------------------------------------
    # Build / allocation
    # ------------------------------------------------------------------

    def build(self, n_envs: int) -> None:
        super().build(n_envs)
        self._B = self.n_envs_

        self._requires_grad = bool(self._scene.requires_grad)
        if not self._host_pos:
            raise RuntimeError(
                "SparseMPMSolver has no particles; call add_block() before build"
            )
        # The SVD of F_tmp is needed at all when any particle's material reads
        # U / S / V (genesis's 'is_svd_needed'); the differentiable path then
        # runs the standalone SVD kernel (custom adjoint) for every particle
        self._svd_needed = bool((np.concatenate(self._host_needs_svd) > 0).any())

        self._substep_dt = self._sim.substep_dt
        self._dt = float(self._substep_dt)

        gravity = self._options.gravity
        if gravity is None:
            sim_options = getattr(self._sim, "options", None) or getattr(
                self._sim, "_options", None
            )
            gravity = tuple(getattr(sim_options, "gravity", (0.0, 0.0, -9.81)))
        self._gravity_host = np.asarray(gravity, dtype=gs.np_float)

        pos = np.concatenate(self._host_pos, axis=0)
        vel = np.concatenate(self._host_vel, axis=0)
        self._n_p = pos.shape[0]

        # errno flags (see 'Solver.register_errors')
        self._errno = qd.field(gs.qd_int, shape=(self._B,))
        self.register_errors(
            self._errno,
            {
                ERR_LEAF_CAPACITY: lambda: (
                    f"Sparse MPM: leaf pool capacity {self._L} exceeded; "
                    "raise SparseMPMOptions.max_leaves_per_env"
                ),
                ERR_HASH_FULL: lambda: (
                    f"Sparse MPM: hash table of {self._H} slots is full; "
                    "raise SparseMPMOptions.hash_capacity"
                ),
                ERR_VELOCITY_NAN: lambda: (
                    "Sparse MPM: non-finite particle velocity (simulation blew up)"
                ),
            },
        )

        f32 = gs.qd_float
        mat3 = qd.types.matrix(3, 3, f32)
        B, L, C, H, n_p = self._B, self._L, self._cells, self._H, self._n_p
        ng = self._requires_grad

        # Particle state, batch-last like genesis's MPM. The next/tmp fields
        # keep every differentiable kernel free of in-place read-write (the
        # commit copies next into curr, genesis's double-buffering pattern).
        self._pos = qd.field(gs.qd_vec3, shape=(n_p, B), needs_grad=ng)
        self._vel = qd.field(gs.qd_vec3, shape=(n_p, B), needs_grad=ng)
        self._C = qd.field(mat3, shape=(n_p, B), needs_grad=ng)
        self._F = qd.field(mat3, shape=(n_p, B), needs_grad=ng)
        self._F_next = qd.field(mat3, shape=(n_p, B), needs_grad=ng)
        self._Jp = qd.field(f32, shape=(n_p, B), needs_grad=ng)
        self._Jp_next = qd.field(f32, shape=(n_p, B), needs_grad=ng)
        self._pos_next = qd.field(gs.qd_vec3, shape=(n_p, B), needs_grad=ng)
        self._vel_next = qd.field(gs.qd_vec3, shape=(n_p, B), needs_grad=ng)
        self._C_next = qd.field(mat3, shape=(n_p, B), needs_grad=ng)
        self._vel_tmp = qd.field(gs.qd_vec3, shape=(n_p, B), needs_grad=ng)
        # Split-path intermediates of the differentiable substep (the
        # non-grad path keeps them in registers inside the fused P2G kernel)
        if ng:
            self._F_tmp = qd.field(mat3, shape=(n_p, B), needs_grad=True)
            self._U = qd.field(mat3, shape=(n_p, B), needs_grad=True)
            self._S = qd.field(mat3, shape=(n_p, B), needs_grad=True)
            self._V = qd.field(mat3, shape=(n_p, B), needs_grad=True)
            self._stress = qd.field(mat3, shape=(n_p, B), needs_grad=True)
            # Pre-substep position snapshot for the hand-written adjoints:
            # the backward replay runs the commit (pos = pos_next) before
            # reversing the kernels, so reading _pos in the adjoints would
            # rebuild the stencils at the post-substep position
            self._pos_stencil = qd.field(gs.qd_vec3, shape=(n_p, B), needs_grad=False)
        # Per-particle constants
        self._p_mass = qd.field(f32, shape=(n_p,), needs_grad=ng)
        self._p_vol = qd.field(f32, shape=(n_p,), needs_grad=ng)
        self._p_lam = qd.field(f32, shape=(n_p,), needs_grad=ng)
        self._p_mu = qd.field(f32, shape=(n_p,), needs_grad=ng)
        self._p_mat = qd.field(gs.qd_int, shape=(n_p,))
        self._p_params = qd.field(gs.qd_vec3, shape=(n_p,))
        self._p_needs_svd = qd.field(gs.qd_int, shape=(n_p,))
        self._p_mdir = qd.field(gs.qd_vec3, shape=(n_p,))
        # Muscle actuation is per (particle, env) state (genesis's
        # 'particles.actu'), settable between steps through set_particles_actu
        self._p_actu = qd.field(f32, shape=(n_p, B), needs_grad=ng)

        # Sparse grid: per-env open-addressing hash -> fixed-capacity leaf pool
        self._hkeys = qd.field(qd.i64, shape=(B, H))
        self._hslots = qd.field(gs.qd_int, shape=(B, H))
        self._leaf_key = qd.field(qd.i64, shape=(B, L))
        self._leaf_count = qd.field(gs.qd_int, shape=(B,))
        # Prefix sums of the per-env leaf counts: the grid update walks the
        # flattened (work item, cell) space of exactly sum(leaf_count) items
        # (Steel's per-environment row counts), not B times the max
        self._work_offset = qd.field(gs.qd_int, shape=(B + 1,))
        self._g_mass = qd.field(f32, shape=(B, L, C), needs_grad=ng)
        self._g_vel_in = qd.field(gs.qd_vec3, shape=(B, L, C), needs_grad=ng)
        self._g_vel_out = qd.field(gs.qd_vec3, shape=(B, L, C), needs_grad=ng)

        self._gravity = qd.field(gs.qd_vec3, shape=(B,))
        self._lower_f = qd.field(f32, shape=(3,))
        self._upper_f = qd.field(f32, shape=(3,))

        # Upload particles (identical across envs in v1)
        self._pos.from_numpy(
            np.broadcast_to(pos[:, None, :], (n_p, B, 3)).copy().astype(gs.np_float)
        )
        self._vel.from_numpy(
            np.broadcast_to(vel[:, None, :], (n_p, B, 3)).copy().astype(gs.np_float)
        )
        eye = np.broadcast_to(np.eye(3), (n_p, B, 3, 3)).copy().astype(gs.np_float)
        self._F.from_numpy(eye)
        self._F_next.from_numpy(eye.copy())
        self._C.from_numpy(np.zeros((n_p, B, 3, 3), dtype=gs.np_float))
        jp0 = np.concatenate(self._host_jp0).astype(gs.np_float)
        self._Jp.from_numpy(np.broadcast_to(jp0[:, None], (n_p, B)).copy())
        self._Jp_next.from_numpy(np.broadcast_to(jp0[:, None], (n_p, B)).copy())
        self._p_mass.from_numpy(np.concatenate(self._host_mass).astype(gs.np_float))
        self._p_vol.from_numpy(np.concatenate(self._host_pvol).astype(gs.np_float))
        self._p_lam.from_numpy(np.concatenate(self._host_lam).astype(gs.np_float))
        self._p_mu.from_numpy(np.concatenate(self._host_mu).astype(gs.np_float))
        self._p_mat.from_numpy(np.concatenate(self._host_mat))
        self._p_params.from_numpy(np.concatenate(self._host_params).astype(gs.np_float))
        self._p_needs_svd.from_numpy(np.concatenate(self._host_needs_svd))
        self._p_mdir.from_numpy(np.concatenate(self._host_mdir).astype(gs.np_float))
        actu = np.concatenate(self._host_actu).astype(gs.np_float)
        self._p_actu.from_numpy(np.broadcast_to(actu[:, None], (n_p, B)).copy())
        self._gravity.from_numpy(np.broadcast_to(self._gravity_host, (B, 3)).copy())
        self._lower_f.from_numpy(np.asarray(self._lower, dtype=gs.np_float))
        self._upper_f.from_numpy(np.asarray(self._upper, dtype=gs.np_float))

        self._hkeys.fill(_EMPTY_KEY)
        self._leaf_count.fill(0)

        # Marker so Simulator.reset() restores our state via get/set_state
        self._entities.append(_SparseMPMEntityMarker())
        self._built = True

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------

    def _to_host(self, field: qd.Field) -> np.ndarray:
        """(n_p, B, ...) field -> (B, n_p, ...), squeezed to (n_p, ...) at n_envs == 0."""
        arr = field.to_numpy()
        if self._scene.n_envs == 0:
            return np.asarray(arr[:, 0])
        return np.asarray(np.moveaxis(arr, 1, 0))

    def get_particles_pos(self) -> np.ndarray:
        """Particle positions, (n_particles, 3) or (n_envs, n_particles, 3)."""
        if not self._built:
            raise RuntimeError("SparseMPMSolver has not been built yet")
        return self._to_host(self._pos)

    def get_particles_vel(self) -> np.ndarray:
        """Particle velocities, same layout as ``get_particles_pos``."""
        if not self._built:
            raise RuntimeError("SparseMPMSolver has not been built yet")
        return self._to_host(self._vel)

    def get_leaf_counts(self) -> np.ndarray:
        """Active leaf count of each env after the last substep."""
        if not self._built:
            raise RuntimeError("SparseMPMSolver has not been built yet")
        return self._leaf_count.to_numpy().copy()

    def set_particles_actu(self, actu) -> None:
        """Set the per-particle muscle actuation (genesis's 'set_particles_actu'
        with a single muscle group).

        ``actu`` is (n_particles,) — broadcast over the envs — or
        (n_particles, n_envs). Particles of non-muscle materials ignore it.
        """
        if not self._built:
            raise RuntimeError("SparseMPMSolver has not been built yet")
        a = np.asarray(actu, dtype=gs.np_float)
        if a.ndim == 1:
            if a.shape[0] != self._n_p:
                raise ValueError(
                    f"actu has {a.shape[0]} entries for {self._n_p} particles"
                )
            a = np.broadcast_to(a[:, None], (self._n_p, self._B)).copy()
        if a.shape != (self._n_p, self._B):
            raise ValueError(
                f"actu must be ({self._n_p},) or ({self._n_p}, {self._B}), "
                f"got {a.shape}"
            )
        self._p_actu.from_numpy(a)

    # ------------------------------------------------------------------
    # State protocol (Simulator.reset)
    # ------------------------------------------------------------------

    def get_state(self) -> "SparseMPMState | dict | None":
        """State between two steps (1.4.7 'Solver.get_state').

        Returns a :class:`SparseMPMState` of torch tensors; while a
        differentiable rollout is recorded, the read is registered with the
        autograd bridge so 'scene.backward()' routes the tensor gradients
        back through 'add_grad_from_state'.
        """
        if not self._built:
            return None
        state = SparseMPMState(self)
        self._kernel_state_to_tensors(
            state.pos, state.vel, state.C, state.F, state.Jp, state.actu
        )
        if self.is_recording:
            self.record_read(
                (state.pos, state.vel, state.C, state.F, state.Jp, state.actu),
                (self._pos, self._vel, self._C, self._F, self._Jp, self._p_actu),
            )
        return state

    def set_state(
        self,
        state: "SparseMPMState | dict | None",
        envs_idx: np.ndarray | None = None,
    ) -> None:
        """Write back what 'get_state' returned, or a dict of host arrays."""
        if state is None or not self._built:
            return
        if isinstance(state, SparseMPMState):
            self._kernel_state_from_tensors(
                state.pos, state.vel, state.C, state.F, state.Jp, state.actu
            )
            return
        self._pos.from_numpy(state["pos"])
        self._vel.from_numpy(state["vel"])
        self._C.from_numpy(state["C"])
        self._F.from_numpy(state["F"])
        self._Jp.from_numpy(state["Jp"])
        if "actu" in state:
            self._p_actu.from_numpy(state["actu"])

    def add_grad_from_state(self, grads, selection) -> None:
        """Seed the field adjoints with the gradients of a queried state.

        The loss may reach only some of the state tensors; the others arrive
        as None and seed zeros (the kernel takes every field at once).
        """
        if not self._requires_grad:
            return
        if all(g is None or g.numel() == 0 for g in grads):
            return
        pos_g, vel_g, C_g, F_g, Jp_g, actu_g = grads
        n_p, B = self._n_p, self._B
        dev, dtype = gs.device, gs.tc_float

        def _or_zero(g, shape):
            if g is None or g.numel() == 0:
                return torch.zeros(shape, dtype=dtype, device=dev)
            return g

        self._kernel_add_grad_from_tensors(
            _or_zero(pos_g, (n_p, B, 3)),
            _or_zero(vel_g, (n_p, B, 3)),
            _or_zero(C_g, (n_p, B, 3, 3)),
            _or_zero(F_g, (n_p, B, 3, 3)),
            _or_zero(Jp_g, (n_p, B)),
            _or_zero(actu_g, (n_p, B)),
        )

    @property
    def data(self):
        """Yield the particle state for the 1.4.7 checkpoint protocol.

        The boundary checkpoints the simulator saves and restores around the
        backward replay of each substep (see 'Simulator._reverse') must hold
        everything the replayed kernels read before writing: the full
        particle state. The grid pools and the topology are scratch, rebuilt
        by the replay itself; the material constants travel as INFO.
        """
        if not self._built:
            return
        yield ArrayItem("pos", DataKind.STATE, self._pos)
        yield ArrayItem("vel", DataKind.STATE, self._vel)
        yield ArrayItem("C", DataKind.STATE, self._C)
        yield ArrayItem("F", DataKind.STATE, self._F)
        yield ArrayItem("Jp", DataKind.STATE, self._Jp)
        yield ArrayItem("actu", DataKind.STATE, self._p_actu)
        yield ArrayItem("p_mass", DataKind.INFO, self._p_mass)
        yield ArrayItem("p_vol", DataKind.INFO, self._p_vol)
        yield ArrayItem("p_lam", DataKind.INFO, self._p_lam)
        yield ArrayItem("p_mu", DataKind.INFO, self._p_mu)
        yield ArrayItem("p_mat", DataKind.INFO, self._p_mat)
        yield ArrayItem("p_params", DataKind.INFO, self._p_params)
        yield ArrayItem("p_mdir", DataKind.INFO, self._p_mdir)

    def reset_grad(self) -> None:
        if not self._requires_grad:
            return
        for f in (
            self._pos,
            self._vel,
            self._C,
            self._F,
            self._F_next,
            self._Jp,
            self._Jp_next,
            self._pos_next,
            self._vel_next,
            self._C_next,
            self._vel_tmp,
            self._F_tmp,
            self._U,
            self._S,
            self._V,
            self._stress,
            self._g_mass,
            self._g_vel_in,
            self._g_vel_out,
            self._p_mass,
            self._p_vol,
            self._p_lam,
            self._p_mu,
            self._p_actu,
        ):
            f.grad.fill(0.0)

    def substep_post_coupling(self) -> None:
        pass

    def substep_pre_coupling(self) -> None:
        self._kernel_reset_topology()
        self._kernel_mark_leaves()
        self._kernel_work_offsets()
        if self._requires_grad:
            # The split path keeps every recorded kernel free of in-place
            # read-write and of the hash-lookup while loops that block
            # autodiff: F_tmp and the material update are autodiffed, the SVD
            # and the scatter carry hand-written adjoints (genesis's grad
            # path does the same split); G2P splits into gather -> advect ->
            # commit for the same reason
            self._kernel_snapshot_pos()
            self._kernel_compute_F_tmp()
            if self._svd_needed:
                self._kernel_svd()
            self._kernel_material()
            self._kernel_scatter()
            self._kernel_grid_update()
            self._kernel_g2p_gather()
            self._kernel_advect()
            self._kernel_commit()
        else:
            self._kernel_p2g()
            self._kernel_grid_update()
            self._kernel_g2p()

    # ------------------------------------------------------------------
    # Hash helpers
    # ------------------------------------------------------------------

    @qd.func
    def _pack_key(self, kx: qd.i32, ky: qd.i32, kz: qd.i32) -> qd.i64:
        """Pack leaf coords into the 60-bit key (xuvdb's layout); coords are
        kept in [-2**19, 2**19) by the domain boundary.
        """
        return (
            (qd.i64(kx + _KEY_OFF) << 40)
            | (qd.i64(ky + _KEY_OFF) << 20)
            | qd.i64(kz + _KEY_OFF)
        )

    @qd.func
    def _zero_leaf(self, i_b: qd.i32, slot: qd.i32):
        """Zero every cell of a freshly claimed leaf (the claimer owns it)."""
        for c in range(self._cells):
            self._g_mass[i_b, slot, c] = 0.0
            self._g_vel_in[i_b, slot, c] = qd.Vector([0.0, 0.0, 0.0])
            self._g_vel_out[i_b, slot, c] = qd.Vector([0.0, 0.0, 0.0])

    @qd.func
    def _hash_insert(self, i_b: qd.i32, kx: qd.i32, ky: qd.i32, kz: qd.i32):
        """Insert a leaf coord: claim a pool slot on first sight, zeroing it."""
        key = self._pack_key(kx, ky, kz)
        h = ((key * qd.i64(_GOLDEN)) >> 32) & (self._H - 1)
        found = 0
        probe = 0
        while found == 0:
            old = qd.atomic_cas(self._hkeys[i_b, h], _EMPTY_KEY, key)
            if old == _EMPTY_KEY:
                slot = qd.atomic_add(self._leaf_count[i_b], 1)
                if slot < self._L:
                    self._hslots[i_b, h] = slot
                    self._leaf_key[i_b, slot] = key
                    self._zero_leaf(i_b, slot)
                else:
                    self._hslots[i_b, h] = -1
                    qd.atomic_or(self._errno[i_b], ERR_LEAF_CAPACITY)
                found = 1
            elif old == key:
                found = 1
            else:
                h = (h + 1) & (self._H - 1)
                probe += 1
                if probe >= self._H:
                    qd.atomic_or(self._errno[i_b], ERR_HASH_FULL)
                    found = 1

    @qd.func
    def _hash_lookup(self, i_b: qd.i32, kx: qd.i32, ky: qd.i32, kz: qd.i32) -> qd.i32:
        """Return the pool slot of a leaf coord, or -1 when it was not marked."""
        key = self._pack_key(kx, ky, kz)
        h = ((key * qd.i64(_GOLDEN)) >> 32) & (self._H - 1)
        slot = -1
        searching = 1
        probe = 0
        while searching == 1:
            k = self._hkeys[i_b, h]
            if k == key:
                slot = self._hslots[i_b, h]
                searching = 0
            elif k == _EMPTY_KEY:
                searching = 0
            else:
                h = (h + 1) & (self._H - 1)
                probe += 1
                if probe >= self._H:
                    searching = 0
        return slot

    @qd.func
    def _sand_projection(self, S, Jp, alpha, lam, mu):
        """Drucker-Prager-style return mapping of the singular values (genesis
        Sand._sand_projection verbatim, with per-particle lam/mu/alpha).
        """
        S_out = qd.Matrix.zero(gs.qd_float, 3, 3)
        epsilon = qd.Vector.zero(gs.qd_float, 3)
        for i in qd.static(range(3)):
            epsilon[i] = qd.log(qd.max(qd.abs(S[i, i]), 1e-4))
            S_out[i, i] = 1.0
        tr = epsilon.sum() + Jp
        epsilon_hat = epsilon - tr / 3.0
        epsilon_hat_norm = epsilon_hat.norm(gs.EPS)

        Jp_new = gs.qd_float(0.0)
        if tr >= 0.0:
            Jp_new = tr
        else:
            Jp_new = 0.0
            delta_gamma = (
                epsilon_hat_norm + (3.0 * lam + 2.0 * mu) / (2.0 * mu) * tr * alpha
            )
            for i in qd.static(range(3)):
                S_out[i, i] = qd.exp(
                    epsilon[i]
                    - qd.max(0.0, delta_gamma) / epsilon_hat_norm * epsilon_hat[i]
                )
        return S_out, Jp_new

    @qd.func
    def _stencil(self, pos: qd.types.vector(3)):
        """Quadratic B-spline stencil: lowest cell, offset in cells, weights."""
        base = qd.floor(pos * self._inv_dx - 0.5).cast(gs.qd_int)
        fx = pos * self._inv_dx - base.cast(gs.qd_float)
        w = qd.Matrix.rows(
            [0.5 * (1.5 - fx) ** 2, 0.75 - (fx - 1.0) ** 2, 0.5 * (fx - 0.5) ** 2]
        )
        return base, fx, w

    @qd.func
    def _boundary(self, pos: qd.types.vector(3), vel: qd.types.vector(3)):
        """Genesis's cube boundary: clamp pos, bounce the velocity off walls."""
        lower = qd.Vector([self._lower_f[0], self._lower_f[1], self._lower_f[2]])
        upper = qd.Vector([self._upper_f[0], self._upper_f[1], self._upper_f[2]])
        is_bouncing = ((pos >= upper) & (vel >= 0)) | ((pos <= lower) & (vel <= 0))
        vel = qd.select(is_bouncing, -self._restitution * vel, vel)
        pos = qd.math.clamp(pos, lower, upper)
        return pos, vel

    # ------------------------------------------------------------------
    # Kernels
    # ------------------------------------------------------------------

    @qd.kernel
    def _kernel_reset_topology(self):
        for i_b, h in qd.ndrange(self._B, self._H):
            self._hkeys[i_b, h] = _EMPTY_KEY
        for i_b in qd.ndrange(self._B):
            self._leaf_count[i_b] = 0

    @qd.kernel
    def _kernel_mark_leaves(self):
        """Rebuild the topology: hash-insert every leaf any stencil touches.

        A 3-cell stencil spans at most two leaves per axis, so each particle
        probes the 8 corner combinations of {base, base + 2} per axis; the
        hash insert is idempotent under duplicates and races.
        """
        for i_p, i_b in qd.ndrange(self._n_p, self._B):
            base, fx_mark, w_mark = self._stencil(self._pos[i_p, i_b])
            for o in qd.static(qd.grouped(qd.ndrange(2, 2, 2))):
                self._hash_insert(
                    i_b,
                    (base[0] + 2 * o[0]) >> self._leaf_log2,
                    (base[1] + 2 * o[1]) >> self._leaf_log2,
                    (base[2] + 2 * o[2]) >> self._leaf_log2,
                )

    @qd.kernel
    def _kernel_work_offsets(self):
        """Prefix-sum the per-env leaf counts (serial scan in one thread)."""
        for _ in qd.ndrange(1):
            acc = qd.i32(0)
            for i_b in range(self._B):
                self._work_offset[i_b] = acc
                acc += self._leaf_count[i_b]
            self._work_offset[self._B] = acc

    @qd.func
    def _material_update(self, mat, F_tmp, U, S, V, Jp, params, lam, mu, actu, m_dir):
        """Stress, next deformation gradient and next plastic volume ratio of
        one particle — genesis's MPM material branches verbatim, shared by the
        fused P2G kernel (non-grad) and the split material kernel (grad, where
        autodiff reverses it).

        The neo-Hookean and non-viscous liquid stresses are the SVD-free
        branches; the others read the SVD of F_tmp (U, S, V). Muscle adds
        genesis's actuation stress ``E * actu * F @ (m_dir x m_dir) @ F^T``
        (stiffness E carried in params[0]) on top of its elastic base.
        """
        eye = qd.Matrix.identity(gs.qd_float, 3)
        J = F_tmp.determinant()
        F_new = eye
        Jp_new = Jp
        stress = qd.Matrix.zero(gs.qd_float, 3, 3)
        if mat == MAT_ELASTIC:
            F_new = F_tmp
            stress = mu * (F_tmp @ F_tmp.transpose()) + eye * (lam * qd.log(J) - mu)
        elif mat == MAT_LIQUID:
            F_new = eye * qd.pow(J, 1.0 / 3.0)
            stress = eye * (lam * J * (J - 1.0))
        elif mat == MAT_ELASTIC_CORO:
            F_new = F_tmp
            stress = 2.0 * mu * (
                F_new - U @ V.transpose()
            ) @ F_new.transpose() + eye * (lam * J * (J - 1.0))
        elif mat == MAT_SAND:
            S_new, Jp_new = self._sand_projection(S, Jp_new, params[0], lam, mu)
            F_new = U @ S_new @ V.transpose()
            log_S_sum = gs.qd_float(0.0)
            center = qd.Matrix.zero(gs.qd_float, 3, 3)
            for d in qd.static(range(3)):
                log_S_sum += qd.log(S[d, d])
                center[d, d] = 2.0 * mu * qd.log(S[d, d]) * (1.0 / S[d, d])
            for d in qd.static(range(3)):
                center[d, d] += lam * log_S_sum * (1.0 / S[d, d])
            stress = U @ center @ V.transpose() @ F_new.transpose()
        elif mat == MAT_SNOW:
            yl = params[0]
            yh = params[1]
            S_new = qd.Matrix.zero(gs.qd_float, 3, 3)
            for d in qd.static(range(3)):
                S_new[d, d] = qd.min(qd.max(S[d, d], 1.0 - yl), 1.0 + yh)
                Jp_new *= S[d, d] / S_new[d, d]
            F_new = U @ S_new @ V.transpose()
            # Hardening: the material stiffens as it is compressed
            h = qd.exp(10.0 * (1.0 - Jp))
            stress = 2.0 * mu * h * (
                F_new - U @ V.transpose()
            ) @ F_new.transpose() + eye * (lam * h * J * (J - 1.0))
        elif mat == MAT_LIQUID_VISCOUS:
            F_new = eye * qd.pow(J, 1.0 / 3.0)
            stress = 2.0 * mu * (
                F_tmp - U @ V.transpose()
            ) @ F_tmp.transpose() + eye * (lam * J * (J - 1.0))
        elif mat == MAT_EP_VM:
            # von Mises return mapping (genesis ElastoPlastic, use_von_mises)
            S_clamped = qd.max(S, 0.05)
            epsilon = qd.Vector(
                [
                    qd.log(S_clamped[0, 0]),
                    qd.log(S_clamped[1, 1]),
                    qd.log(S_clamped[2, 2]),
                ]
            )
            epsilon_hat = epsilon - epsilon.sum() / 3.0
            epsilon_hat_norm = epsilon_hat.norm(gs.EPS)
            delta_gamma = epsilon_hat_norm - params[0] / (2.0 * mu)
            if delta_gamma > 0.0:
                epsilon -= (delta_gamma / epsilon_hat_norm) * epsilon_hat
                S_new = qd.Matrix.zero(gs.qd_float, 3, 3)
                for d in qd.static(range(3)):
                    S_new[d, d] = qd.exp(epsilon[d])
                F_new = U @ S_new @ V.transpose()
            else:
                F_new = F_tmp
            stress = 2.0 * mu * (
                F_new - U @ V.transpose()
            ) @ F_new.transpose() + eye * (lam * J * (J - 1.0))
        elif mat == MAT_MUSCLE or mat == MAT_MUSCLE_CORO:
            # Genesis's Muscle: an elastic base plus the actuation stress
            # E * actu * F_tmp @ (m_dir x m_dir) @ F_tmp^T
            Fm = F_tmp @ m_dir
            actu_stress = params[0] * actu * Fm.outer_product(Fm)
            F_new = F_tmp
            if mat == MAT_MUSCLE:
                stress = (
                    mu * (F_tmp @ F_tmp.transpose())
                    + eye * (lam * qd.log(J) - mu)
                    + actu_stress
                )
            else:
                stress = (
                    2.0 * mu * (F_new - U @ V.transpose()) @ F_new.transpose()
                    + eye * (lam * J * (J - 1.0))
                    + actu_stress
                )
        else:  # MAT_EP_CLAMP
            yl = params[0]
            yh = params[1]
            S_new = qd.Matrix.zero(gs.qd_float, 3, 3)
            for d in qd.static(range(3)):
                S_new[d, d] = qd.min(qd.max(S[d, d], 1.0 - yl), 1.0 + yh)
            F_new = U @ S_new @ V.transpose()
            stress = 2.0 * mu * (
                F_new - U @ V.transpose()
            ) @ F_new.transpose() + eye * (lam * J * (J - 1.0))
        return stress, F_new, Jp_new

    @qd.kernel
    def _kernel_p2g(self):
        """Advect F, update the material, scatter momentum and mass.

        The affine momentum and the stress follow genesis's MLS-MPM exactly
        (``stress_scale = -dt * p_vol * 4 * inv_dx**2``); the material update
        is '_material_update', with the SVD of F_tmp computed per particle for
        the materials that read it.
        """
        eye = qd.Matrix.identity(gs.qd_float, 3)
        for i_p, i_b in qd.ndrange(self._n_p, self._B):
            F_tmp = (eye + self._dt * self._C[i_p, i_b]) @ self._F[i_p, i_b]
            U = eye
            S = eye
            V = eye
            if self._p_needs_svd[i_p] == 1:
                U, S, V = gu.qd_svd(F_tmp)
            stress, F_new, Jp_new = self._material_update(
                self._p_mat[i_p],
                F_tmp,
                U,
                S,
                V,
                self._Jp[i_p, i_b],
                self._p_params[i_p],
                self._p_lam[i_p],
                self._p_mu[i_p],
                self._p_actu[i_p, i_b],
                self._p_mdir[i_p],
            )
            self._F_next[i_p, i_b] = F_new
            self._Jp_next[i_p, i_b] = Jp_new

            mass = self._p_mass[i_p]
            stress_scale = -self._dt * self._p_vol[i_p] * 4.0 * self._inv_dx**2
            affine = stress_scale * stress + mass * self._C[i_p, i_b]

            base, fx, w = self._stencil(self._pos[i_p, i_b])
            cached_key = qd.i64(-1)
            cached_slot = qd.i32(-1)
            for off in qd.static(qd.grouped(qd.ndrange(3, 3, 3))):
                cell = base + off
                key = self._pack_key(
                    cell[0] >> self._leaf_log2,
                    cell[1] >> self._leaf_log2,
                    cell[2] >> self._leaf_log2,
                )
                if key != cached_key:
                    cached_key = key
                    cached_slot = self._hash_lookup(
                        i_b,
                        cell[0] >> self._leaf_log2,
                        cell[1] >> self._leaf_log2,
                        cell[2] >> self._leaf_log2,
                    )
                if cached_slot >= 0:
                    lc = cell & (self._leaf_dim - 1)
                    c = (lc[0] * self._leaf_dim + lc[1]) * self._leaf_dim + lc[2]
                    dpos = (off.cast(gs.qd_float) - fx) * self._dx
                    weight = w[off[0], 0] * w[off[1], 1] * w[off[2], 2]
                    qd.atomic_add(
                        self._g_vel_in[i_b, cached_slot, c],
                        weight * (mass * self._vel[i_p, i_b] + affine @ dpos),
                    )
                    qd.atomic_add(self._g_mass[i_b, cached_slot, c], weight * mass)

    @qd.kernel
    def _kernel_grid_update(self):
        """Momentum to velocity, gravity, domain boundary — active leaves only.

        The pool slots are compact (0 .. leaf_count-1) and the trip count
        is the device-read total of the per-env prefix sums, so the loop is
        active-proportional per env (Steel's per-environment row counts): a
        near-empty env costs no grid-update iterations in a mixed batch. The
        env of each flattened work item is found by binary search over the
        offsets (log2(B) steps on cached values).
        """
        n_work = self._work_offset[self._B] * self._cells
        for i_flat in range(n_work):
            wi = i_flat // self._cells
            c = i_flat % self._cells
            # The env owning work item wi: offsets[i_b] <= wi < offsets[i_b+1]
            lo = 0
            hi = self._B
            while lo < hi:
                mid = (lo + hi) // 2
                if self._work_offset[mid + 1] <= wi:
                    lo = mid + 1
                else:
                    hi = mid
            i_b = lo
            s = wi - self._work_offset[i_b]
            if s < self._leaf_count[i_b]:
                mass = self._g_mass[i_b, s, c]
                # mass > 0, not mass > EPS: an EPS guard leaves zero-velocity
                # holes at the stencil fringe (weights ~1e-4, mass below EPS),
                # and the C -> affine -> momentum -> C loop amplifies the
                # seed exponentially (measured x3.7/substep). vel_in and mass
                # are consistent non-negative sums, so the division is safe
                # for any positive mass.
                if mass > 0.0:
                    vel = self._g_vel_in[i_b, s, c] / mass
                    vel += self._dt * self._gravity[i_b]
                    key = self._leaf_key[i_b, s]
                    kx = qd.i32((key >> 40) & 0xFFFFF) - _KEY_OFF
                    ky = qd.i32((key >> 20) & 0xFFFFF) - _KEY_OFF
                    kz = qd.i32(key & 0xFFFFF) - _KEY_OFF
                    cell = qd.Vector(
                        [
                            kx * self._leaf_dim + c // (self._leaf_dim**2),
                            ky * self._leaf_dim + c // self._leaf_dim % self._leaf_dim,
                            kz * self._leaf_dim + c % self._leaf_dim,
                        ]
                    )
                    pos = cell.cast(gs.qd_float) * self._dx
                    _, vel = self._boundary(pos, vel)
                    self._g_vel_out[i_b, s, c] = vel

    @qd.kernel
    def _kernel_g2p(self):
        """Gather velocity and affine field, advect, commit the next state."""
        for i_p, i_b in qd.ndrange(self._n_p, self._B):
            base, fx, w = self._stencil(self._pos[i_p, i_b])
            vel = qd.Vector.zero(gs.qd_float, 3)
            C = qd.Matrix.zero(gs.qd_float, 3, 3)
            cached_key = qd.i64(-1)
            cached_slot = qd.i32(-1)
            for off in qd.static(qd.grouped(qd.ndrange(3, 3, 3))):
                cell = base + off
                key = self._pack_key(
                    cell[0] >> self._leaf_log2,
                    cell[1] >> self._leaf_log2,
                    cell[2] >> self._leaf_log2,
                )
                if key != cached_key:
                    cached_key = key
                    cached_slot = self._hash_lookup(
                        i_b,
                        cell[0] >> self._leaf_log2,
                        cell[1] >> self._leaf_log2,
                        cell[2] >> self._leaf_log2,
                    )
                gvel = qd.Vector.zero(gs.qd_float, 3)
                if cached_slot >= 0:
                    lc = cell & (self._leaf_dim - 1)
                    c = (lc[0] * self._leaf_dim + lc[1]) * self._leaf_dim + lc[2]
                    gvel = self._g_vel_out[i_b, cached_slot, c]
                weight = w[off[0], 0] * w[off[1], 1] * w[off[2], 2]
                dpos = off.cast(gs.qd_float) - fx
                vel += weight * gvel
                C += 4.0 * self._inv_dx * weight * gvel.outer_product(dpos)

            is_finite = (
                qd.abs(vel[0]) < 1e30
                and qd.abs(vel[1]) < 1e30
                and qd.abs(vel[2]) < 1e30
            )
            if not is_finite:
                qd.atomic_or(self._errno[i_b], ERR_VELOCITY_NAN)
            else:
                pos = self._pos[i_p, i_b] + self._dt * vel
                pos, vel = self._boundary(pos, vel)
                self._pos[i_p, i_b] = pos
                self._vel[i_p, i_b] = vel
                self._C[i_p, i_b] = C
                self._F[i_p, i_b] = self._F_next[i_p, i_b]
                self._Jp[i_p, i_b] = self._Jp_next[i_p, i_b]

    # ------------------------------------------------------------------
    # Differentiable path: split forward kernels + hand-written adjoints
    # (the hash-lookup while loops block quadrants autodiff, so every
    # recorded kernel with float effects carries a custom backward; see the
    # module-bottom registrations)
    # ------------------------------------------------------------------

    @qd.kernel
    def _kernel_snapshot_pos(self):
        """Snapshot the pre-substep position for the hand-written adjoints."""
        for i_p, i_b in qd.ndrange(self._n_p, self._B):
            self._pos_stencil[i_p, i_b] = self._pos[i_p, i_b]

    @qd.kernel
    def _kernel_compute_F_tmp(self):
        """Advect the deformation gradient over the substep (autodiffed).

        Autodiffed kernels must loop at the top level, so the identity lives
        inside the loop body.
        """
        for i_p, i_b in qd.ndrange(self._n_p, self._B):
            eye = qd.Matrix.identity(gs.qd_float, 3)
            self._F_tmp[i_p, i_b] = (eye + self._dt * self._C[i_p, i_b]) @ self._F[
                i_p, i_b
            ]

    @qd.kernel
    def _kernel_svd(self):
        """SVD of the advected deformation gradient of every particle.

        Run only when a material reads U / S / V (genesis's 'is_svd_needed');
        the backward is the closed form of genesis's 'func_backward_svd',
        which autodiff cannot derive.
        """
        for i_p, i_b in qd.ndrange(self._n_p, self._B):
            U, S, V = gu.qd_svd(self._F_tmp[i_p, i_b])
            self._U[i_p, i_b] = U
            self._S[i_p, i_b] = S
            self._V[i_p, i_b] = V

    @qd.kernel
    def _kernel_svd_grad(self):
        """Reverse the SVD, consuming the adjoints of its factors like autodiff
        (port of genesis's 'kernel_svd_grad').
        """
        for i_p, i_b in qd.ndrange(self._n_p, self._B):
            self._F_tmp.grad[i_p, i_b] = self._F_tmp.grad[
                i_p, i_b
            ] + _func_backward_svd(
                self._U.grad[i_p, i_b],
                self._S.grad[i_p, i_b],
                self._V.grad[i_p, i_b],
                self._U[i_p, i_b],
                self._S[i_p, i_b],
                self._V[i_p, i_b],
                gs.EPS,
            )
            self._U.grad[i_p, i_b] = qd.Matrix.zero(gs.qd_float, 3, 3)
            self._S.grad[i_p, i_b] = qd.Matrix.zero(gs.qd_float, 3, 3)
            self._V.grad[i_p, i_b] = qd.Matrix.zero(gs.qd_float, 3, 3)

    @qd.kernel
    def _kernel_material(self):
        """Material update from the stored F_tmp / U / S / V (autodiffed)."""
        for i_p, i_b in qd.ndrange(self._n_p, self._B):
            stress, F_new, Jp_new = self._material_update(
                self._p_mat[i_p],
                self._F_tmp[i_p, i_b],
                self._U[i_p, i_b],
                self._S[i_p, i_b],
                self._V[i_p, i_b],
                self._Jp[i_p, i_b],
                self._p_params[i_p],
                self._p_lam[i_p],
                self._p_mu[i_p],
                self._p_actu[i_p, i_b],
                self._p_mdir[i_p],
            )
            self._stress[i_p, i_b] = stress
            self._F_next[i_p, i_b] = F_new
            self._Jp_next[i_p, i_b] = Jp_new

    @qd.kernel
    def _kernel_scatter(self):
        """Scatter momentum and mass from the stored stress (adjoint by hand)."""
        for i_p, i_b in qd.ndrange(self._n_p, self._B):
            mass = self._p_mass[i_p]
            stress_scale = -self._dt * self._p_vol[i_p] * 4.0 * self._inv_dx**2
            affine = stress_scale * self._stress[i_p, i_b] + mass * self._C[i_p, i_b]

            base, fx, w = self._stencil(self._pos[i_p, i_b])
            cached_key = qd.i64(-1)
            cached_slot = qd.i32(-1)
            for off in qd.static(qd.grouped(qd.ndrange(3, 3, 3))):
                cell = base + off
                key = self._pack_key(
                    cell[0] >> self._leaf_log2,
                    cell[1] >> self._leaf_log2,
                    cell[2] >> self._leaf_log2,
                )
                if key != cached_key:
                    cached_key = key
                    cached_slot = self._hash_lookup(
                        i_b,
                        cell[0] >> self._leaf_log2,
                        cell[1] >> self._leaf_log2,
                        cell[2] >> self._leaf_log2,
                    )
                if cached_slot >= 0:
                    lc = cell & (self._leaf_dim - 1)
                    c = (lc[0] * self._leaf_dim + lc[1]) * self._leaf_dim + lc[2]
                    dpos = (off.cast(gs.qd_float) - fx) * self._dx
                    weight = w[off[0], 0] * w[off[1], 1] * w[off[2], 2]
                    qd.atomic_add(
                        self._g_vel_in[i_b, cached_slot, c],
                        weight * (mass * self._vel[i_p, i_b] + affine @ dpos),
                    )
                    qd.atomic_add(self._g_mass[i_b, cached_slot, c], weight * mass)

    @qd.kernel
    def _kernel_g2p_gather(self):
        """Gather the grid velocity and affine field into vel_tmp / C_next."""
        for i_p, i_b in qd.ndrange(self._n_p, self._B):
            base, fx, w = self._stencil(self._pos[i_p, i_b])
            vel = qd.Vector.zero(gs.qd_float, 3)
            C = qd.Matrix.zero(gs.qd_float, 3, 3)
            cached_key = qd.i64(-1)
            cached_slot = qd.i32(-1)
            for off in qd.static(qd.grouped(qd.ndrange(3, 3, 3))):
                cell = base + off
                key = self._pack_key(
                    cell[0] >> self._leaf_log2,
                    cell[1] >> self._leaf_log2,
                    cell[2] >> self._leaf_log2,
                )
                if key != cached_key:
                    cached_key = key
                    cached_slot = self._hash_lookup(
                        i_b,
                        cell[0] >> self._leaf_log2,
                        cell[1] >> self._leaf_log2,
                        cell[2] >> self._leaf_log2,
                    )
                gvel = qd.Vector.zero(gs.qd_float, 3)
                if cached_slot >= 0:
                    lc = cell & (self._leaf_dim - 1)
                    c = (lc[0] * self._leaf_dim + lc[1]) * self._leaf_dim + lc[2]
                    gvel = self._g_vel_out[i_b, cached_slot, c]
                weight = w[off[0], 0] * w[off[1], 1] * w[off[2], 2]
                dpos = off.cast(gs.qd_float) - fx
                vel += weight * gvel
                C += 4.0 * self._inv_dx * weight * gvel.outer_product(dpos)
            self._vel_tmp[i_p, i_b] = vel
            self._C_next[i_p, i_b] = C

    @qd.kernel
    def _kernel_advect(self):
        """Advect the gathered velocity into pos_next / vel_next (boundary)."""
        for i_p, i_b in qd.ndrange(self._n_p, self._B):
            vel = self._vel_tmp[i_p, i_b]
            is_finite = (
                qd.abs(vel[0]) < 1e30
                and qd.abs(vel[1]) < 1e30
                and qd.abs(vel[2]) < 1e30
            )
            if not is_finite:
                qd.atomic_or(self._errno[i_b], ERR_VELOCITY_NAN)
                self._pos_next[i_p, i_b] = self._pos[i_p, i_b]
                self._vel_next[i_p, i_b] = self._vel[i_p, i_b]
            else:
                pos = self._pos[i_p, i_b] + self._dt * vel
                pos, vel = self._boundary(pos, vel)
                self._pos_next[i_p, i_b] = pos
                self._vel_next[i_p, i_b] = vel

    @qd.kernel
    def _kernel_commit(self):
        """Commit the next state (pure copies; autodiff reverses them)."""
        for i_p, i_b in qd.ndrange(self._n_p, self._B):
            self._pos[i_p, i_b] = self._pos_next[i_p, i_b]
            self._vel[i_p, i_b] = self._vel_next[i_p, i_b]
            self._C[i_p, i_b] = self._C_next[i_p, i_b]
            self._F[i_p, i_b] = self._F_next[i_p, i_b]
            self._Jp[i_p, i_b] = self._Jp_next[i_p, i_b]

    @qd.kernel
    def _kernel_advect_grad(self):
        """Adjoint of '_kernel_advect': boundary masks, then consume and
        clear the pos_next / vel_next adjoints.
        """
        lower = qd.Vector([self._lower_f[0], self._lower_f[1], self._lower_f[2]])
        upper = qd.Vector([self._upper_f[0], self._upper_f[1], self._upper_f[2]])
        for i_p, i_b in qd.ndrange(self._n_p, self._B):
            pg = self._pos_next.grad[i_p, i_b]
            vg = self._vel_next.grad[i_p, i_b]
            vel_tmp = self._vel_tmp[i_p, i_b]
            pos_raw = self._pos_stencil[i_p, i_b] + self._dt * vel_tmp
            inside = (pos_raw > lower) & (pos_raw < upper)
            pos_g = qd.select(inside, pg, qd.Vector.zero(gs.qd_float, 3))
            bounce = ((pos_raw >= upper) & (vel_tmp >= 0)) | (
                (pos_raw <= lower) & (vel_tmp <= 0)
            )
            vel_g = qd.select(bounce, -self._restitution * vg, vg)
            self._vel_tmp.grad[i_p, i_b] += vel_g + self._dt * pos_g
            self._pos.grad[i_p, i_b] += pos_g
            self._pos_next.grad[i_p, i_b] = qd.Vector.zero(gs.qd_float, 3)
            self._vel_next.grad[i_p, i_b] = qd.Vector.zero(gs.qd_float, 3)

    @qd.kernel
    def _kernel_g2p_gather_grad(self):
        """Adjoint of '_kernel_g2p_gather' (genesis's
        kernel_transfer_grid_to_particles_grad, sparse layout): scatter the
        cell adjoints, add the weight-derivative position adjoint, consume
        and clear the vel_tmp / C_next adjoints.
        """
        for i_p, i_b in qd.ndrange(self._n_p, self._B):
            vel_g = self._vel_tmp.grad[i_p, i_b]
            C_g = self._C_next.grad[i_p, i_b]
            base, fx, w = self._stencil(self._pos_stencil[i_p, i_b])
            dw = qd.Matrix.rows([fx - 1.5, -2.0 * (fx - 1.0), fx - 0.5])
            fx_g = qd.Vector.zero(gs.qd_float, 3)
            cached_key = qd.i64(-1)
            cached_slot = qd.i32(-1)
            for off in qd.static(qd.grouped(qd.ndrange(3, 3, 3))):
                cell = base + off
                key = self._pack_key(
                    cell[0] >> self._leaf_log2,
                    cell[1] >> self._leaf_log2,
                    cell[2] >> self._leaf_log2,
                )
                if key != cached_key:
                    cached_key = key
                    cached_slot = self._hash_lookup(
                        i_b,
                        cell[0] >> self._leaf_log2,
                        cell[1] >> self._leaf_log2,
                        cell[2] >> self._leaf_log2,
                    )
                gvel = qd.Vector.zero(gs.qd_float, 3)
                c = qd.i32(0)
                if cached_slot >= 0:
                    lc = cell & (self._leaf_dim - 1)
                    c = (lc[0] * self._leaf_dim + lc[1]) * self._leaf_dim + lc[2]
                    gvel = self._g_vel_out[i_b, cached_slot, c]
                weight = w[off[0], 0] * w[off[1], 1] * w[off[2], 2]
                weight_grad = qd.Vector(
                    [
                        dw[off[0], 0] * w[off[1], 1] * w[off[2], 2],
                        w[off[0], 0] * dw[off[1], 1] * w[off[2], 2],
                        w[off[0], 0] * w[off[1], 1] * dw[off[2], 2],
                    ]
                )
                dpos = off.cast(gs.qd_float) - fx
                C_g_dpos = C_g @ dpos
                fx_g += (
                    gvel.dot(vel_g) + 4.0 * self._inv_dx * gvel.dot(C_g_dpos)
                ) * weight_grad
                fx_g -= 4.0 * self._inv_dx * weight * (C_g.transpose() @ gvel)
                if cached_slot >= 0:
                    qd.atomic_add(
                        self._g_vel_out.grad[i_b, cached_slot, c],
                        weight * (vel_g + 4.0 * self._inv_dx * C_g_dpos),
                    )
            self._pos.grad[i_p, i_b] += self._inv_dx * fx_g
            self._vel_tmp.grad[i_p, i_b] = qd.Vector.zero(gs.qd_float, 3)
            self._C_next.grad[i_p, i_b] = qd.Matrix.zero(gs.qd_float, 3, 3)

    @qd.kernel
    def _kernel_grid_update_grad(self):
        """Adjoint of '_kernel_grid_update': momentum-to-velocity division
        and the boundary mask; consumes and clears the vel_out adjoints.
        """
        n_work = self._work_offset[self._B] * self._cells
        for i_flat in range(n_work):
            wi = i_flat // self._cells
            c = i_flat % self._cells
            lo = 0
            hi = self._B
            while lo < hi:
                mid = (lo + hi) // 2
                if self._work_offset[mid + 1] <= wi:
                    lo = mid + 1
                else:
                    hi = mid
            i_b = lo
            s = wi - self._work_offset[i_b]
            if s < self._leaf_count[i_b]:
                vo_g = self._g_vel_out.grad[i_b, s, c]
                mass = self._g_mass[i_b, s, c]
                if mass > 0.0:
                    vel_in_v = self._g_vel_in[i_b, s, c]
                    vel_pre = vel_in_v / mass + self._dt * self._gravity[i_b]
                    key = self._leaf_key[i_b, s]
                    kx = qd.i32((key >> 40) & 0xFFFFF) - _KEY_OFF
                    ky = qd.i32((key >> 20) & 0xFFFFF) - _KEY_OFF
                    kz = qd.i32(key & 0xFFFFF) - _KEY_OFF
                    cell = qd.Vector(
                        [
                            kx * self._leaf_dim + c // (self._leaf_dim**2),
                            ky * self._leaf_dim + c // self._leaf_dim % self._leaf_dim,
                            kz * self._leaf_dim + c % self._leaf_dim,
                        ]
                    )
                    pos = cell.cast(gs.qd_float) * self._dx
                    lower = qd.Vector(
                        [self._lower_f[0], self._lower_f[1], self._lower_f[2]]
                    )
                    upper = qd.Vector(
                        [self._upper_f[0], self._upper_f[1], self._upper_f[2]]
                    )
                    bounce = ((pos >= upper) & (vel_pre >= 0)) | (
                        (pos <= lower) & (vel_pre <= 0)
                    )
                    vo_g_m = qd.select(bounce, -self._restitution * vo_g, vo_g)
                    self._g_vel_in.grad[i_b, s, c] += vo_g_m / mass
                    self._g_mass.grad[i_b, s, c] += (
                        -(vel_in_v / mass).dot(vo_g_m) / mass
                    )
                self._g_vel_out.grad[i_b, s, c] = qd.Vector.zero(gs.qd_float, 3)

    @qd.kernel
    def _kernel_scatter_grad(self):
        """Adjoint of '_kernel_scatter': gather the cell adjoints in the
        particle's own thread, backpropagate through the scatter into the
        stress / C / pos / vel / mass / volume adjoints (the material chain
        beyond the stress is autodiff's, through '_kernel_material' and
        '_kernel_svd_grad'); then a second pass consumes and clears the
        vel_in / mass adjoints.
        """
        for i_p, i_b in qd.ndrange(self._n_p, self._B):
            pos = self._pos_stencil[i_p, i_b]
            vel = self._vel[i_p, i_b]
            C = self._C[i_p, i_b]
            mass = self._p_mass[i_p]
            stress = self._stress[i_p, i_b]
            stress_scale = -self._dt * self._p_vol[i_p] * 4.0 * self._inv_dx**2
            affine = stress_scale * stress + mass * C

            base, fx, w = self._stencil(pos)
            dw = qd.Matrix.rows([fx - 1.5, -2.0 * (fx - 1.0), fx - 0.5])
            affine_g = qd.Matrix.zero(gs.qd_float, 3, 3)
            vel_g = qd.Vector.zero(gs.qd_float, 3)
            m_g = gs.qd_float(0.0)
            fx_g = qd.Vector.zero(gs.qd_float, 3)
            cached_key = qd.i64(-1)
            cached_slot = qd.i32(-1)
            for off in qd.static(qd.grouped(qd.ndrange(3, 3, 3))):
                cell = base + off
                key = self._pack_key(
                    cell[0] >> self._leaf_log2,
                    cell[1] >> self._leaf_log2,
                    cell[2] >> self._leaf_log2,
                )
                if key != cached_key:
                    cached_key = key
                    cached_slot = self._hash_lookup(
                        i_b,
                        cell[0] >> self._leaf_log2,
                        cell[1] >> self._leaf_log2,
                        cell[2] >> self._leaf_log2,
                    )
                if cached_slot >= 0:
                    lc = cell & (self._leaf_dim - 1)
                    c = (lc[0] * self._leaf_dim + lc[1]) * self._leaf_dim + lc[2]
                    vi_g = self._g_vel_in.grad[i_b, cached_slot, c]
                    gm_g = self._g_mass.grad[i_b, cached_slot, c]
                    weight = w[off[0], 0] * w[off[1], 1] * w[off[2], 2]
                    dpos_w = (off.cast(gs.qd_float) - fx) * self._dx
                    affine_g += weight * vi_g.outer_product(dpos_w)
                    vel_g += weight * mass * vi_g
                    m_g += weight * (gm_g + vel.dot(vi_g))
                    weight_grad = qd.Vector(
                        [
                            dw[off[0], 0] * w[off[1], 1] * w[off[2], 2],
                            w[off[0], 0] * dw[off[1], 1] * w[off[2], 2],
                            w[off[0], 0] * w[off[1], 1] * dw[off[2], 2],
                        ]
                    )
                    fx_g += (
                        (mass * vel + affine @ dpos_w).dot(vi_g) + mass * gm_g
                    ) * weight_grad
                    fx_g -= self._dx * weight * (affine.transpose() @ vi_g)

            self._stress.grad[i_p, i_b] += stress_scale * affine_g
            self._p_vol.grad[i_p] += (stress * affine_g).sum() * (
                -self._dt * 4.0 * self._inv_dx**2
            )
            C_g = mass * affine_g
            m_g += (C * affine_g).sum()
            self._pos.grad[i_p, i_b] += self._inv_dx * fx_g
            self._vel.grad[i_p, i_b] += vel_g
            self._C.grad[i_p, i_b] += C_g
            self._p_mass.grad[i_p] += m_g

        # Second pass: clear the vel_in / mass adjoints the particle loop
        # consumed (many particles read each cell, so the clear cannot race
        # inside that loop)
        n_work = self._work_offset[self._B] * self._cells
        for i_flat in range(n_work):
            wi = i_flat // self._cells
            c = i_flat % self._cells
            lo = 0
            hi = self._B
            while lo < hi:
                mid = (lo + hi) // 2
                if self._work_offset[mid + 1] <= wi:
                    lo = mid + 1
                else:
                    hi = mid
            i_b = lo
            s = wi - self._work_offset[i_b]
            if s < self._leaf_count[i_b]:
                self._g_vel_in.grad[i_b, s, c] = qd.Vector.zero(gs.qd_float, 3)
                self._g_mass.grad[i_b, s, c] = 0.0

    # ------------------------------------------------------------------
    # State <-> torch tensor kernels (get_state / set_state / grad seeds)
    # ------------------------------------------------------------------

    @qd.kernel
    def _kernel_state_to_tensors(
        self,
        pos_t: qd.types.ndarray(),
        vel_t: qd.types.ndarray(),
        C_t: qd.types.ndarray(),
        F_t: qd.types.ndarray(),
        Jp_t: qd.types.ndarray(),
        actu_t: qd.types.ndarray(),
    ):
        for i_p, i_b in qd.ndrange(self._n_p, self._B):
            for d in qd.static(range(3)):
                pos_t[i_p, i_b, d] = self._pos[i_p, i_b][d]
                vel_t[i_p, i_b, d] = self._vel[i_p, i_b][d]
                for e in qd.static(range(3)):
                    C_t[i_p, i_b, d, e] = self._C[i_p, i_b][d, e]
                    F_t[i_p, i_b, d, e] = self._F[i_p, i_b][d, e]
            Jp_t[i_p, i_b] = self._Jp[i_p, i_b]
            actu_t[i_p, i_b] = self._p_actu[i_p, i_b]

    @qd.kernel
    def _kernel_state_from_tensors(
        self,
        pos_t: qd.types.ndarray(),
        vel_t: qd.types.ndarray(),
        C_t: qd.types.ndarray(),
        F_t: qd.types.ndarray(),
        Jp_t: qd.types.ndarray(),
        actu_t: qd.types.ndarray(),
    ):
        for i_p, i_b in qd.ndrange(self._n_p, self._B):
            for d in qd.static(range(3)):
                self._pos[i_p, i_b][d] = pos_t[i_p, i_b, d]
                self._vel[i_p, i_b][d] = vel_t[i_p, i_b, d]
                for e in qd.static(range(3)):
                    self._C[i_p, i_b][d, e] = C_t[i_p, i_b, d, e]
                    self._F[i_p, i_b][d, e] = F_t[i_p, i_b, d, e]
            self._Jp[i_p, i_b] = Jp_t[i_p, i_b]
            self._p_actu[i_p, i_b] = actu_t[i_p, i_b]

    @qd.kernel
    def _kernel_add_grad_from_tensors(
        self,
        pos_g: qd.types.ndarray(),
        vel_g: qd.types.ndarray(),
        C_g: qd.types.ndarray(),
        F_g: qd.types.ndarray(),
        Jp_g: qd.types.ndarray(),
        actu_g: qd.types.ndarray(),
    ):
        for i_p, i_b in qd.ndrange(self._n_p, self._B):
            for d in qd.static(range(3)):
                self._pos.grad[i_p, i_b][d] += pos_g[i_p, i_b, d]
                self._vel.grad[i_p, i_b][d] += vel_g[i_p, i_b, d]
                for e in qd.static(range(3)):
                    self._C.grad[i_p, i_b][d, e] += C_g[i_p, i_b, d, e]
                    self._F.grad[i_p, i_b][d, e] += F_g[i_p, i_b, d, e]
            self._Jp.grad[i_p, i_b] += Jp_g[i_p, i_b]
            self._p_actu.grad[i_p, i_b] += actu_g[i_p, i_b]


# ---------------------------------------------------------------------------
# SVD adjoint (ported verbatim from genesis-world 1.5.0's mpm_solver.py:
# 'func_signmax' / 'func_backward_svd') — the closed form autodiff cannot
# derive, consumed by '_kernel_svd_grad'.
# ---------------------------------------------------------------------------


@qd.func
def _func_signmax(a: float, eps: float):
    """Return a value of the sign of `a` and the magnitude of `a`, at least `eps`."""
    sign = qd.select(a >= 0, 1.0, -1.0)
    return sign * qd.max(qd.abs(a), eps)


@qd.func
def _func_backward_svd(grad_U, grad_S, grad_V, U, S, V, eps):
    """Return the adjoint of a matrix from those of the factors U, S, V of its
    singular value decomposition.
    """
    vt = V.transpose()
    ut = U.transpose()
    S_term = U @ grad_S @ vt

    s = qd.Vector([S[0, 0], S[1, 1], S[2, 2]]) ** 2
    F = qd.Matrix.zero(gs.qd_float, 3, 3)
    for i, j in qd.static(qd.ndrange(3, 3)):
        if qd.static(i != j):
            F[i, j] = 1.0 / _func_signmax(s[j] - s[i], eps)
    u_term = U @ ((F * (ut @ grad_U - grad_U.transpose() @ U)) @ S) @ vt
    v_term = U @ (S @ ((F * (vt @ grad_V - grad_V.transpose() @ V)) @ vt))
    return u_term + v_term + S_term


# ---------------------------------------------------------------------------
# Backward registrations (genesis.grad.bridge): the topology kernels carry no
# gradient; the SVD and the transfer kernels are reversed by hand because the
# SVD has no autodiff rule and the hash-lookup while loops block quadrants
# autodiff; the F-tmp advection, the material update and the commit copies
# reverse by autodiff.
# ---------------------------------------------------------------------------
no_grad(SparseMPMSolver._kernel_reset_topology)
no_grad(SparseMPMSolver._kernel_mark_leaves)
no_grad(SparseMPMSolver._kernel_work_offsets)
no_grad(SparseMPMSolver._kernel_snapshot_pos)
register_custom_backward(SparseMPMSolver._kernel_svd_grad)(SparseMPMSolver._kernel_svd)
register_custom_backward(SparseMPMSolver._kernel_scatter_grad)(
    SparseMPMSolver._kernel_scatter
)
register_custom_backward(SparseMPMSolver._kernel_grid_update_grad)(
    SparseMPMSolver._kernel_grid_update
)
register_custom_backward(SparseMPMSolver._kernel_g2p_gather_grad)(
    SparseMPMSolver._kernel_g2p_gather
)
register_custom_backward(SparseMPMSolver._kernel_advect_grad)(
    SparseMPMSolver._kernel_advect
)
