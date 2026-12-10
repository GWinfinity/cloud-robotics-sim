# SparseMPMSolver

MLS-MPM on a **sparse voxel grid** with fixed-capacity device-side topology —
a plugin alternative to genesis-world's dense-grid MPM solver for
large-domain × many-env scenes where the dense `(grid, envs)` array does not
fit.

## Design

- **Transfer scheme mirrors genesis 1.5.0's dense MPM** (quadratic B-spline
  stencil, MLS-MPM affine momentum, grid update with gravity + cube
  boundary), so results align with the dense solver within atomic-order
  rounding — verified particle-for-particle in
  `tests/test_sparse_mpm.py::test_matches_genesis_dense_mpm`.
- **Topology mirrors Newton/Warp's fixed-capacity in-place NanoVDB rebuild**
  (Warp 1.16): a per-env leaf pool (`leaf_dim³` cells per leaf, default 8³)
  behind an open-addressing hash table (60-bit packed leaf keys, xuvdb's
  layout) is preallocated once; every substep the rebuild rewrites the same
  buffers on device — no per-step allocation, graph-capture safe. Leaves
  exist only where particle stencils reach; empty space costs zero memory.
- **Overflow raises, never corrupts**: exceeding `max_leaves_per_env` or the
  hash capacity flags the env's errno (`register_errors`), and the simulator
  raises with a descriptive message — the policy upstream Steel adopted in
  0.3.0 (`REBUILD_VOXEL_CAPACITY_EXCEEDED`).
- The claiming thread zeroes its leaf at insert, so no whole-grid reset pass
  exists at all (compare genesis's dense reset / dirty-list reset).

## Scope (v3)

- **Differentiable end to end for every material** (see "Differentiability"
  below): the adjoints follow genesis's own split — autodiff for the
  material branches, a closed-form custom adjoint for the SVD
  (`func_backward_svd`), hand-written adjoints for the hash-table transfers.
- **Materials**: `elastic` (neo-Hookean and corotation), `liquid`
  (`viscous` flag; non-viscous zeroes mu), `sand` (Drucker-Prager with
  `friction_angle`, starts at `Jp = 0`), `snow` (yield clamp + hardening),
  `elasto_plastic` (von Mises return mapping or yield clamp) and `muscle`
  (an elastic base plus genesis's actuation stress
  `E * actu * F @ (m_dir x m_dir) @ F^T`, per-particle `actu` state and
  `muscle_direction`) — genesis's MPM material branches ported verbatim,
  including the SVD path (`genesis.utils.geom.qd_svd`).
- **No CPIC / rigid coupling**; the domain box is a velocity-clamping cube
  boundary (`boundary_restitution`, default 0, genesis semantics). See
  "Roadmap" for the CPIC port plan.

## Usage

```python
import genesis as gs
from plugins.solvers.sparse_mpm import install, SparseMPMOptions

gs.init(backend=gs.cpu)
scene = gs.Scene(sim_options=gs.options.SimOptions(dt=2e-4))

mpm = install(
    scene,
    SparseMPMOptions(
        dx=1 / 64,
        lower_bound=(0, 0, 0),
        upper_bound=(1, 1, 1),
        max_leaves_per_env=1024,   # leaf pool capacity (8^3 cells each)
    ),
)
mpm.add_block((0.4, 0.4, 0.3), (0.6, 0.6, 0.5), 0.02,
              material="elastic", E=3e5, nu=0.2, rho=1000.0)
# or explicit positions: mpm.add_particles(pos_array, spacing, ...)
scene.build()

for _ in range(100):
    scene.step()

pos = mpm.get_particles_pos()      # (n_particles, 3) or (n_envs, n_particles, 3)
counts = mpm.get_leaf_counts()     # active leaves per env
```

Muscle works like genesis's `MPM.Muscle`: the base elasticity comes from
`model` (`"neohooken"` / `"corotation"`), and the actuation stress
`E * actu * F @ (m_dir x m_dir) @ F^T` reads the per-particle actuation
state:

```python
mpm.add_block((0.4, 0.4, 0.3), (0.6, 0.6, 0.5), 0.02,
              material="muscle", model="corotation",
              E=1e6, nu=0.2, rho=1000.0,
              actuation=0.0, muscle_direction=(0.0, 0.0, 1.0))
...
mpm.set_particles_actu(np.full(n_particles, 0.8))   # (n,) or (n, n_envs)
```

## Memory model

Per env: `max_leaves_per_env × leaf_dim³ × 7 × 4 B` (mass + vel_in/vel_out
vec3) — e.g. 1024 leaves ≈ 14.7 MB/env, independent of the domain size. A
dense grid of 128³ cells costs 28 B/cell ≈ 58 MB/env and grows with the
domain; the sparse pool grows only with the *occupied* region. Size
`max_leaves_per_env` from the expected simultaneous footprint
(`get_leaf_counts()` reports actual usage) — undersizing raises, it does not
corrupt.

## Substep pipeline

1. `reset topology` — hash keys to -1, leaf counters to 0.
2. `mark leaves` — per particle, hash-insert the ≤8 leaves its 3³ stencil
   spans; the claiming thread zeroes its leaf (idempotent under races).
3. `P2G` — advect F, update the material (neo-Hookean / liquid), scatter
   momentum + mass with a last-leaf accessor cache.
4. `grid update` — active leaves only: momentum → velocity, gravity, cube
   boundary. Guard is `mass > 0`, **not** `mass > EPS`: an EPS guard leaves
   zero-velocity holes at the stencil fringe that the C→affine→momentum loop
   amplifies exponentially (measured ×3.7/substep).
5. `G2P` — gather velocity and affine field C, advect with the cube
   boundary, commit the next state; non-finite velocity flags errno.

## Differentiability (v3)

The solver is differentiable end to end (`SimOptions(requires_grad=True)`)
for **all materials**, muscle actuation included. The machinery follows
genesis's 1.4.7 protocol and its dense-MPM grad-path split:

- **State & checkpoints**: `data` yields pos/vel/C/F/Jp/actu as STATE (the
  simulator's boundary checkpoints save/restore them around the backward
  replay of each substep); `get_state()` returns torch tensors registered
  with the autograd bridge (`record_read`), so a loss on the queried state
  backpropagates through `torch.autograd.backward` (thermal's pattern:
  `scene.backward` would snapshot-restore and clear the adjoints).
- **Recorded-kernel discipline**: the topology kernels (reset / mark /
  work-offsets) are `@no_grad` — the LaunchRecorder re-runs them during the
  backward replay from the restored checkpoint, so every adjoint sees its
  own substep's hash. The differentiable substep splits P2G into:
  1. `compute_F_tmp` — `F_tmp = (I + dt·C) F`, reversed by autodiff
     (autodiffed kernels must loop at the top level, so the identity matrix
     is built inside the loop body);
  2. `svd` — `U, S, V = qd_svd(F_tmp)` for every particle when any material
     reads them (genesis's `is_svd_needed`), reversed by the closed-form
     `func_backward_svd` ported verbatim from genesis (autodiff has no SVD
     rule), consuming and clearing the U/S/V adjoints;
  3. `material` — the shared `_material_update` func (all branches,
     SVD-free and SVD alike), reversed by autodiff, producing the F_tmp /
     U / S / V / Jp / lam / mu / actu adjoints;
  4. `scatter` — the hash-table momentum/mass scatter, reversed by the
     hand-written `scatter_grad` (gather of the cell adjoints in the
     particle's own thread + the weight-derivative position adjoint; a
     second pass clears the shared vel_in/mass adjoints);
  then grid-update / gather / advect carry their hand-written adjoints and
  the commit copies reverse by autodiff, as before.
- **Double buffering**: the differentiable path splits G2P into
  gather -> advect -> commit so no recorded kernel reads and writes the
  same field in place (the non-grad path keeps the fused kernels).
- **errno**: bit 0 is reserved for the backward pass
  (`BackwardErrorCode.INVALID_GRAD_NAN`); the solver's own bits start above
  it.

**Acceptance**: central finite differences (f64, eps=1e-5) of
`sum(pos_final * W)` against the adjoints on 3-step rollouts with random
initial velocity — `test_gradients_match_finite_differences` (elastic:
pos/vel/lam), `test_gradients_match_finite_differences_svd_materials`
(corotation, liquid, sand, snow, viscous liquid, both elasto-plastics:
pos/vel) and `test_gradients_match_finite_differences_muscle` (both muscle
models: pos/actu). The gradchecks live in `tests_grad/` and the dense-MPM
parity tests in `tests_parity/` — separate whitelist directories, separate
processes: each scene pays the solver kernels' compilation memory again
(~85 MB RSS, not reclaimed on teardown), so the suites are split to stay
below the process memory ceiling (see `docs/troubleshooting.md`,
"quadrants 1.4.0 每场景内存累积").

**Known limitation (pos-gradient residual)**: all forward parity tests
(9/9 materials), the elastic gradcheck, and every `vel` / `C` / `F` /
`actu` FD probe pass. In the packed-scene SVD gradcheck, viscous liquid's
`pos` probe misses the 1e-3 tolerance (analytic -0.716000 vs FD -0.717248,
diff -1.25e-3; corotation shows a same-direction -5.9e-4 diff but passes),
and the muscle `pos` probe misses it (worst particle diff -1.9e-2 in the
packed scene; single-block 3-step diff -1.3e-2, 1-step diff -1.2e-3).
The muscle `actu` probe is exact (rel 2.6e-5). Forward trajectories of the
split (grad) and fused (FD) paths are bit-identical and the probes are
deterministic across processes, so this is a real adjoint discrepancy in
the position chain under stiff/anisotropic stress — not FD noise. The
strict probes are kept failing (not loosened) pending root-cause.

## Roadmap

- **Kernel architecture migration (unblocks long suites)**. The kernels are
  data-oriented methods, so every scene's solver instance pays their
  compilation memory again (~85 MB RSS, not reclaimed; genesis's module-level
  kernels with frozen-struct args share it across scenes). Migrating to
  genesis MPM's module-level + frozen-struct pattern (MPMState/MPMInfo)
  removes the per-scene cost; until then the test suites are split into
  small-process directories (see `docs/troubleshooting.md`).
- **CPIC / rigid coupling (v4, assessed, not started)**. Genesis's CPIC is a
  coupler-side subsystem, portable in principle — every input is reachable
  from a plugin (`self._sim.rigid_solver.collider.sdf.sdf_info`,
  `...collider.collider_config`, the rigid state/info) — but it is three
  pieces of work, not one:
  1. per-particle CPIC-normal tracking (`kernel_mpm_surface_to_particle`:
     per particle x coupling geom SDF normal, updated while the particle
     stays on the same side) plus the P2G separation check (a cell a geom
     separates from the particle gets no momentum);
  2. the grid-op collision (`func_rigid_geom_influence` SDF influence +
     `func_point_vel_after_two_way_collision_with_rigid_geom`: cells blend
     toward the link surface velocity) — in genesis this runs in the
     coupler's coupling phase, so a plugin port must pick its ordering
     relative to the rigid substep and document the splitting difference;
  3. the two-way reaction (`func_add_external_wrench` onto the rigid links,
     with the deterministic-sums variant) — the part with real correctness
     risk, and the reason this is a session of its own with a rigid+MPM
     validation scene.
  Genesis itself gates CPIC behind forward-only mode
  (`MPMSolver.build` raises for CPIC + requires_grad); a port would do the
  same. Until then, genesis's dense MPM remains the CPIC path.

## Notes

- genesis's `scene.build()` runs one warmup substep (kernel compilation), so
  the post-build state has already advanced one substep — account for it in
  analytic comparisons (the tests show how).
- The grid-update trip count is per-env active-proportional (Steel's
  per-environment row counts): a device-side prefix sum of the leaf counts
  bounds the flattened (work item, cell) loop at exactly
  `sum(leaf_count) x leaf_cells`, and the owning env of each work item is
  found by binary search over the offsets — a near-empty env costs zero
  grid-update iterations in a mixed batch.
