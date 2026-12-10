# JouleHeatingSolver

Grid-based Joule-heating (electro-thermal) solver plugin for `genesis-world 1.4.6`.

The solver solves the quasi-static electric field

```
∇ · (σ ∇V) = 0
```

on a regular Cartesian grid using Jacobi iteration, then computes the
volumetric heat source

```
Q = σ |∇V|² = |J|² / σ
```

where `J = -σ ∇V` is the current density. The heat source can either drive a
small internal transient thermal solve or be injected into the existing
`ThermalSolver` for full thermal diffusion.

## Features

- 2D and 3D regular Cartesian grids.
- Per-cell electrical conductivity `σ(x)`.
- Dirichlet voltage boundary conditions on any domain face.
- Zero-Neumann (insulated) boundaries where no Dirichlet value is set.
- Optional coupling to `plugins.solvers.thermal.ThermalSolver`.
- Batched environments (`scene.build(n_envs=...)`).
- Differentiable electric-potential solve when `scene.requires_grad=True`.
- Differentiable conductivity, Dirichlet boundary voltages, and scalar material
  properties (`rho`, `cp`, `k`) when `scene.requires_grad=True`.
- Fused forward kernels for the Jacobi electric solve and J/Q computation,
  reducing Python dispatch overhead on long rollouts.

## Dynamic routing

`JouleHeatingOptions(dynamic_routing=True)` enables Steel-style per-env
routing of the fused Jacobi solve (design reference:
https://skild.ai/blogs/steel; mechanism validated in
`outputs/steel_qd/REPORT.md`). Each environment carries a route flag that is
re-decided every substep:

- an environment whose max |ΔV| across the last solve is below `tol`, and
  whose inputs did not change, **skips the whole solve** — copy-in, every
  sweep, and copy-back are guarded off, so its field carries over
  bit-exactly (the simulator's frame roll leaves the frozen env's frame-1
  slot holding exactly the rolled-forward value);
- the voltage/conductivity/state setters mark every environment dirty, so
  the next substep solves again and seamless continuation resumes from the
  frozen state.

The per-env flags are introspectable via `solver.get_route()` (1 = solved,
0 = frozen). Routing is automatically disabled in differentiable scenes (the
recorded fixed-iteration tape must match the forward exactly) and with
`solver_type="direct"`. The J/Q and internal heat-step kernels stay
unguarded: a frozen env's `V` is unchanged, so they recompute identical
outputs, and the temperature field keeps diffusing as before.

When does it pay off (measured on CPU): the skip only happens once the
Jacobi iterate actually converged below `tol`, and Jacobi needs O(N^2)
sweeps (per-sweep error shrink ~`1 - (pi/N)^2`), so at large `resolution`
with a small `max_iter` the envs never freeze and routing costs ~5-10%
guard/bookkeeping overhead instead. With the solve converged (e.g.
resolution 32, `max_iter=2000`, `tol=1e-4`), the solver's own substep is
~7.7x faster; the end-to-end `scene.step()` gain is that ratio times the
fraction of the step the electric solve actually takes. Use a `tol` at the
truncation-error scale (1e-4, not 1e-7) and a `max_iter` that lets the
iterate reach it.

## Large-batch index capacity

quadrants 1.4 computes dense-field offsets in 32 bits: a buffer past 2**31
elements draws only a warning at allocation and then wraps offsets inside
kernels (segfault or silent corruption; verified on quadrants 1.4.0).
`build()` therefore validates every per-env buffer (the framed V/Q/T fields,
the batched grid fields, the vec3 current-density field, the routing
partials) and raises `ValueError` before allocating anything that would
exceed the 32-bit index space — the same policy upstream Steel adopted in
0.3.0 ("raises a ValueError where a 32-bit buffer would overflow",
skild-ai/newton#47). Flattened `ndrange` trip counts past 2**31 already
raise a `QuadrantsTypeError` at kernel compile. 64-bit field indexing is not
supported by quadrants yet, so shard oversized batches across processes
instead.

## Installation

Install before `scene.build()`:

```python
import genesis as gs
from plugins.solvers.joule_heating import install, JouleHeatingOptions

scene = gs.Scene(sim_options=gs.options.SimOptions(dt=0.01, substeps=1))

joule = install(
    scene,
    JouleHeatingOptions(
        resolution=(64, 16),
        dx=0.01,
        sigma=5.8e7,   # copper-like
        rho=8960.0,
        cp=385.0,
        k=400.0,
        max_iter=1000,
        tol=1e-6,
    ),
)

scene.build()
```

## Basic usage

```python
# Apply 1 V on the left face and ground the right face.
joule.set_voltage_boundary("x_min", 1.0)
joule.set_voltage_boundary("x_max", 0.0)

# Optionally override the conductivity field.
import numpy as np
sigma = np.full((64, 16), 1.0e6, dtype=float)
joule.set_conductivity(sigma)

scene.step()

voltage = joule.get_voltage()       # [V]
current = joule.get_current_density()  # [A/m²]
source = joule.get_heat_source()    # [W/m³]
```

## Coupling with ThermalSolver

To inject the Joule heat source into `ThermalSolver`, set
`couple_to_thermal=True` and install the thermal solver **before** the Joule
solver:

```python
from plugins.solvers.thermal import install as install_thermal
from plugins.solvers.thermal import ThermalOptions

thermal = install_thermal(
    scene,
    ThermalOptions(
        resolution=(64, 16),
        dx=0.01,
        alpha=1e-4,
        boundary_mode="neumann",
        initial_temperature=300.0,
    ),
)

joule = install(
    scene,
    JouleHeatingOptions(
        resolution=(64, 16),
        dx=0.01,
        sigma=5.8e7,
        rho=8960.0,
        cp=385.0,
        k=400.0,
        couple_to_thermal=True,
    ),
)

scene.build()

joule.set_voltage_boundary("x_min", 10.0)
joule.set_voltage_boundary("x_max", 0.0)

for _ in range(100):
    scene.step()

print(thermal.get_temperature().max())
```

The Joule solver adds `Q * dt / (rho * cp)` to the thermal solver's next
frame. Because the simulator runs solvers in install order, installing the
thermal solver first and the Joule solver second guarantees that the heat
source is applied after the diffusion step and then checkpointed forward.

## Motor catalog integration

The project includes a robot motor catalog in
``src/cloud_robotics_sim/data/robot_motors.yaml``. You can query it from Python
to seed Joule-heating or thermal simulations:

```python
from cloud_robotics_sim.utils.motor_catalog import (
    get_motor,
    estimate_joule_power,
    estimate_resistance_from_motor,
    get_thermal_defaults,
)

motor = get_motor("hip/knee_large")
print(motor["voltage_v"], motor["current_a"], motor["power_w"])

# Estimate resistive heating at 80 A with a 0.05 Ω winding.
P_heat = estimate_joule_power(80.0, 0.05)  # 320 W

# Rough resistance estimate from catalog bounds.
R_est = estimate_resistance_from_motor("hip/knee_large")

# Default thermal properties for copper/steel/insulation.
thermal = get_thermal_defaults()
sigma_copper = thermal["copper"]["conductivity_s_per_m"]
```

## API

### `JouleHeatingOptions`

| Parameter | Default | Description |
|-----------|---------|-------------|
| `dt` | `None` | Solver time step; defaults to `scene.sim_options.dt`. |
| `dim` | `2` | Spatial dimension (2 or 3). |
| `resolution` | `(64, 64)` | Grid resolution. |
| `dx` | `0.01` | Grid spacing [m]. |
| `sigma` | `5.8e7` | Electrical conductivity [S/m]. |
| `rho` | `8960.0` | Mass density [kg/m³]. |
| `cp` | `385.0` | Specific heat capacity [J/(kg·K)]. |
| `k` | `400.0` | Thermal conductivity [W/(m·K)]. |
| `initial_temperature` | `300.0` | Initial temperature for internal thermal solve [K]. |
| `voltage_boundary_value` | `0.0` | Default voltage used to initialize the field. |
| `max_iter` | `1000` | Jacobi iterations per substep. |
| `tol` | `1e-6` | Unused in v1 (fixed-iteration solve). |
| `couple_to_thermal` | `False` | Inject `Q` into `scene.sim.thermal_solver`. |

### `JouleHeatingSolver`

- `set_voltage_boundary(name, value)` — set Dirichlet voltage on a face.
  `name` is one of `x_min`, `x_max`, `y_min`, `y_max`, `z_min`, `z_max`.
- `set_conductivity(sigma)` — set the per-cell conductivity field.
- `set_rho(rho)` / `get_rho()` — set/get mass density [kg/m³].
- `set_cp(cp)` / `get_cp()` — set/get specific heat capacity [J/(kg·K)].
- `set_k(k)` / `get_k()` — set/get thermal conductivity [W/(m·K)].
- `set_voltage(voltage)` / `get_voltage()` — set/get the potential field [V].
- `get_current_density()` — get `J` [A/m²].
- `get_heat_source()` — get `Q` [W/m³].
- `set_temperature(temperature)` / `get_temperature()` — internal thermal
  field [K] (only when `couple_to_thermal=False`).

## Autodiff

When the scene is built with `requires_grad=True`, the solver tracks gradients
through the fixed-iteration Jacobi solve to:

- the per-cell conductivity field (`solver._sigma`),
- the Dirichlet boundary-voltage field (`solver._boundary_voltage_field`),
- the scalar material-property fields (`solver._rho_field`, `solver._cp_field`,
  `solver._k_field`),
- the internal temperature field (`solver._T`), and
- the coupled `ThermalSolver` temperature field when
  `couple_to_thermal=True`.

## Performance

For long rollouts the solver fuses the Jacobi voltage solve into one kernel
launch per substep (copy → iterate → copy back) and fuses the current-density
and heat-source computations into another single launch. The per-iteration
kernels are still used during the backward pass so gradients remain unchanged.

Example CPU throughput on an Intel i7-9750H with a 64×32 grid and 10 substeps:

| `max_iter` | before fusion | after fusion |
|------------|---------------|--------------|
| 10         | ~0.029 s/step | ~0.021 s/step |
| 50         | ~0.083 s/step | ~0.028 s/step |
| 100        | ~0.128 s/step | ~0.036 s/step |
| 200        | ~0.236 s/step | ~0.050 s/step |

Run ``scripts/benchmark_joule_solver.py`` to reproduce on your machine.

## Limitations

- The electric solve uses a fixed number of Jacobi iterations (`max_iter`).
  Convergence is not checked online; choose `max_iter` large enough for your
  grid.
- Dirichlet voltage boundaries are supported; current (Neumann) boundaries
  are not.
- Gradients w.r.t. scalar material properties (`rho`, `cp`, `k`) flow through
  both the internal thermal step and the `couple_to_thermal` injection kernels.
- The internal thermal solve uses simple explicit FTCS with insulated
  boundaries. For production thermal diffusion, use `couple_to_thermal=True`
  with `ThermalSolver`.
