"""SparseMPMSolver plugin: MLS-MPM on a sparse voxel grid.

The background grid is a per-env fixed-capacity leaf pool behind an
open-addressing hash table, rebuilt on device every substep from the
particle stencils — leaves exist only where particles reach, and overflow
raises through the errno protocol instead of corrupting memory.

Example:
-------
>>> import genesis as gs
>>> from plugins.solvers.sparse_mpm import install, SparseMPMOptions
>>>
>>> gs.init(backend=gs.cpu)
>>> scene = gs.Scene(sim_options=gs.options.SimOptions(dt=2e-4))
>>> mpm = install(scene, SparseMPMOptions(dx=1 / 64, upper_bound=(1, 1, 1)))
>>> mpm.add_block((0.4, 0.4, 0.3), (0.6, 0.6, 0.5), 0.02, material="elastic")
>>> scene.build()
>>> for _ in range(100):
...     scene.step()
>>> pos = mpm.get_particles_pos()
"""

__version__ = "0.1.0"
__source__ = "genesis-cloud-sim"
__author__ = "Genesis Cloud Sim Team"

from typing import TYPE_CHECKING

from .core.options import SparseMPMOptions
from .core.sparse_mpm_solver import SparseMPMSolver

if TYPE_CHECKING:
    from genesis.engine.scene import Scene

__all__ = ["SparseMPMOptions", "SparseMPMSolver", "install"]


def install(scene: "Scene", options: SparseMPMOptions | None = None) -> SparseMPMSolver:
    """Inject a ``SparseMPMSolver`` into ``scene`` before ``scene.build()``.

    Parameters
    ----------
    scene : gs.Scene
        The Genesis scene to augment.
    options : SparseMPMOptions | None
        Solver options. ``dt`` defaults to the scene's sub-step size and
        ``gravity`` to the scene's ``SimOptions.gravity``.

    Returns:
    -------
    SparseMPMSolver
        The injected solver, also available as ``scene.sim.sparse_mpm_solver``.
    """
    options = options or SparseMPMOptions()
    if options.dt is None:
        options = SparseMPMOptions(**{**options.__dict__, "dt": scene._sim.dt})

    solver = SparseMPMSolver(scene, scene.sim, options)
    scene.sim.sparse_mpm_solver = solver
    scene.sim._solvers.append(solver)
    return solver


# Auto-register with the project plugin manager if it is available.
try:
    from cloud_robotics_sim.core.plugin_manager import get_plugin_manager

    _pm = get_plugin_manager()
except Exception:
    pass
