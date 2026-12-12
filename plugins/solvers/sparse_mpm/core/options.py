"""Configuration options for the SparseMPMSolver plugin."""

from __future__ import annotations


def _next_pow2(n: int) -> int:
    """Smallest power of two >= n."""
    p = 1
    while p < n:
        p *= 2
    return p


class SparseMPMOptions:
    """Options for the sparse-grid MPM solver.

    Parameters
    ----------
    dt : float
        Time step used by the solver. Defaults to ``None``, in which case it is
        set to the simulator's sub-step size at install time.
    dx : float
        Background grid cell size in metres. Particles transfer to/from the
        cells of their quadratic B-spline stencil (3 cells per axis).
    lower_bound, upper_bound : tuple[float, float, float]
        Axis-aligned domain box. Particles bounce off its walls (with
        ``boundary_restitution``) and the grid update clamps cell velocities
        there. The sparse grid itself is unbounded; the box is purely a
        boundary condition.
    boundary_restitution : float
        Wall restitution of the domain box. 0 (default) zeroes the velocity
        component pressing against a wall, matching genesis's MPM boundary.
    leaf_log2 : int
        Log2 of the leaf edge in cells: a leaf holds ``2**leaf_log2`` cells
        per axis (default 3 -> 8^3 = 512 cells).
    max_leaves_per_env : int
        Fixed capacity of the per-env leaf pool. The per-substep topology
        rebuild allocates leaves only where particle stencils reach; exceeding
        the capacity flags the env's errno (``LEAF_CAPACITY_EXCEEDED``) instead
        of corrupting memory — the policy upstream Steel adopted for its
        fixed-capacity NanoVDB rebuild (``REBUILD_VOXEL_CAPACITY_EXCEEDED``).
    hash_capacity : int | None
        Per-env open-addressing hash table size (power of two). Defaults to
        ``2 * max_leaves_per_env`` rounded up to a power of two (load <= 0.5).
    gravity : tuple[float, float, float] | None
        Gravity vector. Defaults to ``None``, in which case the scene's
        ``SimOptions.gravity`` is used at build time.
    """

    # NOTE: deliberately a plain class, not a dataclass — quadrants 1.5.0
    # flattens dataclass attributes of @qd.data_oriented instances into
    # kernel scalar arguments; tuple/Optional fields are valid config but
    # cannot be cooked to a kernel scalar dtype.
    def __init__(
        self,
        dt: float | None = None,
        dx: float = 1.0 / 64.0,
        lower_bound: tuple[float, float, float] = (0.0, 0.0, 0.0),
        upper_bound: tuple[float, float, float] = (1.0, 1.0, 1.0),
        boundary_restitution: float = 0.0,
        leaf_log2: int = 3,
        max_leaves_per_env: int = 1024,
        hash_capacity: int | None = None,
        gravity: tuple[float, float, float] | None = None,
    ) -> None:
        self.dt = dt
        self.dx = dx
        self.lower_bound = lower_bound
        self.upper_bound = upper_bound
        self.boundary_restitution = boundary_restitution
        self.leaf_log2 = leaf_log2
        self.max_leaves_per_env = max_leaves_per_env
        self.hash_capacity = hash_capacity
        self.gravity = gravity
        self._validate()

    def _validate(self) -> None:
        """Validate options and derive the hash capacity."""
        if self.dx <= 0:
            raise ValueError(f"dx must be positive, got {self.dx}")
        for lo, hi in zip(self.lower_bound, self.upper_bound, strict=True):
            if not lo < hi:
                raise ValueError(
                    f"lower_bound must be below upper_bound, got {self.lower_bound} / {self.upper_bound}"
                )
        if self.boundary_restitution < 0:
            raise ValueError(
                f"boundary_restitution must be non-negative, got {self.boundary_restitution}"
            )
        if self.leaf_log2 not in (2, 3, 4):
            raise ValueError(f"leaf_log2 must be 2, 3 or 4, got {self.leaf_log2}")
        if self.max_leaves_per_env <= 0:
            raise ValueError(
                f"max_leaves_per_env must be positive, got {self.max_leaves_per_env}"
            )
        if self.hash_capacity is None:
            self.hash_capacity = _next_pow2(2 * self.max_leaves_per_env)
        if self.hash_capacity <= 0 or self.hash_capacity & (self.hash_capacity - 1):
            raise ValueError(
                f"hash_capacity must be a positive power of two, got {self.hash_capacity}"
            )
        if self.hash_capacity < self.max_leaves_per_env:
            raise ValueError(
                f"hash_capacity {self.hash_capacity} must hold max_leaves_per_env "
                f"{self.max_leaves_per_env} keys"
            )

    @property
    def leaf_dim(self) -> int:
        """Cells per leaf edge."""
        return 1 << self.leaf_log2

    @property
    def leaf_cells(self) -> int:
        """Cells per leaf."""
        return self.leaf_dim**3
