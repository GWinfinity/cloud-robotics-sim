"""Windows shims for AutoBio's Linux-only native pieces (export-time only).

AutoBio ships two compiled/Linux-only dependencies that its nine EFE families
import at module load:

* ``meshplane`` — a Rust(?) extension implementing the quasi-static liquid
  surface (used by ``mani_pipette`` and ``mani_vortex_mixer``).  The liquid
  state lives entirely in Python-land (``ContainerSystem`` logs it to
  ``liquid.pkl``); it is *not* part of the MuJoCo ``qpos``/``qvel`` frozen
  state, so this pure-Python stand-in only needs to keep ``reset()`` running
  long enough to export the world.  Numerics are approximate (linear volume
  interpolation + projected boundary rectangle), which is fine for export and
  useless for grading — the pipette verdict stays upstream-only.
* ``toppra`` — trajectory re-parameterisation, pulled in by ``topp.py`` for
  the scripted experts (which EFE strips anyway).  Import-time only here; the
  classes raise if an expert path actually executes.

Both live on ``PYTHONPATH`` ahead of the AutoBio checkout for the exporter
(``tools/autobio_worlds.py``) and nowhere else.
"""

from __future__ import annotations

import numpy as np


class Mesh:
    """Interior container mesh (vertices/faces + opening boundary indices)."""

    def __init__(self, vertices, faces, boundary_indices=None):
        self.vertices = np.asarray(vertices, dtype=np.float64)
        self.faces = np.asarray(faces, dtype=np.uint64).reshape(-1, 3)
        self.boundary_indices = (
            np.asarray(boundary_indices, dtype=np.uint64).ravel()
            if boundary_indices is not None
            else np.arange(len(self.vertices), dtype=np.uint64)
        )
        try:
            import trimesh

            self._tm = trimesh.Trimesh(
                vertices=self.vertices, faces=self.faces, process=False
            )
            self.volume = float(abs(self._tm.volume))
        except Exception:
            self._tm = None
            self.volume = self._bbox_volume()

    def _bbox_volume(self) -> float:
        lo = self.vertices.min(axis=0)
        hi = self.vertices.max(axis=0)
        return float(np.prod(np.maximum(hi - lo, 1e-9)))


class _PlaneResult:
    def __init__(self, center, frame, half_width, half_height):
        self.center = center
        self.frame = frame
        self.half_width = half_width
        self.half_height = half_height


class MeshPlane:
    """Approximate height-field under a plane with the container's interior."""

    def __init__(self, mesh: Mesh):
        self.mesh = mesh
        self.normal = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    def set_plane_normal(self, x, y, z):
        n = np.array([x, y, z], dtype=np.float64)
        norm = np.linalg.norm(n)
        if norm < 1e-12:
            n = np.array([0.0, 0.0, 1.0])
        else:
            n /= norm
        # keep the plane orientation continuous (flip into the previous half)
        if float(np.dot(n, self.normal)) < 0:
            n = -n
        self.normal = n

    def _distances(self) -> np.ndarray:
        return self.mesh.vertices @ self.normal

    def get_plane_distance_range(self):
        d = self._distances()
        lo = float(d.min())
        high = float(d.max())
        soft_high = high - 0.05 * max(high - lo, 1e-9)
        return lo, high, soft_high

    def _volume_below(self, distance: float) -> float:
        """Crude fill fraction: clip vertices below the plane, scale bbox vol."""
        d = self._distances()
        lo, high, _ = self.get_plane_distance_range()
        span = max(high - lo, 1e-9)
        frac = float(np.clip((distance - lo) / span, 0.0, 1.0))
        return self.mesh.volume * frac

    def solve_plane_distance(self, volume: float, initial_guess: float) -> float:
        lo, high, _ = self.get_plane_distance_range()
        target = float(np.clip(volume, 0.0, self.mesh.volume))
        for _ in range(40):
            mid = 0.5 * (lo + high)
            if self._volume_below(mid) < target:
                lo = mid
            else:
                high = mid
        return 0.5 * (lo + high)

    def calculate_plane(self, distance: float):
        d = self._distances()
        inside = self.mesh.vertices[d <= distance]
        if len(inside) == 0:
            inside = self.mesh.vertices
        center = inside.mean(axis=0)
        # local frame: normal + two in-plane axes from the boundary spread
        n = self.normal
        helper = np.array([0.0, 0.0, 1.0])
        if abs(float(np.dot(helper, n))) > 0.9:
            helper = np.array([1.0, 0.0, 0.0])
        u = np.cross(n, helper)
        u /= np.linalg.norm(u)
        v = np.cross(n, u)
        frame = np.column_stack([u, v, n])
        proj = inside @ frame
        half_width = float(max(np.ptp(proj[:, 0]), 1e-4) * 0.5)
        half_height = float(max(np.ptp(proj[:, 1]), 1e-4) * 0.5)
        return _PlaneResult(center, frame, half_width, half_height)


class SurfaceDynamics:
    """First-order tilt dynamics stand-in (state kept for API parity only)."""

    def __init__(self, normal, dt, lambda_phi=0.03, lambda_theta=0.03):
        self.normal = np.asarray(normal, dtype=np.float64)
        self.dt = float(dt)
        self.lambda_phi = float(lambda_phi)
        self.lambda_theta = float(lambda_theta)
        self.state = np.zeros(4, dtype=np.float64)

    def dynamics(self, y):
        return np.zeros_like(y)

    def step(self, acceleration, length):
        a = np.asarray(acceleration, dtype=np.float64)
        norm = np.linalg.norm(a)
        if norm < 1e-12:
            return
        target = a / norm
        alpha = min(1.0, 50.0 * self.dt)
        self.normal = (1 - alpha) * self.normal + alpha * target
        self.normal /= np.linalg.norm(self.normal)
