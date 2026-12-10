"""Core of the sparse-grid MPM solver plugin."""

from .options import SparseMPMOptions
from .sparse_mpm_solver import SparseMPMSolver

__all__ = ["SparseMPMOptions", "SparseMPMSolver"]
