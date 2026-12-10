"""Build-time index-capacity guard: buffers past the 32-bit index space.

quadrants 1.4 computes dense-field offsets in 32 bits: a field past 2**31
elements draws only a QuadrantsWarning at allocation and then wraps offsets
inside kernels (verified on quadrants 1.4.0). ``build()`` must fail loudly
instead — the policy upstream Steel adopted in 0.3.0. The pure guard is
tested with synthetic shapes; the build-level test uses a resolution whose
allocation the guard pre-empts, so no large memory is ever committed.

Run with the sibling module (it owns the one ``gs.init`` of the process):
``pytest plugins/solvers/joule_heating/tests -q``
"""

# ruff: noqa: E402, I001
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest
import genesis as gs

from plugins.solvers.joule_heating import JouleHeatingOptions, install
from plugins.solvers.joule_heating.core.joule_heating_solver import (
    _INT32_INDEX_LIMIT,
    _check_index_capacity,
)

if not gs._initialized:
    gs.init(backend=gs.cpu)


def test_guard_passes_within_the_limit():
    """Shapes at or below 2**31 - 1 elements pass the guard."""
    _check_index_capacity({"the framed fields (V, Q, T)": (_INT32_INDEX_LIMIT,)})
    _check_index_capacity({"the framed fields (V, Q, T)": (2, 1024, 1024, 512)})


def test_guard_raises_past_the_limit():
    """Shapes past 2**31 - 1 elements raise a clear ValueError."""
    with pytest.raises(ValueError, match="32-bit index space"):
        _check_index_capacity(
            {"the framed fields (V, Q, T)": (_INT32_INDEX_LIMIT + 1,)}
        )
    with pytest.raises(ValueError, match="the current-density field"):
        _check_index_capacity({"the current-density field": (1024, 32768, 32770, 3)})


def test_build_raises_before_allocating_an_oversized_field():
    """2 frames x 50000 x 50000 x 2 envs = 1e10 elements >> 2**31; the guard
    must raise before the ~40 GB field (or its host initializer) is allocated.
    """
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(dt=0.01, substeps=1),
        show_viewer=False,
    )
    scene.add_entity(gs.morphs.Plane())
    install(
        scene,
        JouleHeatingOptions(
            resolution=(50000, 50000),
            dx=1.0,
            sigma=1.0,
            max_iter=10,
        ),
    )
    with pytest.raises(ValueError, match="32-bit index space"):
        scene.build(n_envs=2)
