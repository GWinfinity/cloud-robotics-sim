"""Shared test environment for the solver plugin tests.

These tests assert physics (fields, energies, gradients), never pixels, but
every ``gs.Scene`` builds a rasterizer, which creates a real pyglet window
at ``scene.build()`` time. On Windows, churning many such windows through
one process eventually crashes pyglet's win32 window code natively — either
mid-run at creation (``0xc000001d`` in ``CreateWindowExW``, observed once
the per-test destroy fixture let contexts recycle faster) or at
interpreter-exit garbage collection (access violation in the window close,
after pyglet's module state is half torn down). Both modes appeared under
genesis-world 1.5.1 and are gone on 1.5.0 with identical test code.

Stubbing ``pyrender.OffscreenRenderer`` removes the GL-context churn at the
root: no window is ever created, scene teardown has nothing native to race,
and the suites get faster as a side effect. Any test that actually tries to
render fails loudly in ``render()`` instead of silently drawing into a stub.
"""

from __future__ import annotations

import genesis.ext.pyrender as _pyrender


class _NoGLOffscreenRenderer:
    """Drop-in stand-in for pyrender.OffscreenRenderer that never touches OpenGL."""

    is_software = True

    def __init__(self, seg_node_map=None):
        pass

    def make_current(self):
        pass

    def make_uncurrent(self):
        pass

    def save_current_context(self):
        return False

    def delete(self):
        pass

    def render(self, *args, **kwargs):
        raise RuntimeError(
            "Rendering is stubbed out in the solver plugin tests "
            "(see plugins/solvers/conftest.py)"
        )


_pyrender.OffscreenRenderer = _NoGLOffscreenRenderer
