"""Guards for the world-authoring contract package: light imports, no dynamic code.

These checks keep the package usable without Genesis, a GPU or a network, as
the plan requires for the per-PR CI tests of later stages.
"""

from __future__ import annotations

import ast
import pathlib
import subprocess
import sys

import pytest

PACKAGE = (
    pathlib.Path(__file__).resolve().parents[2]
    / "src"
    / "cloud_robotics_sim"
    / "world_authoring"
)
CONTRACT_MODULES = [
    "errors",
    "expr",
    "transforms",
    "schema",
    "ast",
    "geometry",
    "collision",
    "physics_props",
    "urdf_io",
    "__init__",
]
#: Modules allowed to start a child process. Everything else in the package
#: stays free of process and network imports.
PROCESS_MODULES = ["isolation"]

HEAVY_MODULES = {
    "genesis",
    "torch",
    "trimesh",
    "coacd",
    "zstandard",
    "pyglet",
    "quadrants",
    "taichi",
    "cv2",
    "scipy",
    "shapely",
    "yaml",
    "redis",
    "mcp",
}
NETWORK_OR_PROCESS_MODULES = {
    "socket",
    "urllib",
    "requests",
    "http",
    "ftplib",
    "smtplib",
    "subprocess",
    "ctypes",
    "multiprocessing",
}
DYNAMIC_CODE_FUNCTIONS = {"eval", "exec", "compile", "__import__"}


def _module_tree(name: str) -> ast.Module:
    """Parse the source of one contract module."""
    return ast.parse((PACKAGE / f"{name}.py").read_text(encoding="utf-8"))


def _roots(statements: list[ast.stmt]) -> set[str]:
    """Return the top-level name of every module imported by ``statements``."""
    roots: set[str] = set()
    for node in statements:
        if isinstance(node, ast.Import):
            roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            roots.add(node.module.split(".")[0])
    return roots


def _imported_roots(tree: ast.Module) -> set[str]:
    """Return the top-level name of every module imported anywhere in ``tree``."""
    return _roots(
        [
            node
            for node in ast.walk(tree)
            if isinstance(node, (ast.Import, ast.ImportFrom))
        ]
    )


@pytest.mark.parametrize("name", CONTRACT_MODULES)
def test_no_contract_module_imports_a_heavy_module_at_import_time(name):
    """A heavy library may only be imported inside the function that uses it."""
    imported = _roots(_module_tree(name).body)
    assert not imported & HEAVY_MODULES, sorted(imported & HEAVY_MODULES)


@pytest.mark.parametrize("name", CONTRACT_MODULES)
def test_no_contract_module_imports_a_process_or_network_module(name):
    """Contract modules never start processes or open connections, anywhere."""
    imported = _imported_roots(_module_tree(name))
    assert not imported & NETWORK_OR_PROCESS_MODULES, sorted(
        imported & NETWORK_OR_PROCESS_MODULES
    )


@pytest.mark.parametrize("name", PROCESS_MODULES)
def test_process_helpers_import_nothing_heavy(name):
    """The process helpers stay as light as the contract modules."""
    imported = _imported_roots(_module_tree(name))
    assert not imported & HEAVY_MODULES, sorted(imported & HEAVY_MODULES)
    assert not imported & NETWORK_OR_PROCESS_MODULES - {"subprocess"}, sorted(
        imported & NETWORK_OR_PROCESS_MODULES
    )


@pytest.mark.parametrize("name", CONTRACT_MODULES + PROCESS_MODULES)
def test_no_module_calls_a_dynamic_code_function(name):
    """Never call ``eval``, ``exec``, ``compile`` or ``__import__``."""
    tree = _module_tree(name)
    called = {
        node.func.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    assert not called & DYNAMIC_CODE_FUNCTIONS, sorted(called & DYNAMIC_CODE_FUNCTIONS)


def test_importing_the_package_loads_no_heavy_module():
    """Add no heavy module to the interpreter when the package is imported.

    The parent package ``cloud_robotics_sim`` eagerly imports the core, so the
    check is relative: importing ``world_authoring`` must not add anything
    beyond its own modules and pydantic internals. The child ends with
    ``os._exit`` so that the Genesis/pyglet atexit teardown of the parent
    package cannot turn a clean run into a crash at interpreter shutdown.
    """
    code = "\n".join(
        [
            "import os",
            "import sys",
            "import cloud_robotics_sim",
            "before = set(sys.modules)",
            "import cloud_robotics_sim.world_authoring",
            "added = set(sys.modules) - before",
            "heavy = {'genesis', 'torch', 'trimesh', 'pyglet', 'quadrants', 'taichi', 'coacd', 'zstandard'}",
            "leaked = sorted(name for name in added if name.split('.')[0] in heavy)",
            "assert not leaked, leaked",
            "assert any(name.startswith('cloud_robotics_sim.world_authoring') for name in added)",
            "print('WORLD_AUTHORING_IMPORT_OK')",
            "sys.stdout.flush()",
            "os._exit(0)",
        ]
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
        timeout=600,
    )
    assert result.returncode == 0, result.stderr[-2000:]
    assert "WORLD_AUTHORING_IMPORT_OK" in result.stdout
