"""L1 build gate: every certified embodiment must build and step in Genesis.

The Menagerie-grade counterpart to ``--check`` (tools/build_embodiment_manifest.py):
the manifest certifies from conversion *records*; this gate proves the claim on
the real engine — one Genesis session (``gs.init`` is once-per-process), one
fresh scene per certified URDF, build + two steps, and a dof-count cross-check
against the manifest record.

Certified = manifest tier gold or silver. Bronze/failed/unverified assets are
excluded by construction. The asset list is read from the manifest, so the gate
automatically widens as tiers improve.

Slow (CPU physics builds); skipped when the converted embodiment library is
not present (assets_genesis is not version-controlled).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

REPO_ROOT = Path(__file__).resolve().parents[2]
EMBODIMENTS_DIR = REPO_ROOT / "assets_genesis" / "embodiments"
MANIFEST_PATH = EMBODIMENTS_DIR / "manifest.json"

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(not EMBODIMENTS_DIR.is_dir(), reason="embodiments not present"),
]


def _certified_assets() -> list[tuple[str, dict]]:
    """(label, asset record) for every gold/silver URDF in the manifest."""
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    out = []
    for entry in manifest["embodiments"]:
        for asset in entry["assets"]:
            if asset["tier"] in ("gold", "silver"):
                out.append((f"{entry['name']}:{asset['urdf']}", asset))
    return out


def test_certified_embodiments_build_and_step() -> None:
    """Build each certified URDF in a real headless-CPU Genesis scene."""
    pytest.importorskip("genesis")
    from cloud_robotics_sim.backends.genesis_backend import GenesisBackend

    assets = _certified_assets()
    assert assets, "manifest lists no certified (gold/silver) assets"

    backend = GenesisBackend()
    backend.initialize(headless=True, device="cpu")

    for label, asset in assets:
        urdf = EMBODIMENTS_DIR / Path(*asset["urdf"].replace("\\", "/").split("/"))
        assert urdf.is_file(), f"{label}: URDF missing at {urdf}"
        scene = None
        try:
            scene = backend.create_scene(dt=0.01, substeps=1, headless=True)
            robot = backend.load_urdf(
                str(urdf), pos=(0.0, 0.0, 0.0), fixed=bool(asset["fixed_base"])
            )
            scene.add_articulation(robot)
            scene.build()
            assert robot.n_dofs == asset["n_dofs"], (
                f"{label}: built {robot.n_dofs} dofs, manifest records "
                f"{asset['n_dofs']}"
            )
            scene.step()
            scene.step()
        except Exception as exc:  # pragma: no cover - failure path is the report
            pytest.fail(f"{label}: build/step failed: {exc}")
        finally:
            # Each held scene keeps a pyglet/rasterizer context alive; in a
            # shared pytest process the accumulation crashes later Genesis
            # tests (seen: 0xc000001d in pyglet win32 _create). Destroy.
            if scene is not None:
                scene.destroy()
