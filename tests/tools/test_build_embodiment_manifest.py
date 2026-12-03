"""Tests for the embodiment manifest builder (tools/build_embodiment_manifest.py).

The manifest is the Menagerie-style certification index for the converted
embodiment library; these tests cover the tier policy, config summaries,
warnings, and the --check gate, offline, against synthetic fixtures plus the
real repository data.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.build_embodiment_manifest import (  # noqa: E402
    asset_tier,
    build_manifest,
    cosmetic_link,
    main,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
REAL_EMBODIMENTS_DIR = REPO_ROOT / "assets_genesis" / "embodiments"


def _write_report(root: Path, assets: list[dict]) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "conversion_report.json").write_text(
        json.dumps({"n_assets": len(assets), "assets": assets}),
        encoding="utf-8",
    )


def _record(name: str, **overrides: object) -> dict:
    record = {
        "urdf": f"{name}\\robot.urdf",
        "fixed_base": True,
        "n_joints": 7,
        "mimic_map": {},
        "missing_inertial": [],
        "missing_meshes": [],
        "load_ok": True,
        "error": None,
        "n_dofs": 7,
    }
    record.update(overrides)
    return record


def test_cosmetic_link_classification() -> None:
    """Camera/base/ee-marker links are cosmetic; actuated links are not."""
    assert cosmetic_link("camera")
    assert cosmetic_link("camera_mount")
    assert cosmetic_link("camera_base")
    assert cosmetic_link("base_link")
    assert cosmetic_link("ee_link")
    assert not cosmetic_link("panda_link1")
    assert not cosmetic_link("joint_1_motor")


def test_asset_tier_policy() -> None:
    """gold/silver/bronze/failed follow the documented quality bar."""
    assert asset_tier(_record("ok")) == "gold"
    assert (
        asset_tier(_record("silver", missing_inertial=["camera", "base_link"]))
        == "silver"
    )
    assert (
        asset_tier(_record("bronze", missing_inertial=["panda_link1", "camera"]))
        == "bronze"
    )
    assert asset_tier(_record("bad", load_ok=False)) == "failed"
    assert asset_tier(_record("nomesh", missing_meshes=["part0.stl"])) == "failed"


def test_build_manifest_groups_and_warns(tmp_path: Path) -> None:
    """Assets group by top directory; unconverted dirs and orphans warn."""
    _write_report(
        tmp_path,
        [
            _record("alpha", missing_inertial=["camera"]),
            _record("alpha", urdf="alpha\\alt\\robot.urdf"),
            _record("beta", load_ok=False),
        ],
    )
    (tmp_path / "alpha").mkdir()
    (tmp_path / "alpha" / "config.yml").write_text(
        "homestate: [[0, 0]]\ngripper_name: [{base: finger}]\n",
        encoding="utf-8",
    )
    (tmp_path / "beta").mkdir()
    (tmp_path / "unconverted").mkdir()

    manifest = build_manifest(tmp_path)
    totals = manifest["totals"]
    assert totals["embodiments"] == 3
    assert totals["assets"] == 3
    assert totals["silver"] == 1 and totals["gold"] == 1 and totals["failed"] == 1
    assert totals["unverified"] == 1

    by_name = {e["name"]: e for e in manifest["embodiments"]}
    assert by_name["alpha"]["tier"] == "silver"  # worst asset wins
    assert by_name["alpha"]["config"]["has_homestate"] is True
    assert by_name["alpha"]["config"]["has_gripper_wiring"] is True
    assert by_name["beta"]["tier"] == "failed"
    assert by_name["unconverted"]["tier"] == "unverified"
    assert by_name["unconverted"]["assets"] == []
    assert any("unconverted" in w for w in manifest["warnings"])


@pytest.mark.skipif(
    not REAL_EMBODIMENTS_DIR.is_dir(), reason="converted embodiments not present"
)
def test_real_library_manifest_is_current() -> None:
    """The committed manifest matches the real library (drift guard)."""
    manifest = build_manifest(REAL_EMBODIMENTS_DIR)
    totals = manifest["totals"]
    assert totals == {
        "embodiments": 5,
        "assets": 10,
        "gold": 6,
        "silver": 4,
        "bronze": 0,
        "failed": 0,
        "unverified": 0,
    }
    by_name = {e["name"]: e for e in manifest["embodiments"]}
    assert by_name["franka-panda"]["tier"] == "gold"  # inertials injected 2026-11-17
    assert by_name["piper"]["tier"] == "silver"  # root copy has camera gaps
    assert all(
        e["license"] == "MIT (RoboTwin upstream)" for e in manifest["embodiments"]
    )


@pytest.mark.skipif(
    not REAL_EMBODIMENTS_DIR.is_dir(), reason="converted embodiments not present"
)
@pytest.mark.parametrize("urdf", ["franka-panda\\panda.urdf"])
def test_gold_urdf_inertials_match_report(urdf: str) -> None:
    """Gold certification must be true on the URDF, not just the report."""
    import xml.etree.ElementTree as ET

    from tools.convert_assets import find_missing_inertial

    tree = ET.parse(REAL_EMBODIMENTS_DIR / urdf)
    assert find_missing_inertial(tree) == []


def test_check_gate_fails_on_failed_assets(tmp_path: Path) -> None:
    """--check exits 1 when any asset is tier 'failed', 0 otherwise."""
    _write_report(tmp_path, [_record("ok")])
    (tmp_path / "ok").mkdir()
    out = tmp_path / "manifest.json"
    rc_ok = main(["--embodiments-dir", str(tmp_path), "--out", str(out), "--check"])
    assert rc_ok == 0

    _write_report(tmp_path, [_record("bad", load_ok=False)])
    (tmp_path / "bad").mkdir()
    rc_bad = main(["--embodiments-dir", str(tmp_path), "--out", str(out), "--check"])
    assert rc_bad == 1
