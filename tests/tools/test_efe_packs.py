"""Offline tests for the EFE asset pack layer (tools/efe_packs.py).

Roundtrip, tamper detection, traversal rejection, idempotent fetch against a
file:// remote, COS signature shape, and suite-mapping coverage.  No test
touches the network beyond local file:// URLs or real credentials.
"""

from __future__ import annotations

import io
import json
import sys
import tarfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools import efe_packs  # noqa: E402


@pytest.fixture()
def demo_unit(tmp_path, monkeypatch):
    """A tiny asset unit registered under a test-only name."""
    monkeypatch.setitem(efe_packs._UNITS_TAR, "demo-unit", "efe_demo")
    root = tmp_path / "root"
    unit = root / "assets" / "demo-unit"
    (unit / "worlds").mkdir(parents=True)
    (unit / "worlds" / "a.xml").write_text("<mujoco/>", encoding="utf-8")
    (unit / "worlds" / "b.npy").write_bytes(b"\x00\x01\x02\x03" * 64)
    (unit / "meshes").mkdir()
    (unit / "meshes" / "c.bin").write_bytes(bytes(range(256)))
    return root


def _pack(root: Path, stage: Path) -> dict:
    return efe_packs.pack_unit(root, "demo-unit", stage=stage)


def test_pack_manifest_roundtrip(demo_unit, tmp_path):
    """Pack output carries hashes for every file plus the tarball."""
    stage = tmp_path / "stage"
    manifest = _pack(demo_unit, stage)
    assert manifest["file_count"] == 3
    assert manifest["packed_files"] == 3
    assert manifest["tar_sha256"] == efe_packs.sha256_file(stage / manifest["tar"])
    assert {item["path"] for item in manifest["files"]} == {
        "assets/demo-unit/worlds/a.xml",
        "assets/demo-unit/worlds/b.npy",
        "assets/demo-unit/meshes/c.bin",
    }


def test_verify_ok_and_tamper(demo_unit, tmp_path):
    """Verification passes clean and flags same-size tampering and loss."""
    manifest = _pack(demo_unit, tmp_path / "stage")
    assert efe_packs.verify_unit(demo_unit, "demo-unit", manifest) == []

    target = demo_unit / "assets" / "demo-unit" / "worlds" / "a.xml"
    original = target.read_bytes()
    target.write_bytes(original[:8] + b"!")  # same length, new content
    problems = efe_packs.verify_unit(demo_unit, "demo-unit", manifest)
    assert any("sha256 mismatch" in p for p in problems)

    target.unlink()
    problems = efe_packs.verify_unit(demo_unit, "demo-unit", manifest)
    assert any("missing" in p for p in problems)


def test_verify_flags_extra_file(demo_unit, tmp_path):
    """Files outside the manifest are reported, not silently kept."""
    manifest = _pack(demo_unit, tmp_path / "stage")
    extra = demo_unit / "assets" / "demo-unit" / "stray.bin"
    extra.write_bytes(b"not in the manifest")
    problems = efe_packs.verify_unit(demo_unit, "demo-unit", manifest)
    assert any("untracked extra file" in p for p in problems)


def _craft_tar(entries: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for name, payload in entries.items():
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))
    return buffer.getvalue()


def test_extract_rejects_traversal_and_foreign_unit(demo_unit, tmp_path):
    """Entries escaping assets/<unit>/ abort extraction."""
    manifest = {
        "compression": "gzip",
        "tar_sha256": "",
        "files": [],
        "unit": "demo-unit",
    }
    for name in ("../evil.txt", "assets/other-unit/x.bin"):
        tar_bytes = _craft_tar({name: b"x"})
        tar_path = tmp_path / "bad.tar.gz"
        tar_path.write_bytes(tar_bytes)
        manifest["tar_sha256"] = efe_packs.sha256_file(tar_path)
        with pytest.raises(efe_packs.PackError):
            efe_packs.extract_pack(demo_unit, "demo-unit", tar_path, manifest)


def test_extract_rejects_tar_hash_mismatch(demo_unit, tmp_path):
    """A tarball that fails its recorded hash is never extracted."""
    manifest = {
        "compression": "gzip",
        "tar_sha256": "0" * 64,
        "files": [],
        "unit": "demo-unit",
    }
    tar_path = tmp_path / "pack.tar.gz"
    tar_path.write_bytes(_craft_tar({"assets/demo-unit/ok": b"y"}))
    with pytest.raises(efe_packs.PackError, match="tarball hash mismatch"):
        efe_packs.extract_pack(demo_unit, "demo-unit", tar_path, manifest)


def test_ensure_unit_idempotent_via_file_remote(demo_unit, tmp_path):
    """Fetch restores a byte-identical unit, then short-circuits."""
    source_stage = tmp_path / "source"
    manifest = _pack(demo_unit, source_stage)
    remote = tmp_path / "remote"
    remote_unit = remote / "demo-unit"
    remote_unit.mkdir(parents=True)
    (remote_unit / manifest["tar"]).write_bytes(
        (source_stage / manifest["tar"]).read_bytes()
    )

    # Fresh checkout: manifest committed, assets absent.
    fresh = tmp_path / "fresh"
    committed = fresh / "data" / "efe" / "packs"
    committed.mkdir(parents=True)
    (committed / "efe_demo.manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )

    base = remote.as_uri()
    status = efe_packs.ensure_unit(fresh, "demo-unit", remote_base=base)
    assert status.startswith("demo-unit: fetched")
    assert efe_packs.verify_unit(fresh, "demo-unit", manifest) == []
    assert (fresh / "assets" / "demo-unit" / "worlds" / "b.npy").is_file()

    again = efe_packs.ensure_unit(fresh, "demo-unit", remote_base=base)
    assert again == "demo-unit: already present and verified"


def test_ensure_unit_requires_committed_manifest(demo_unit, tmp_path):
    """Fetching without a committed manifest fails loudly."""
    with pytest.raises(efe_packs.PackError, match="no committed manifest"):
        efe_packs.ensure_unit(demo_unit, "demo-unit", remote_base="file:///")


def test_upload_without_credentials_errors(demo_unit, tmp_path, monkeypatch):
    """Upload without COS keys raises an actionable error."""
    _pack(demo_unit, tmp_path / "stage")
    monkeypatch.delenv("COS_SECRET_ID", raising=False)
    monkeypatch.delenv("COS_SECRET_KEY", raising=False)
    with pytest.raises(efe_packs.PackError, match="credentials missing"):
        efe_packs.upload_pack(demo_unit, "demo-unit", stage=tmp_path / "stage")


def test_cos_signature_shape(monkeypatch):
    """COS sha1 signature carries the documented fields."""
    monkeypatch.setattr(efe_packs.time, "time", lambda: 1_700_000_000)
    auth = efe_packs._cos_sign("PUT", "/bucket/efe/kinder/x.tar.zst", "AKID", "SK")
    assert auth.startswith("q-sign-algorithm=sha1&q-ak=AKID&q-sign-time=")
    host = efe_packs._virtual_host()
    assert host == f"{efe_packs.COS_BUCKET}.{efe_packs.COS_ENDPOINT}"
    assert "&q-header-list=host&q-url-param-list=&q-signature=" in auth
    assert len(auth.rsplit("=", 1)[-1]) == 40  # hex SHA-1


def test_every_compiled_suite_maps_to_a_unit():
    """Every compiled suite has a pack unit mapping."""
    compile_dir = Path(__file__).resolve().parents[2] / "data" / "efe" / "compile"
    suites = {
        path.stem
        for path in compile_dir.glob("*.yaml")
        if not path.stem.endswith(".predicates")
    }
    assert suites, "expected compiled suite manifests"
    unknown = suites - set(efe_packs.SUITE_UNITS)
    assert unknown == set(), f"suites missing from SUITE_UNITS: {sorted(unknown)}"
