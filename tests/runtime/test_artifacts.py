"""Offline tests for local artifact storage integrity and path safety."""

from __future__ import annotations

from pathlib import Path

import pytest

from cloud_robotics_sim.runtime.artifacts import (
    ArtifactError,
    ArtifactRef,
    LocalDirArtifactStore,
    sha256_bytes,
)


def test_put_get_bytes_and_file_roundtrip(tmp_path: Path) -> None:
    """Bytes, files and local presign URIs round-trip with digest checks."""
    store = LocalDirArtifactStore(tmp_path / "store")
    payload = b"artifact-payload" * 100
    digest = sha256_bytes(payload)
    ref = store.put_bytes("runs/a/out.bin", payload, sha256=digest)
    assert ref.sha256 == digest
    assert ref.size_bytes == len(payload)
    assert store.exists("runs/a/out.bin") is True
    assert store.get_bytes(ref) == payload
    assert store.get_bytes("runs/a/out.bin", max_bytes=len(payload)) == payload

    with pytest.raises(ArtifactError, match="read limit"):
        store.get_bytes(ref, max_bytes=len(payload) - 1)

    src = tmp_path / "source.txt"
    src.write_bytes(b"file-content")
    fref = store.put_file("files/source.txt", src)
    assert fref.size_bytes == len(b"file-content")
    target = store.get_file(fref, tmp_path / "downloads" / "out.txt")
    assert target.read_bytes() == b"file-content"
    assert store.presign_get(ref.key, 60).startswith("file:")


@pytest.mark.parametrize(
    "key",
    [
        "",
        "../escape",
        "a/../escape",
        "a//b",
        "./a",
        "/absolute",
        "C:/windows",
        "a\\b",
        "a/\x00b",
    ],
)
def test_unsafe_keys_rejected(tmp_path: Path, key: str) -> None:
    """Traversal, absolute, backslash and NUL keys are rejected."""
    store = LocalDirArtifactStore(tmp_path)
    with pytest.raises(ArtifactError):
        store.put_bytes(key, b"x")


def test_immutable_keys_and_digest_failures(tmp_path: Path) -> None:
    """Existing keys never change content and digest mismatches fail cleanly."""
    store = LocalDirArtifactStore(tmp_path)
    original = store.put_bytes("same", b"one")
    assert store.put_bytes("same", b"one") == original
    with pytest.raises(ArtifactError, match="immutable"):
        store.put_bytes("same", b"two")
    assert store.get_bytes(original) == b"one"

    with pytest.raises(ArtifactError, match="mismatch"):
        store.put_bytes("wrong", b"data", sha256="0" * 64)
    assert not store.exists("wrong")

    with pytest.raises(ArtifactError, match="mismatch"):
        store.get_bytes(ArtifactRef("same", "f" * 64, original.size_bytes))


def test_artifact_ref_validation_and_from_dict() -> None:
    """Reference serialization validates digest, size and required fields."""
    ref = ArtifactRef.from_dict({"key": "a/b", "sha256": "A" * 64, "size_bytes": 0})
    assert ref.sha256 == "a" * 64
    assert ArtifactRef.from_dict(ref.to_dict()) == ref
    with pytest.raises(ArtifactError):
        ArtifactRef.from_dict({"key": "a", "sha256": "bad", "size_bytes": 0})
    with pytest.raises(ArtifactError):
        ArtifactRef.from_dict({"key": "a", "sha256": "a" * 64, "size_bytes": True})
    with pytest.raises(ArtifactError):
        ArtifactRef.from_dict({"key": "a"})
