"""Tests for S3ArtifactStore with an in-memory S3-compatible fake client."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import pytest

from cloud_robotics_sim.runtime.artifacts import (
    ArtifactError,
    ArtifactRef,
    LocalDirArtifactStore,
    S3ArtifactStore,
    artifact_store_from_env,
    sha256_bytes,
)


class _FakeS3Error(Exception):
    def __init__(self, code: str, status: int, message: str = "") -> None:
        super().__init__(message or code)
        self.response = {
            "Error": {"Code": code},
            "ResponseMetadata": {"HTTPStatusCode": status},
        }


class _FakeS3Client:
    def __init__(self) -> None:
        self.objects: dict[tuple[str, str], dict[str, Any]] = {}

    def head_object(self, **kwargs: Any) -> dict[str, Any]:
        item = self.objects.get((kwargs["Bucket"], kwargs["Key"]))
        if item is None:
            raise _FakeS3Error("NoSuchKey", 404)
        return {
            "ContentLength": len(item["data"]),
            "ContentType": item["content_type"],
            "Metadata": dict(item["metadata"]),
        }

    def put_object(self, **kwargs: Any) -> dict[str, Any]:
        bucket, key = kwargs["Bucket"], kwargs["Key"]
        if kwargs.get("IfNoneMatch") == "*" and (bucket, key) in self.objects:
            raise _FakeS3Error("PreconditionFailed", 412)
        body = kwargs["Body"].read()
        self.objects[(bucket, key)] = {
            "data": body,
            "content_type": kwargs.get("ContentType", "application/octet-stream"),
            "metadata": dict(kwargs.get("Metadata", {})),
        }
        return {}

    def get_object(self, **kwargs: Any) -> dict[str, Any]:
        item = self.objects.get((kwargs["Bucket"], kwargs["Key"]))
        if item is None:
            raise _FakeS3Error(
                "NoSuchKey",
                404,
                "https://internal.example/obj?X-Amz-Signature=topsecretvalue",
            )
        return {"Body": io.BytesIO(item["data"])}

    def generate_presigned_url(self, operation: str, **kwargs: Any) -> str:
        assert operation == "get_object"
        params = kwargs["Params"]
        expires = kwargs["ExpiresIn"]
        return (
            f"https://s3.example/{params['Bucket']}/{params['Key']}"
            f"?Expires={expires}&X-Amz-Signature=fakesignature"
        )


def test_s3_store_roundtrip_and_conditional_immutability(tmp_path: Path) -> None:
    """Prefix, sha metadata, conditional put, presign and file downloads work."""
    client = _FakeS3Client()
    store = S3ArtifactStore("bucket-1", prefix="team/a", client=client)
    data = b"s3-data" * 50
    ref = store.put_bytes("outputs/a.bin", data, sha256=sha256_bytes(data))
    assert store.exists("outputs/a.bin") is True
    assert store.get_bytes(ref) == data
    assert store.get_bytes("outputs/a.bin", max_bytes=len(data)) == data
    with pytest.raises(ArtifactError, match="read limit"):
        store.get_bytes(ref, max_bytes=4)

    assert store.put_bytes("outputs/a.bin", data) == ref
    with pytest.raises(ArtifactError, match="conflict"):
        store.put_bytes("outputs/a.bin", b"different")
    assert store.get_bytes(ref) == data

    target = store.get_file(ref, tmp_path / "nested" / "out.bin")
    assert target.read_bytes() == data
    source = tmp_path / "in.txt"
    source.write_bytes(b"file")
    fref = store.put_file("inputs/in.txt", source)
    assert store.get_bytes(fref) == b"file"
    url = store.presign_get("outputs/a.bin", 120)
    assert url.startswith("https://") and "Expires=120" in url


def test_s3_errors_do_not_leak_signed_urls_and_refs_checked() -> None:
    """Error strings contain only S3 error codes, not signed URLs or secrets."""
    client = _FakeS3Client()
    store = S3ArtifactStore("bucket-1", client=client)
    with pytest.raises(ArtifactError) as err:
        store.get_bytes("missing-key")
    assert "topsecretvalue" not in str(err.value)
    assert "NoSuchKey" in str(err.value)

    client.objects[("bucket-1", "bad")] = {
        "data": b"abc",
        "content_type": "application/octet-stream",
        "metadata": {"sha256": "0" * 64},
    }
    with pytest.raises(ArtifactError, match="sha256"):
        store.get_bytes(ArtifactRef("bad", "0" * 64, 3))
    with pytest.raises(ArtifactError, match="size"):
        store.get_bytes(ArtifactRef("bad", sha256_bytes(b"abc"), 99))


def test_artifact_store_env_refuses_implicit_pod_local_storage(
    tmp_path: Path,
) -> None:
    """Local default outside K8s works; K8s must opt in and configure bucket."""
    local = artifact_store_from_env({"CRS_ARTIFACT_DIR": str(tmp_path)})
    assert isinstance(local, LocalDirArtifactStore)

    with pytest.raises(ArtifactError, match="CRS_ARTIFACT_STORE"):
        artifact_store_from_env({"KUBERNETES_SERVICE_HOST": "10.0.0.1"})
    with pytest.raises(ArtifactError, match="CRS_S3_BUCKET"):
        artifact_store_from_env(
            {
                "CRS_ARTIFACT_STORE": "s3",
                "CRS_S3_BUCKET": "replace-with-artifact-bucket",
            }
        )
    with pytest.raises(ArtifactError, match="unknown CRS_ARTIFACT_STORE"):
        artifact_store_from_env({"CRS_ARTIFACT_STORE": "bogus"})
