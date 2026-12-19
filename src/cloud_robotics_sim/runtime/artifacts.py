"""Content-checked artifact storage for queue jobs and world bundles."""

from __future__ import annotations

import hashlib
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Protocol

_HEX_DIGITS = frozenset("0123456789abcdefABCDEF")


class ArtifactError(RuntimeError):
    """Raised when an artifact path, digest or size check fails."""


@dataclass(frozen=True)
class ArtifactRef:
    """Immutable artifact reference validated on construction."""

    key: str
    sha256: str
    size_bytes: int
    content_type: str = "application/octet-stream"

    def __post_init__(self) -> None:
        """Validate reference fields after dataclass initialization."""
        validate_artifact_key(self.key)
        object.__setattr__(self, "sha256", validate_sha256(self.sha256))
        if (
            isinstance(self.size_bytes, bool)
            or not isinstance(self.size_bytes, int)
            or self.size_bytes < 0
        ):
            raise ArtifactError(f"invalid size_bytes: {self.size_bytes!r}")
        if not isinstance(self.content_type, str) or not self.content_type:
            raise ArtifactError("content_type must be a non-empty string")

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable reference dictionary."""
        return {
            "key": self.key,
            "sha256": self.sha256,
            "size_bytes": self.size_bytes,
            "content_type": self.content_type,
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> ArtifactRef:
        """Parse a reference from JSON-compatible fields."""
        if not isinstance(data, dict):
            raise ArtifactError("artifact reference must be an object")
        try:
            key = data["key"]
            digest = data["sha256"]
            size = data["size_bytes"]
        except KeyError as exc:
            raise ArtifactError(f"missing artifact field {exc.args[0]!r}") from exc
        if not isinstance(key, str) or not isinstance(digest, str):
            raise ArtifactError("artifact key and sha256 must be strings")
        if isinstance(size, bool) or not isinstance(size, int):
            raise ArtifactError("artifact size_bytes must be an integer")
        content_type = data.get("content_type", "application/octet-stream")
        if not isinstance(content_type, str):
            raise ArtifactError("artifact content_type must be a string")
        return cls(
            key=key,
            sha256=digest,
            size_bytes=size,
            content_type=content_type,
        )


class ArtifactStore(Protocol):
    """Storage interface for large job inputs, outputs and bundle artifacts."""

    def put_bytes(
        self,
        key: str,
        data: bytes,
        sha256: str | None = None,
        content_type: str = "application/octet-stream",
    ) -> ArtifactRef:
        """Store bytes immutably and return a checked reference."""
        ...

    def put_file(
        self,
        key: str,
        path: str | Path,
        sha256: str | None = None,
        content_type: str = "application/octet-stream",
    ) -> ArtifactRef:
        """Store a local file immutably and return a checked reference."""
        ...

    def get_bytes(self, ref: ArtifactRef | str, max_bytes: int | None = None) -> bytes:
        """Read bytes with size and optional digest verification."""
        ...

    def get_file(
        self,
        ref: ArtifactRef | str,
        dest: str | Path,
        sha256: str | None = None,
    ) -> Path:
        """Download into a local file and verify its digest."""
        ...

    def exists(self, key: str) -> bool:
        """Return whether a non-directory artifact exists at key."""
        ...

    def presign_get(self, key: str, ttl_s: int) -> str:
        """Return a time-limited download URI for a stored key."""
        ...


def validate_artifact_key(key: str) -> str:
    """Validate a relative POSIX object key without traversal or backslashes."""
    if not isinstance(key, str) or not key or "\x00" in key or "\\" in key:
        raise ArtifactError(f"invalid artifact key: {key!r}")
    if key.startswith("/") or (len(key) >= 2 and key[1] == ":"):
        raise ArtifactError(f"artifact key must be relative: {key!r}")
    parts = key.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise ArtifactError(f"artifact key has unsafe segments: {key!r}")
    parsed = PurePosixPath(key)
    if parsed.is_absolute():
        raise ArtifactError(f"artifact key must be relative: {key!r}")
    return key


def validate_sha256(digest: str) -> str:
    """Validate a lowercase or uppercase hexadecimal SHA-256 string."""
    if not isinstance(digest, str) or len(digest) != 64:
        raise ArtifactError(f"invalid sha256 digest: {digest!r}")
    if any(char not in _HEX_DIGITS for char in digest):
        raise ArtifactError(f"invalid sha256 digest: {digest!r}")
    return digest.lower()


def sha256_bytes(data: bytes) -> str:
    """Compute the hexadecimal SHA-256 of bytes."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path) -> str:
    """Compute the hexadecimal SHA-256 of a file without loading it whole."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class LocalDirArtifactStore:
    """Immutable local filesystem implementation of ``ArtifactStore``."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        validate_artifact_key(key)
        candidate = (self.root / key).resolve()
        if not candidate.is_relative_to(self.root):
            raise ArtifactError(f"artifact key escapes store root: {key!r}")
        return candidate

    @staticmethod
    def _verify_digest(data_sha: str, expected: str | None) -> None:
        if expected is not None and data_sha != validate_sha256(expected):
            raise ArtifactError(f"sha256 mismatch: expected {expected}, got {data_sha}")

    def _put_temp(
        self,
        key: str,
        temp_path: Path,
        digest: str,
        size: int,
        content_type: str,
        expected_sha: str | None,
    ) -> ArtifactRef:
        self._verify_digest(digest, expected_sha)
        target = self._path(key)
        target.parent.mkdir(parents=True, exist_ok=True)
        ref = ArtifactRef(key, digest, size, content_type)
        try:
            os.link(temp_path, target)
        except FileExistsError:
            existing_sha = sha256_file(target)
            if existing_sha != digest:
                raise ArtifactError(f"immutable artifact key conflict: {key}")
        finally:
            temp_path.unlink(missing_ok=True)
        return ref

    def put_bytes(
        self,
        key: str,
        data: bytes,
        sha256: str | None = None,
        content_type: str = "application/octet-stream",
    ) -> ArtifactRef:
        """Store bytes atomically without allowing key mutation."""
        if not isinstance(data, bytes):
            raise ArtifactError("put_bytes expects bytes")
        target = self._path(key)
        target.parent.mkdir(parents=True, exist_ok=True)
        digest = sha256_bytes(data)
        with tempfile.NamedTemporaryFile(
            dir=target.parent, prefix=".partial-", delete=False
        ) as handle:
            temp_path = Path(handle.name)
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            return self._put_temp(
                key, temp_path, digest, len(data), content_type, sha256
            )
        finally:
            temp_path.unlink(missing_ok=True)

    def put_file(
        self,
        key: str,
        path: str | Path,
        sha256: str | None = None,
        content_type: str = "application/octet-stream",
    ) -> ArtifactRef:
        """Store a file atomically without reading it all into memory."""
        source = Path(path)
        if not source.is_file():
            raise ArtifactError(f"source file does not exist: {source}")
        target = self._path(key)
        target.parent.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256()
        size = 0
        with tempfile.NamedTemporaryFile(
            dir=target.parent, prefix=".partial-", delete=False
        ) as out:
            temp_path = Path(out.name)
            try:
                with source.open("rb") as inp:
                    for chunk in iter(lambda: inp.read(1024 * 1024), b""):
                        digest.update(chunk)
                        size += len(chunk)
                        out.write(chunk)
                out.flush()
                os.fsync(out.fileno())
            except Exception:
                out.close()
                temp_path.unlink(missing_ok=True)
                raise
        try:
            return self._put_temp(
                key, temp_path, digest.hexdigest(), size, content_type, sha256
            )
        finally:
            temp_path.unlink(missing_ok=True)

    def _read_ref(self, ref: ArtifactRef | str) -> tuple[Path, str | None, int | None]:
        if isinstance(ref, ArtifactRef):
            path = self._path(ref.key)
            return path, ref.sha256, ref.size_bytes
        if isinstance(ref, str):
            return self._path(ref), None, None
        raise ArtifactError(f"invalid artifact reference: {type(ref)!r}")

    def get_bytes(self, ref: ArtifactRef | str, max_bytes: int | None = None) -> bytes:
        """Read and verify an artifact with an optional byte limit."""
        path, expected_sha, expected_size = self._read_ref(ref)
        if max_bytes is not None and (
            isinstance(max_bytes, bool)
            or not isinstance(max_bytes, int)
            or max_bytes < 0
        ):
            raise ArtifactError(f"invalid max_bytes: {max_bytes!r}")
        if not path.is_file():
            raise ArtifactError(f"artifact does not exist: {path}")
        limit = None
        if expected_size is not None:
            limit = expected_size
        if max_bytes is not None:
            limit = max_bytes if limit is None else min(limit, max_bytes)
        with path.open("rb") as handle:
            data = handle.read(None if limit is None else limit + 1)
        if limit is not None and len(data) > limit:
            raise ArtifactError(f"artifact exceeds read limit {limit} bytes")
        if expected_size is not None and len(data) != expected_size:
            raise ArtifactError(
                f"size mismatch: expected {expected_size}, got {len(data)}"
            )
        self._verify_digest(sha256_bytes(data), expected_sha)
        return data

    def get_file(
        self,
        ref: ArtifactRef | str,
        dest: str | Path,
        sha256: str | None = None,
    ) -> Path:
        """Download an artifact atomically to ``dest`` after digest verification."""
        path, expected_sha, expected_size = self._read_ref(ref)
        if not path.is_file():
            raise ArtifactError(f"artifact does not exist: {path}")
        if expected_size is not None and path.stat().st_size != expected_size:
            raise ArtifactError("artifact size differs from reference")
        effective_sha = sha256 or expected_sha
        target = Path(dest)
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            dir=target.parent, prefix=".download-", delete=False
        ) as tmp:
            temp_path = Path(tmp.name)
        try:
            with path.open("rb") as src, temp_path.open("wb") as dst:
                for chunk in iter(lambda: src.read(1024 * 1024), b""):
                    dst.write(chunk)
            self._verify_digest(sha256_file(temp_path), effective_sha)
            os.replace(temp_path, target)
        finally:
            temp_path.unlink(missing_ok=True)
        return target

    def exists(self, key: str) -> bool:
        """Return whether a regular file exists at the validated key."""
        return self._path(key).is_file()

    def presign_get(self, key: str, ttl_s: int) -> str:
        """Return a local ``file://`` URI (production stores return HTTPS URLs)."""
        if isinstance(ttl_s, bool) or not isinstance(ttl_s, int) or ttl_s <= 0:
            raise ArtifactError(f"invalid presign ttl_s: {ttl_s!r}")
        path = self._path(key)
        if not path.is_file():
            raise ArtifactError(f"artifact does not exist: {path}")
        return path.as_uri()


class S3ArtifactStore:
    """S3-compatible store using boto3 lazily (S3, MinIO or COS S3 endpoint)."""

    def __init__(
        self,
        bucket: str,
        *,
        prefix: str = "",
        endpoint_url: str | None = None,
        region_name: str | None = None,
        addressing_style: str = "auto",
        client: Any | None = None,
    ) -> None:
        if (
            not isinstance(bucket, str)
            or not bucket
            or any(char.isspace() for char in bucket)
            or "/" in bucket
        ):
            raise ArtifactError(f"invalid S3 bucket name: {bucket!r}")
        normalized_prefix = prefix.strip("/") if prefix else ""
        if normalized_prefix:
            validate_artifact_key(normalized_prefix)
        if addressing_style not in ("auto", "path", "virtual"):
            raise ArtifactError(
                f"addressing_style must be auto/path/virtual, got {addressing_style!r}"
            )
        self.bucket = bucket
        self.prefix = normalized_prefix
        if client is None:
            try:
                import boto3
                from botocore.config import Config
            except ImportError as exc:
                raise ArtifactError(
                    "S3ArtifactStore requires the 's3' extra "
                    "(pip install cloud-robotics-sim[s3])"
                ) from exc
            config = Config(
                signature_version="s3v4",
                s3={"addressing_style": addressing_style},
            )
            client = boto3.client(
                "s3",
                endpoint_url=endpoint_url or None,
                region_name=region_name or None,
                config=config,
            )
        self.client = client

    def _full_key(self, key: str) -> str:
        validate_artifact_key(key)
        return f"{self.prefix}/{key}" if self.prefix else key

    @staticmethod
    def _status(exc: BaseException) -> int | None:
        response = getattr(exc, "response", None)
        if isinstance(response, dict):
            metadata = response.get("ResponseMetadata")
            if isinstance(metadata, dict):
                status = metadata.get("HTTPStatusCode")
                if isinstance(status, int):
                    return status
        code = S3ArtifactStore._code(exc)
        if code.isdigit():
            return int(code)
        return None

    @staticmethod
    def _code(exc: BaseException) -> str:
        response = getattr(exc, "response", None)
        if isinstance(response, dict):
            error = response.get("Error")
            if isinstance(error, dict) and isinstance(error.get("Code"), str):
                return str(error["Code"])
        return type(exc).__name__

    @classmethod
    def _failure(cls, operation: str, key: str, exc: BaseException) -> ArtifactError:
        # Never include full response URLs or presigned query strings in errors.
        return ArtifactError(f"S3 {operation} failed for key {key!r}: {cls._code(exc)}")

    def _head(self, key: str) -> dict[str, Any] | None:
        full_key = self._full_key(key)
        try:
            result: dict[str, Any] = self.client.head_object(
                Bucket=self.bucket, Key=full_key
            )
            return result
        except Exception as exc:  # noqa: BLE001 - inspect S3 error code
            if self._status(exc) == 404 or self._code(exc) in (
                "404",
                "NoSuchKey",
                "NotFound",
            ):
                return None
            raise self._failure("head_object", key, exc) from exc

    def _verify_upload_conflict(
        self, key: str, digest: str, content_type: str
    ) -> ArtifactRef:
        head = self._head(key)
        if head is not None:
            metadata = head.get("Metadata") or {}
            if (
                metadata.get("sha256") == digest
                and head.get("ContentLength") is not None
            ):
                size = int(head["ContentLength"])
                return ArtifactRef(key, digest, size, content_type)
        raise ArtifactError(f"immutable S3 artifact key conflict: {key}")

    def _store_stream(
        self,
        key: str,
        stream: Any,
        size: int,
        digest: str,
        content_type: str,
        expected_sha: str | None,
    ) -> ArtifactRef:
        if expected_sha is not None and validate_sha256(expected_sha) != digest:
            raise ArtifactError(f"sha256 mismatch for {key}")
        full_key = self._full_key(key)
        try:
            self.client.put_object(
                Bucket=self.bucket,
                Key=full_key,
                Body=stream,
                ContentType=content_type,
                ContentLength=size,
                Metadata={"sha256": digest},
                IfNoneMatch="*",
            )
        except Exception as exc:  # noqa: BLE001 - handle conditional-write conflict
            if self._status(exc) == 412 or self._code(exc) == "PreconditionFailed":
                return self._verify_upload_conflict(key, digest, content_type)
            raise self._failure("put_object", key, exc) from exc
        return ArtifactRef(key, digest, size, content_type)

    def put_bytes(
        self,
        key: str,
        data: bytes,
        sha256: str | None = None,
        content_type: str = "application/octet-stream",
    ) -> ArtifactRef:
        """Upload bytes with ``IfNoneMatch=*`` and sha256 object metadata."""
        import io

        if not isinstance(data, bytes):
            raise ArtifactError("put_bytes expects bytes")
        digest = sha256_bytes(data)
        return self._store_stream(
            key, io.BytesIO(data), len(data), digest, content_type, sha256
        )

    def put_file(
        self,
        key: str,
        path: str | Path,
        sha256: str | None = None,
        content_type: str = "application/octet-stream",
    ) -> ArtifactRef:
        """Upload a file with conditional create and verified digest metadata."""
        source = Path(path)
        if not source.is_file():
            raise ArtifactError(f"source file does not exist: {source}")
        digest = sha256_file(source)
        size = source.stat().st_size
        with source.open("rb") as stream:
            return self._store_stream(key, stream, size, digest, content_type, sha256)

    @staticmethod
    def _read_limited(body: Any, max_bytes: int | None) -> bytes:
        data = bytearray()
        try:
            while True:
                chunk_size = 1024 * 1024
                if max_bytes is not None:
                    remaining = max_bytes + 1 - len(data)
                    if remaining <= 0:
                        break
                    chunk_size = min(chunk_size, remaining)
                chunk = body.read(chunk_size)
                if not chunk:
                    break
                data.extend(chunk)
                if max_bytes is not None and len(data) > max_bytes:
                    raise ArtifactError(
                        f"artifact exceeds read limit {max_bytes} bytes"
                    )
        finally:
            close = getattr(body, "close", None)
            if callable(close):
                close()
        return bytes(data)

    def get_bytes(self, ref: ArtifactRef | str, max_bytes: int | None = None) -> bytes:
        """Stream-download bytes and verify size and digest."""
        key = ref.key if isinstance(ref, ArtifactRef) else ref
        full_key = self._full_key(key)
        expected_size = ref.size_bytes if isinstance(ref, ArtifactRef) else None
        expected_sha = ref.sha256 if isinstance(ref, ArtifactRef) else None
        if max_bytes is not None and (
            isinstance(max_bytes, bool)
            or not isinstance(max_bytes, int)
            or max_bytes < 0
        ):
            raise ArtifactError(f"invalid max_bytes: {max_bytes!r}")
        limit = max_bytes
        if expected_size is not None:
            limit = expected_size if limit is None else min(limit, expected_size)
        try:
            response = self.client.get_object(Bucket=self.bucket, Key=full_key)
            data = self._read_limited(response["Body"], limit)
        except ArtifactError:
            raise
        except Exception as exc:  # noqa: BLE001 - normalize S3 errors
            raise self._failure("get_object", key, exc) from exc
        if expected_size is not None and len(data) != expected_size:
            raise ArtifactError("artifact size differs from reference")
        if expected_sha is not None and sha256_bytes(data) != expected_sha:
            raise ArtifactError(f"sha256 mismatch for {key}")
        return data

    def get_file(
        self,
        ref: ArtifactRef | str,
        dest: str | Path,
        sha256: str | None = None,
    ) -> Path:
        """Stream to ``dest`` atomically and verify expected size and sha256."""
        key = ref.key if isinstance(ref, ArtifactRef) else ref
        full_key = self._full_key(key)
        expected_size = ref.size_bytes if isinstance(ref, ArtifactRef) else None
        expected_sha = sha256 or (ref.sha256 if isinstance(ref, ArtifactRef) else None)
        target = Path(dest)
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            dir=target.parent, prefix=".s3-download-", delete=False
        ) as tmp:
            temp_path = Path(tmp.name)
        body = None
        try:
            response = self.client.get_object(Bucket=self.bucket, Key=full_key)
            body = response["Body"]
            digest = hashlib.sha256()
            written = 0
            with temp_path.open("wb") as out:
                while True:
                    chunk = body.read(1024 * 1024)
                    if not chunk:
                        break
                    written += len(chunk)
                    if expected_size is not None and written > expected_size:
                        raise ArtifactError("artifact exceeds reference size")
                    digest.update(chunk)
                    out.write(chunk)
                out.flush()
                os.fsync(out.fileno())
            if expected_size is not None and written != expected_size:
                raise ArtifactError("artifact size differs from reference")
            if expected_sha is not None and digest.hexdigest() != validate_sha256(
                expected_sha
            ):
                raise ArtifactError("sha256 mismatch on downloaded file")
            os.replace(temp_path, target)
        except ArtifactError:
            raise
        except Exception as exc:  # noqa: BLE001 - normalize S3 errors
            raise self._failure("get_object", key, exc) from exc
        finally:
            close = getattr(body, "close", None)
            if callable(close):
                close()
            temp_path.unlink(missing_ok=True)
        return target

    def exists(self, key: str) -> bool:
        """Return whether an object exists at key (404 is False, errors raise)."""
        return self._head(key) is not None

    def presign_get(self, key: str, ttl_s: int) -> str:
        """Generate a time-limited HTTPS GET URL via boto3."""
        if isinstance(ttl_s, bool) or not isinstance(ttl_s, int) or ttl_s <= 0:
            raise ArtifactError(f"invalid presign ttl_s: {ttl_s!r}")
        full_key = self._full_key(key)
        try:
            url: str = self.client.generate_presigned_url(
                "get_object",
                Params={"Bucket": self.bucket, "Key": full_key},
                ExpiresIn=ttl_s,
            )
            return url
        except Exception as exc:  # noqa: BLE001 - normalize S3 errors
            raise self._failure("presign_get", key, exc) from exc


def artifact_store_from_env(
    env: dict[str, str] | None = None,
) -> ArtifactStore:
    """Build an ArtifactStore from environment, refusing implicit pod-local K8s storage."""
    values = dict(os.environ if env is None else env)
    backend = values.get("CRS_ARTIFACT_STORE", "").strip().lower()
    if not backend:
        if values.get("KUBERNETES_SERVICE_HOST"):
            raise ArtifactError(
                "CRS_ARTIFACT_STORE must be set explicitly in Kubernetes "
                "(s3, or local with a shared RWX volume); refusing pod-local emptyDir"
            )
        backend = "local"
    if backend == "local":
        root = values.get("CRS_ARTIFACT_DIR") or "/tmp/crs-artifacts"
        return LocalDirArtifactStore(root)
    if backend == "s3":
        bucket = values.get("CRS_S3_BUCKET", "")
        if not bucket or bucket == "replace-with-artifact-bucket":
            raise ArtifactError(
                "CRS_S3_BUCKET must be configured for CRS_ARTIFACT_STORE=s3"
            )
        return S3ArtifactStore(
            bucket=bucket,
            prefix=values.get("CRS_S3_PREFIX", ""),
            endpoint_url=values.get("CRS_S3_ENDPOINT_URL") or None,
            region_name=values.get("CRS_S3_REGION") or None,
            addressing_style=values.get("CRS_S3_ADDRESSING_STYLE", "auto"),
        )
    raise ArtifactError(f"unknown CRS_ARTIFACT_STORE backend: {backend!r}")
