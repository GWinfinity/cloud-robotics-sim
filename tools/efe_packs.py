"""EFE asset pack library: pack, publish, fetch, and verify suite asset units.

The EFE migration keeps generated world packages (MJCF + frozen qpos/qvel +
meta) under ``assets/<unit>/``, which are gitignored and too heavy for the
repository.  This module implements the cache layer on top of Tencent Cloud
COS (bucket ``genesisrobo-1257061265``, region ``ap-singapore``):

* :func:`pack_unit` archives one unit into ``.efe_stage/packs/`` and writes a
  SHA-256 manifest (the manifest is committed under ``data/efe/packs/`` so a
  checkout knows exactly what it is missing and can verify what it has).
* :func:`ensure_unit` is the idempotent fetch: verify what is on disk, else
  download the pack from COS, check the tarball hash, extract, re-verify.

Upstream task mirrors and exporters remain the source of truth; a pack is a
reproducible snapshot of ``assets/<unit>/`` that CI can pull with secrets to
turn the asset-dependent nop gates into real checks.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import shutil
import tarfile
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

#: Default COS location (overridable via env for tests / other deployments).
COS_BUCKET = os.environ.get("COS_BUCKET", "genesisrobo-1257061265")
COS_REGION = os.environ.get("COS_REGION", "ap-singapore")
COS_ENDPOINT = os.environ.get("COS_ENDPOINT", f"cos.{COS_REGION}.myqcloud.com")
# Virtual-hosted object base (this bucket forbids path-style addressing).
COS_REMOTE_BASE = os.environ.get(
    "CRS_EFE_PACKS_URL", f"https://{COS_BUCKET}.{COS_ENDPOINT}/efe"
)

#: Commit-point for manifests (tarballs stay out of git).
MANIFEST_DIR = REPO_ROOT / "data" / "efe" / "packs"
#: Local staging for packs (gitignored with the rest of .efe_stage).
STAGE_DIR = REPO_ROOT / ".efe_stage" / "packs"

#: EFE suite name -> asset unit directory under assets/.  Suites sharing one
#: physical tree (the three RoboCasa lines) map to the same unit so a pack is
#: never duplicated.
SUITE_UNITS = {
    "abc-sim": "abc-sim",
    "ambench": "ambench",
    "dexhand": "dexhand",
    "dexjoco": "dexjoco",
    "dextoolbench": "dextoolbench",
    "embodied-olympics-fun": "olympics-fun",
    "embodied-olympics-match": "olympics-match",
    "embodied-safety-exam": "ese",
    "embodiedswe": "embodiedswe",
    "humanoidbench": "humanoidbench",
    "kinder": "kinder",
    "labutopia": "labutopia",
    "libero-max": "liberomax",
    "maniguard": "maniguard",
    "metaworldplus": "metaworld",
    "mujoco-playground": "playground",
    "molmospaces": "molmospaces",
    "bigym2": "bigym2",
    "autobio": "autobio",
    "pandadyn": "pandadyn",
    "robodojo": "robodojo",
    "robolab": "robolab",
    "robopaint": "robopaint",
    "robotwin-2": "robotwin2",
    "roboarc": "roboarc",
    "robocasa": "robocasa",
    "robocasa365": "robocasa",
    "robocasa-gr1": "robocasa",
    "robowits": "robowits",
    "vlabench": "vlabench",
    "yamlab": "yamlab",
}

#: Distinct physical units across all mapped suites.
EFE_UNITS = sorted(set(SUITE_UNITS.values()))

_UNITS_TAR = {
    "abc-sim": "efe_abc-sim",
    "dexhand": "efe_dexhand",
    "dexjoco": "efe_dexjoco",
    "dextoolbench": "efe_dextoolbench",
    "ese": "efe_ese",
    "humanoidbench": "efe_humanoidbench",
    "kinder": "efe_kinder",
    "liberomax": "efe_liberomax",
    "metaworld": "efe_metaworld",
    "molmospaces": "efe_molmospaces",
    "bigym2": "efe_bigym2",
    "autobio": "efe_autobio",
    "robopaint": "efe_robopaint",
    "robotwin2": "efe_robotwin2",
    "olympics-fun": "efe_olympics-fun",
    "olympics-match": "efe_olympics-match",
    "playground": "efe_playground",
    "roboarc": "efe_roboarc",
    "robocasa": "efe_robocasa",
    "robowits": "efe_robowits",
    "vlabench": "efe_vlabench",
}


class PackError(RuntimeError):
    """Raised for pack/publish/fetch failures with an actionable message."""


def units_for_suite(suite: str) -> list[str]:
    """Map a suite name to its asset units (RoboCasa lines share one)."""
    unit = SUITE_UNITS.get(suite)
    if unit is None:
        known = ", ".join(sorted(SUITE_UNITS))
        raise PackError(f"unknown suite {suite!r}; known suites: {known}")
    return [unit]


def unit_path(root: Path, unit: str) -> Path:
    return root / "assets" / unit


def manifest_path(root: Path, unit: str) -> Path:
    return root / "data" / "efe" / "packs" / f"{_UNITS_TAR[unit]}.manifest.json"


def _tar_name(unit: str, compression: str) -> str:
    ext = "zst" if compression == "zstd" else "gz"
    return f"{_UNITS_TAR[unit]}.tar.{ext}"


def _have_zstd() -> bool:
    try:
        from compression import zstd  # noqa: F401

        return True
    except ImportError:
        return False


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(chunk)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def build_manifest(root: Path, unit: str, compression: str) -> dict:
    """Hash every file under assets/<unit>/ into a manifest dictionary."""
    base = unit_path(root, unit)
    if not base.is_dir():
        raise PackError(f"asset unit dir missing: {base}")
    files = []
    for path in sorted(base.rglob("*")):
        if path.is_symlink():
            raise PackError(f"refusing symlink inside asset unit: {path}")
        if path.is_dir():
            continue
        rel = path.relative_to(root).as_posix()
        files.append(
            {
                "path": rel,
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    if not files:
        raise PackError(f"asset unit {unit} is empty: {base}")
    return {
        "schema": 1,
        "unit": unit,
        "compression": compression,
        "file_count": len(files),
        "total_bytes": sum(item["bytes"] for item in files),
        "files": files,
    }


def pack_unit(root: Path, unit: str, stage: Path | None = None) -> dict:
    """Archive assets/<unit>/ into the stage dir and attach the tar hash.

    Returns the manifest (also written next to the tarball as
    ``<tar>.manifest.json``); callers commit it to data/efe/packs/.
    """
    stage = stage or (root / ".efe_stage" / "packs")
    stage.mkdir(parents=True, exist_ok=True)
    compression = "zstd" if _have_zstd() else "gzip"
    tar_name = _tar_name(unit, compression)
    tar_path = stage / tar_name

    base = unit_path(root, unit)
    count = 0
    if compression == "zstd":
        with tarfile.open(tar_path, mode="w:zst") as archive:
            count = _add_unit(archive, root, base)
    else:
        with tarfile.open(tar_path, mode="w:gz") as archive:
            count = _add_unit(archive, root, base)

    manifest = build_manifest(root, unit, compression)
    manifest["tar"] = tar_name
    manifest["tar_bytes"] = tar_path.stat().st_size
    manifest["tar_sha256"] = sha256_file(tar_path)
    manifest["packed_files"] = count
    (stage / f"{_UNITS_TAR[unit]}.manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


def _add_unit(archive: tarfile.TarFile, root: Path, base: Path) -> int:
    count = 0
    for path in sorted(base.rglob("*")):
        if path.is_symlink() or path.is_dir():
            continue
        archive.add(path, arcname=path.relative_to(root).as_posix())
        count += 1
    return count


def verify_unit(root: Path, unit: str, manifest: dict) -> list[str]:
    """Check the on-disk unit against a manifest; returns problem strings."""
    problems: list[str] = []
    seen: set[str] = set()
    for item in manifest["files"]:
        rel = item["path"]
        seen.add(rel)
        path = root / rel
        if not path.is_file():
            problems.append(f"missing: {rel}")
            continue
        size = path.stat().st_size
        if size != item["bytes"]:
            problems.append(f"size mismatch: {rel} ({size} != {item['bytes']})")
            continue
        if sha256_file(path) != item["sha256"]:
            problems.append(f"sha256 mismatch: {rel}")
    base = unit_path(root, unit)
    if base.is_dir():
        for path in base.rglob("*"):
            if path.is_file():
                rel = path.relative_to(root).as_posix()
                if rel not in seen:
                    problems.append(f"untracked extra file: {rel}")
    else:
        problems.append(f"unit dir missing: {base}")
    return problems


def _sanitize_member(member: tarfile.TarInfo, dest_path: str) -> tarfile.TarInfo:
    """Strip ownership/mode metadata during extraction.

    ``filter="data"`` runs ``commonpath`` against member names and breaks on
    junctioned destinations (cross-drive string compare), so do the metadata
    scrubbing ourselves; path safety is enforced separately by
    :func:`_safe_members`.
    """
    member.uid = member.gid = 0
    member.uname = member.gname = ""
    if member.isdir():
        member.mode = 0o755
    elif member.isreg():
        member.mode = 0o644
    return member


def _safe_members(archive: tarfile.TarFile, unit: str) -> list[tarfile.TarInfo]:
    prefix = f"assets/{unit}/"
    members = []
    for member in archive:
        name = member.name
        if name.startswith("/") or ".." in Path(name).parts:
            raise PackError(f"unsafe path in pack: {name!r}")
        if not (name == prefix[:-1] or name.startswith(prefix)):
            raise PackError(f"pack entry outside assets/{unit}/: {name!r}")
        members.append(member)
    return members


def extract_pack(root: Path, unit: str, tar_path: Path, manifest: dict) -> None:
    """Verify the tarball hash, extract into root, verify every file."""
    if sha256_file(tar_path) != manifest["tar_sha256"]:
        raise PackError(f"tarball hash mismatch: {tar_path}")
    mode = "r:zst" if manifest["compression"] == "zstd" else "r:gz"
    with tarfile.open(tar_path, mode=mode) as archive:
        archive.extractall(
            root, members=_safe_members(archive, unit), filter=_sanitize_member
        )
    problems = verify_unit(root, unit, manifest)
    if problems:
        shown = "\n  ".join(problems[:20])
        raise PackError(f"post-extract verification failed ({unit}):\n  {shown}")


def _download(url: str, dest: Path, tries: int = 5) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    last: Exception | None = None
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=120) as response:
                with tmp.open("wb") as handle:
                    shutil.copyfileobj(response, handle)
            tmp.replace(dest)
            return
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            last = error
            time.sleep(min(2**attempt, 20))
    raise PackError(f"download failed after {tries} tries: {url} ({last})")


def _sign_host() -> str:
    """Virtual-hosted domain: the bucket must be in the Host header."""
    return f"{COS_BUCKET}.{COS_ENDPOINT}"


def _object_url(key: str) -> str:
    return f"https://{_sign_host()}/{key}"


def _cos_sign(method: str, path: str, key_id: str, secret: str) -> str:
    """COS XML API signature (documented sha1 scheme), stdlib-only."""
    now = int(time.time())
    key_time = f"{now - 60};{now + 1800}"
    sign_key = hmac.new(
        secret.encode(), key_time.encode(), hashlib.sha1
    ).hexdigest()
    http_string = f"{method.lower()}\n{path}\n\nhost={_sign_host()}\n"
    string_to_sign = (
        f"sha1\n{key_time}\n{hashlib.sha1(http_string.encode()).hexdigest()}\n"
    )
    signature = hmac.new(
        sign_key.encode(), string_to_sign.encode(), hashlib.sha1
    ).hexdigest()
    return (
        "q-sign-algorithm=sha1"
        f"&q-ak={key_id}"
        f"&q-sign-time={key_time}"
        f"&q-key-time={key_time}"
        "&q-header-list=host"
        "&q-url-param-list="
        f"&q-signature={signature}"
    )


def cos_credentials() -> tuple[str, str] | None:
    key_id = os.environ.get("COS_SECRET_ID")
    secret = os.environ.get("COS_SECRET_KEY")
    if key_id and secret:
        return key_id, secret
    return None


def remote_url(unit: str, name: str, remote_base: str) -> str:
    return f"{remote_base.rstrip('/')}/{unit}/{name}"


def _authorized_request(
    method: str, url: str, path: str, data: Path | None = None, tries: int = 4
) -> None:
    """Signed COS request with streaming body and retry on network stalls.

    HTTP errors (4xx/5xx) fail immediately with the response body; socket
    timeouts / connection resets retry with backoff — big pack uploads die
    mid-body on flaky uplinks otherwise.
    """
    creds = cos_credentials()
    if creds is None:
        raise PackError(
            "COS credentials missing; set COS_SECRET_ID / COS_SECRET_KEY"
        )
    key_id, secret = creds
    size = data.stat().st_size if data is not None else None
    last: Exception | None = None
    for attempt in range(tries):
        request = urllib.request.Request(url, method=method)
        request.add_header(
            "Authorization", _cos_sign(method, path, key_id, secret)
        )
        payload = data.open("rb") if data is not None else None
        if size is not None:
            request.add_header("Content-Length", str(size))
        try:
            with urllib.request.urlopen(request, data=payload, timeout=300):
                return
        except urllib.error.HTTPError as error:
            detail = ""
            try:
                detail = ": " + error.read().decode("utf-8", "replace")[:300]
            except OSError:
                pass
            raise PackError(
                f"COS {method} {path} failed: HTTP {error.code}{detail}"
            ) from error
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            last = error
            time.sleep(min(5 * 2**attempt, 30))
        finally:
            if payload is not None:
                payload.close()
    raise PackError(
        f"COS {method} {path} failed after {tries} tries: {last}"
    )


def upload_pack(
    root: Path, unit: str, remote_base: str | None = None, stage: Path | None = None
) -> list[str]:
    """Upload the staged tarball + manifest for a unit; returns object keys."""
    stage = stage or (root / ".efe_stage" / "packs")
    remote_base = remote_base or COS_REMOTE_BASE
    uploaded: list[str] = []
    for path in sorted(stage.glob(f"{_UNITS_TAR[unit]}.manifest.json")):
        manifest = json.loads(path.read_text(encoding="utf-8"))
        tar_path = stage / manifest["tar"]
        if not tar_path.is_file():
            raise PackError(f"staged tarball missing: {tar_path}")
        for name in (manifest["tar"], path.name):
            key = f"efe/{unit}/{name}"
            _authorized_request(
                "PUT", _object_url(key), f"/{key}", data=stage / name
            )
            uploaded.append(f"{COS_BUCKET}/{key}")
    if not uploaded:
        raise PackError(f"nothing staged for unit {unit}; run pack first")
    return uploaded


def ensure_unit(
    root: Path,
    unit: str,
    remote_base: str | None = None,
    stage: Path | None = None,
) -> str:
    """Idempotently make assets/<unit>/ present and verified in root.

    Order: manifest from git -> local verify -> staged tar -> download ->
    extract -> verify.  Returns a human-readable status string.
    """
    remote_base = remote_base or COS_REMOTE_BASE
    stage = stage or (root / ".efe_stage" / "packs")
    manifest_file = manifest_path(root, unit)
    if not manifest_file.is_file():
        raise PackError(
            f"no committed manifest for unit {unit} ({manifest_file}); "
            "pack it first so the tarball hash is on record"
        )
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))

    problems = verify_unit(root, unit, manifest)
    if not problems:
        return f"{unit}: already present and verified"

    tar_name = manifest["tar"]
    tar_path = stage / tar_name
    if tar_path.is_file() and sha256_file(tar_path) != manifest["tar_sha256"]:
        tar_path.unlink()

    if not tar_path.is_file():
        if cos_credentials() is not None and not remote_base.startswith("file:"):
            key = f"efe/{unit}/{tar_name}"
            url = _object_url(key)
            stage.mkdir(parents=True, exist_ok=True)
            request = urllib.request.Request(url, method="GET")
            key_id, secret = cos_credentials()  # type: ignore[misc]
            request.add_header(
                "Authorization", _cos_sign("GET", f"/{key}", key_id, secret)
            )
            tmp = tar_path.with_name(tar_path.name + ".part")
            try:
                with urllib.request.urlopen(request, timeout=600) as response:
                    with tmp.open("wb") as handle:
                        shutil.copyfileobj(response, handle)
                tmp.replace(tar_path)
            except urllib.error.HTTPError as error:
                tmp.unlink(missing_ok=True)
                raise PackError(
                    f"COS GET efe/{unit}/{tar_name} failed: HTTP {error.code}"
                ) from error
        else:
            _download(remote_url(unit, tar_name, remote_base), tar_path)

    extract_pack(root, unit, tar_path, manifest)
    status = f"{unit}: fetched {manifest['file_count']} files"
    if stage.is_dir():
        tar_path.unlink(missing_ok=True)
    return status
