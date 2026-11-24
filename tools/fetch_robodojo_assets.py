#!/usr/bin/env python3
"""Fetch the RoboDojo object assets referenced by the 54 mirrored instances.

The EFE robodojo tasks freeze RoboDojo's evaluation layouts into each
``instance.json``; every layout entry names an object by
``(kind, category, category_idx)`` which maps to
``Assets/Object/RoboDojo/<Kind>/<category>/<idx:05d>/`` in the Hugging Face
dataset ``RoboDojo-Benchmark/RoboDojo`` at the image recipe's pinned revision
(Apache-2.0, anonymous). Files are pulled through hf-mirror.com (the same
channel as ``fetch_yamlab_objects.py``) with LFS sha256 verification when the
tree API exposes an oid.

Everything lands under ``assets/robodojo/objects/<Kind>/<category>/<idx>/``
so the world builder can resolve geometry offline. The 41 GB bulk of the
dataset (Traj demonstrations, Room/Background HDRs) is *not* fetched: rooms
and backgrounds are visual-only and the frozen layouts already carry the
object poses.

Usage: ``uv run python tools/fetch_robodojo_assets.py`` (idempotent).
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).absolute().parents[1]  # no resolve(): junction-safe
INSTANCES = ROOT / "data" / "efe" / "upstream" / "tasks" / "robodojo"
OUT = ROOT / "assets" / "robodojo" / "objects"
MANIFEST = ROOT / "assets" / "robodojo" / "fetch_manifest.json"

REVISION = "35efbc7dedfdbeeb6e95fb749bd885d73d483e41"
REPO = "RoboDojo-Benchmark/RoboDojo"
API = f"https://hf-mirror.com/api/datasets/{REPO}/tree/{REVISION}"
RESOLVE = f"https://hf-mirror.com/datasets/{REPO}/resolve/{REVISION}"

#: Layout sections that reference downloadable object assets.
ASSET_KINDS = ("Rigid", "Geometry", "Articulation", "Dynamic", "Fluid", "Garment")

#: Download order: Phase-1 world building needs Rigid + Geometry first; the
#: big Dynamic/Fluid/Garment files (conveyor, liquids, cloth) come last.
FETCH_ORDER = ("Rigid", "Geometry", "Articulation", "Fluid", "Garment", "Dynamic")


def log(msg: str) -> None:
    """Timestamped progress line."""
    print(f"[fetch-robodojo] {msg}", flush=True)


def collect_wanted() -> dict[str, set[tuple[str, int]]]:
    """Scan mirrored instances for {(kind): {(category, category_idx)}}."""
    wanted: dict[str, set[tuple[str, int]]] = {k: set() for k in ASSET_KINDS}
    for inst_path in sorted(INSTANCES.glob("*-standard/environment/sim/instance.json")):
        inst = json.loads(inst_path.read_text(encoding="utf-8"))
        for kind in ASSET_KINDS:
            for cat, objs in (inst.get("layout", {}).get(kind) or {}).items():
                for obj in objs:
                    wanted[kind].add((cat, int(obj.get("category_idx", 0))))
    return wanted


def list_files(repo_path: str) -> list[dict] | None:
    """Recursive tree listing of one dataset folder (path, size, lfs oid).

    Returns ``None`` after repeated transient failures so the caller records
    a miss and continues instead of aborting the whole run.
    """
    url = f"{API}/{repo_path}?recursive=1"
    for attempt in range(8):
        r = subprocess.run(
            ["curl", "-sfL", "--noproxy", "*", "--max-time", "60", url],
            capture_output=True,
            text=True,
        )
        if r.returncode == 0:
            try:
                entries = json.loads(r.stdout)
            except ValueError:
                entries = None
            if isinstance(entries, list):
                return [e for e in entries if e.get("type") == "file"]
        time.sleep(2 + attempt * 3)
    return None


def sha256_of(path: Path) -> str:
    """Hex SHA-256 of one file, streamed in 1 MiB chunks."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path, size: int | None, oid: str | None) -> bool:
    """Resume-aware download; verifies LFS sha256 when the API gave one."""
    if dest.is_file() and dest.stat().st_size > 0:
        if oid and sha256_of(dest) == oid:
            return True
        if not oid and (size is None or dest.stat().st_size == size):
            return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(6):
        r = subprocess.run(
            [
                "curl",
                "-sfL",
                "-C",
                "-",
                "--noproxy",
                "*",
                "--max-time",
                "600",
                "-o",
                str(dest),
                url,
            ],
            capture_output=True,
        )
        if r.returncode == 0 and dest.is_file() and dest.stat().st_size > 0:
            if oid and sha256_of(dest) != oid:
                log(f"  sha mismatch {dest.name}, retrying")
                dest.unlink()
            elif size is not None and dest.stat().st_size != size:
                log(f"  size mismatch {dest.name}, retrying")
                dest.unlink()
            else:
                return True
        time.sleep(2 + attempt * 3)
    if dest.is_file() and dest.stat().st_size == 0:
        dest.unlink()
    return False


def main() -> int:
    """Fetch every referenced object instance; write the fetch manifest."""
    wanted = collect_wanted()
    n_inst = sum(len(v) for v in wanted.values())
    log(
        "wanted: "
        + ", ".join(f"{k}={len(v)}" for k, v in sorted(wanted.items()))
        + f" ({n_inst} instances)"
    )
    ok = miss = 0
    missing: list[str] = []
    manifest: dict[str, dict[str, str]] = {}
    for kind in FETCH_ORDER:
        cats = wanted.get(kind) or set()
        for cat, idx in sorted(cats):
            repo_dir = f"Assets/Object/RoboDojo/{kind}/{cat}/{idx:05d}"
            dest_dir = OUT / kind / cat / f"{idx:05d}"
            files = list_files(repo_dir)
            if not files:
                miss += 1
                missing.append(repo_dir)
                log(f"MISS dir {repo_dir}")
                continue
            for entry in files:
                rel = entry["path"].removeprefix(repo_dir + "/")
                lfs = entry.get("lfs") or {}
                dest = dest_dir / rel
                url = f"{RESOLVE}/{entry['path']}"
                if download(url, dest, entry.get("size"), lfs.get("oid")):
                    ok += 1
                    manifest[str(dest.relative_to(ROOT))] = {
                        "source": entry["path"],
                        "sha256": lfs.get("oid") or sha256_of(dest),
                    }
                else:
                    miss += 1
                    missing.append(f"{repo_dir}/{rel}")
                    log(f"MISS {repo_dir}/{rel}")
            log(f"{kind}/{cat}/{idx:05d}: {len(files)} files")
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(
        json.dumps(manifest, indent=1, sort_keys=True) + "\n", encoding="utf-8"
    )
    log(f"ok={ok} miss={miss} -> {OUT.relative_to(ROOT)}")
    for m in missing:
        log(f"MISS {m}")
    return 0 if not miss else 1


if __name__ == "__main__":
    sys.exit(main())
