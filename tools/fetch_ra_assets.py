#!/usr/bin/env python3
"""Repo-local, idempotent mirror of the RoboARC EFE suite's upstream assets.

RoboARC (topological puzzles + IKEA assembly) freezes every instance inside
the public OCI image ``ghcr.io/mll-lab-nu/efe:roboarc-<VERSION>`` (the
private HF dataset ``eai-v2-internal/robotangle-assets`` is org-members-only
and unreachable; the image IS the public distribution route, per
tasks/roboarc/README.md "Every image is public"). This tool:

* resolves the image manifest through ghcr.io's anonymous token endpoint
  (``GHCR_TOKEN`` env override; the token is never printed);
* downloads the base layer with a resumable parallel range fetch
  (single connections throttle to ~40 KB/s; 32 ranged streams aggregate
  ~0.8 MB/s; parts resume in ``.efe_stage/ra_parts/``);
* extracts ``opt/robotangle/instances/<base>/`` -> ``data/efe/upstream/
  ra-src/instances/`` and verifies every file against the sha256 pins in
  ``images/roboarc/assets.json`` (the frozen-input lock);
* mirrors the EFE benchmark tooling (``rcb_topogym.py`` / ikea / graders)
  and the task dirs' own files from the EFE stage checkout.

The MuJoCo scene of every instance (``instance_assets/mujoco/scene.xml`` +
meshes) is plain MJCF: Genesis imports it directly (same contract as the
pg/hb/rw world packs).

Usage::

    uv run python tools/fetch_ra_assets.py            # download + extract
    uv run python python tools/fetch_ra_assets.py --verify-only
"""

from __future__ import annotations

import concurrent.futures as cf
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / ".efe_stage"
EFE = STAGE / "mll-lab-nu_embodied-first-exam-git"

UPSTREAM_OUT = ROOT / "data" / "efe" / "upstream"
RA_SRC = UPSTREAM_OUT / "ra-src"
TASKS_OUT = UPSTREAM_OUT / "tasks" / "roboarc"

IMAGE_REPO = "mll-lab-nu/efe"
PARTS = STAGE / "roboarc_parts"          # shared with the .efe_stage downloader
LAYER = STAGE / "roboarc_layer.tar.gz"
MANIFEST = STAGE / "ghcr_manifest.json"  # already resolved

EFE_BENCHMARK_RELS = [
    "rcb_topogym.py",
    "nyx_direct.py",
    "render_bridge.py",
    "sim/server.py",
    "standard/sim/server.py",
    "privileged/grade.py",
    "standard/grade.py",
    "privileged/tests/grade.py",
    "ikea/privileged/environment/rcb_ikea.py",
    "ikea/sim/server.py",
]
_TASK_FILES = (
    "environment/runtime_binding.json",
    "instruction.md",
    "task.toml",
    "README.md",
    "tests/runtime_binding.json",
)


def _log(msg: str) -> None:
    print(f"[fetch-ra] {msg}", flush=True)


def _token() -> str:
    tok = os.environ.get("GHCR_TOKEN", "").strip()
    if tok:
        return tok
    out = subprocess.run(
        [
            "curl", "-sL", "--noproxy", "*",
            f"https://ghcr.io/token?scope=repository:{IMAGE_REPO}:pull",
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return json.loads(out)["token"]


def _image_tag() -> str:
    return f"roboarc-{(EFE / 'images/roboarc/VERSION').read_text().strip()}"


def fetch_manifest(token: str) -> dict:
    """Resolve the linux/amd64 image manifest (cached)."""
    if MANIFEST.is_file():
        return json.loads(MANIFEST.read_text(encoding="utf-8"))
    out = subprocess.run(
        [
            "curl", "-sL", "--noproxy", "*",
            "-H", f"Authorization: Bearer {token}",
            "-H", "Accept: application/vnd.docker.distribution.manifest.v2+json,"
                  "application/vnd.oci.image.index.v1+json,"
                  "application/vnd.docker.distribution.manifest.list.v2+json",
            f"https://ghcr.io/v2/{IMAGE_REPO}/manifests/{_image_tag()}",
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    MANIFEST.write_text(out, encoding="utf-8")
    return json.loads(out)


def _big_layer(manifest: dict) -> tuple[str, int]:
    layers = manifest["layers"]
    big = max(layers, key=lambda layer: int(layer["size"]))
    return big["digest"], int(big["size"])


def download_layer(token: str, workers: int = 32) -> None:
    """Parallel ranged download of the base layer (resumable)."""
    digest, size = _big_layer(fetch_manifest(token))
    if LAYER.is_file() and LAYER.stat().st_size == size:
        _log(f"layer: cached at {LAYER}")
        return
    PARTS.mkdir(parents=True, exist_ok=True)
    base = size // workers

    def chunk_size(i: int) -> int:
        return base + (size % workers if i == workers - 1 else 0)

    def fetch(i: int) -> None:
        part = PARTS / f"part{i:03d}"
        want = chunk_size(i)
        start = i * base
        url = f"https://ghcr.io/v2/{IMAGE_REPO}/blobs/{digest}"
        for attempt in range(100000):
            have = part.stat().st_size if part.is_file() else 0
            if have >= want:
                return
            with part.open("ab") as f:
                p = subprocess.run(
                    [
                        "curl", "-sL", "--noproxy", "*", "--retry", "3",
                        "-H", f"Authorization: Bearer {token}",
                        "-r", f"{start + have}-{start + want - 1}",
                        url,
                    ],
                    stdout=f,
                )
            if p.returncode != 0:
                time.sleep(min(60, 2 * attempt + 1))

    t0 = time.time()
    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(fetch, range(workers)))
    done = sum(p.stat().st_size for p in PARTS.glob("part*"))
    if done != size:
        raise SystemExit(f"layer incomplete: {done}/{size}; rerun to resume")
    with LAYER.open("wb") as out:
        for i in range(workers):
            with (PARTS / f"part{i:03d}").open("rb") as f:
                shutil.copyfileobj(f, out, 1 << 24)
    _log(f"layer: {LAYER.stat().st_size} bytes in {time.time() - t0:.0f}s")


def extract_instances() -> int:
    """Extract /opt/robotangle/instances from the layer into the mirror."""
    target = RA_SRC / "instances"
    marker = target / ".extracted"
    if marker.is_file():
        n = sum(1 for _ in target.rglob("*") if _.is_file())
        _log(f"instances: cached ({n} files)")
        return n
    target.mkdir(parents=True, exist_ok=True)
    _log("instances: extracting from the layer (single streaming pass)...")
    import tarfile

    # the registry's manifest size field understates the blob; the tail is
    # appended during repair so the gzip trailer CRC does not validate -
    # a CRC-verified plain tar (ra_layer.tar) is preferred when present
    source = STAGE / "ra_layer.tar"
    archive = source if source.is_file() else LAYER
    mode = "r:" if source.is_file() else "r:gz"
    prefix = "opt/robotangle/instances/"
    n = 0
    with tarfile.open(archive, mode) as tar:
        for member in tar:
            if not member.isfile() or not member.name.startswith(prefix):
                continue
            rel = member.name[len(prefix):]
            dst = target / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            src = tar.extractfile(member)
            if src is None:
                continue
            with dst.open("wb") as out:
                shutil.copyfileobj(src, out, 1 << 20)
            n += 1
            if n % 2000 == 0:
                _log(f"extract: {n} files")
    marker.write_text("ok", encoding="utf-8")
    _log(f"instances: extracted {n} files -> {target}")
    return n


def verify_pins() -> list[str]:
    """Verify every pinned file's sha256 (images/roboarc/assets.json)."""
    pins = json.loads(
        (EFE / "images" / "roboarc" / "assets.json").read_text(encoding="utf-8")
    )
    files = pins["files"]
    bad = []
    for i, (rel, want) in enumerate(sorted(files.items())):
        path = RA_SRC / "instances" / rel
        if not path.is_file():
            bad.append(f"missing: {rel}")
            continue
        got = hashlib.sha256(path.read_bytes()).hexdigest()
        if got != want:
            bad.append(f"sha256: {rel}")
        if i % 4000 == 0:
            _log(f"verify: {i}/{len(files)}")
    return bad


def mirror_efe_sources() -> None:
    """Mirror the EFE benchmark tooling and the task dirs' own files."""
    bench = EFE / "embodied_first_exam" / "benchmarks" / "roboarc"
    if not bench.is_dir():
        raise SystemExit("sparse-checkout embodied_first_exam/benchmarks/roboarc")
    n = 0
    for rel in EFE_BENCHMARK_RELS:
        src = bench / rel
        if src.is_file():
            dst = RA_SRC / "efe-benchmark" / rel
            if not (dst.exists() and dst.stat().st_size == src.stat().st_size):
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
                n += 1
    tasks = EFE / "tasks" / "roboarc"
    if not tasks.is_dir():
        raise SystemExit("sparse-checkout tasks/roboarc")
    for task_dir in sorted(tasks.iterdir()):
        if not task_dir.is_dir():
            continue
        for rel in _TASK_FILES:
            f = task_dir / rel
            if f.is_file():
                dst = TASKS_OUT / task_dir.name / rel
                if not (dst.exists() and dst.stat().st_size == f.stat().st_size):
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(f, dst)
                    n += 1
    _log(f"efe sources: mirrored {n} files")


def main(argv: list[str] | None = None) -> int:
    """CLI entry point; --verify-only re-checks the pins without downloading."""
    args = argv if argv is not None else sys.argv[1:]
    token = _token()
    if "--verify-only" not in args:
        download_layer(token)
        extract_instances()
        mirror_efe_sources()
    bad = verify_pins()
    if bad:
        print(f"PIN FAILURES ({len(bad)}):", file=sys.stderr)
        for line in bad[:10]:
            print(f"  {line}", file=sys.stderr)
        return 1
    _log("pins: all instance files match images/roboarc/assets.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
