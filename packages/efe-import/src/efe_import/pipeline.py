"""Deterministic bundle assembly for the import pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from . import __version__
from .contract import BundleManifest, load_bundle_schema, validate_schema
from .golden import sha256_file

BUNDLE_PATTERNS = (
    "configs/tasks/efe/**/*.yaml",
    "data/suites/efe_*.yaml",
    "data/efe/compile/*.yaml",
    "data/efe/tasks/*.json",
    "data/efe/packs/*.manifest.json",
)


def _belongs_to_suite(relative: str, suite: str) -> bool:
    return (
        relative == f"data/suites/efe_{suite}.yaml"
        or relative.startswith(f"configs/tasks/efe/{suite}/")
        or relative
        in {
            f"data/efe/compile/{suite}.yaml",
            f"data/efe/compile/{suite}.predicates.yaml",
            f"data/efe/tasks/{suite}.json",
        }
    )


def bundle_entries(root: Path, suite: str | None = None) -> list[dict[str, Any]]:
    """Return sorted file records for a deterministic artifact manifest."""
    seen: set[str] = set()
    entries: list[dict[str, Any]] = []
    for pattern in BUNDLE_PATTERNS:
        for path in sorted(root.glob(pattern)):
            if not path.is_file():
                continue
            relative = path.relative_to(root).as_posix()
            if suite and not _belongs_to_suite(relative, suite):
                continue
            if relative in seen:
                continue
            seen.add(relative)
            entries.append(
                {
                    "path": relative,
                    "sha256": sha256_file(path),
                    "size": path.stat().st_size,
                }
            )
    entries.sort(key=lambda item: str(item["path"]))
    return entries


def bundle_counts(files: list[dict[str, Any]]) -> dict[str, int]:
    return {
        "task_configs": sum(1 for item in files if str(item["path"]).startswith("configs/tasks/efe/")),
        "suites": sum(1 for item in files if str(item["path"]).startswith("data/suites/efe_")),
        "compile_kbs": sum(1 for item in files if str(item["path"]).startswith("data/efe/compile/")),
        "inventories": sum(1 for item in files if str(item["path"]).startswith("data/efe/tasks/")),
    }


def build_bundle(
    root: Path,
    name: str,
    *,
    suite: str | None = None,
    importer_version: str = __version__,
) -> tuple[BundleManifest, dict[str, Any]]:
    """Build a manifest payload without writing it."""
    files = bundle_entries(root, suite)
    manifest = BundleManifest(
        name=name,
        importer_version=importer_version,
        files=files,
        counts=bundle_counts(files),
        metadata={"format": "consumer-checkout", "suite": suite or "all"},
    )
    payload = manifest.to_dict()
    errors = validate_schema(payload, load_bundle_schema())
    if errors:
        raise ValueError("; ".join(errors))
    return manifest, payload


def write_bundle(
    root: Path,
    out: Path,
    name: str,
    *,
    suite: str | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Write a canonical JSON manifest.  The output contains no timestamps."""
    _manifest, payload = build_bundle(root, name, suite=suite)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{name}.json"
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return path, payload


__all__ = ["BUNDLE_PATTERNS", "build_bundle", "bundle_counts", "bundle_entries", "write_bundle"]
