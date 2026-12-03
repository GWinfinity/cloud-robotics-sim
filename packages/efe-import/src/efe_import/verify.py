"""Verification helpers shared by the CLI and tests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .contract import BundleManifest, load_bundle_schema, load_legacy_kb, task_irs_from_kb, validate_schema
from .golden import DEFAULT_BASELINE, load_baseline, verify_baseline
from .paths import discover_repo_root


def _compile_kb_files(root: Path, suite: str | None = None) -> list[Path]:
    if suite:
        return [root / "data" / "efe" / "compile" / f"{suite}.yaml"]
    compile_dir = root / "data" / "efe" / "compile"
    return sorted(path for path in compile_dir.glob("*.yaml") if not path.name.endswith(".predicates.yaml"))


def verify_golden(root: Path, baseline_path: Path = DEFAULT_BASELINE) -> list[str]:
    if not baseline_path.is_file():
        return [f"golden baseline missing: {baseline_path}"]
    return verify_baseline(root, load_baseline(baseline_path))


def verify_contracts(root: Path, suite: str | None = None) -> list[str]:
    errors: list[str] = []
    for path in _compile_kb_files(root, suite):
        for task in task_irs_from_kb(path.stem, load_legacy_kb(path)):
            for error in task.validate() + task.schema_errors():
                errors.append(f"{task.id}: {error}")
    return errors


def verify_bundle_payload(payload: dict[str, Any]) -> list[str]:
    errors = validate_schema(payload, load_bundle_schema())
    if errors:
        return errors
    files = payload.get("files") or []
    paths = [str(item.get("path", "")) for item in files]
    if paths != sorted(paths):
        errors.append("bundle files are not sorted")
    if len(paths) != len(set(paths)):
        errors.append("bundle contains duplicate paths")
    manifest = BundleManifest(
        name=str(payload["name"]),
        importer_version=str(payload["importer_version"]),
        files=list(files),
        counts=dict(payload.get("counts") or {}),
        schema=str(payload["schema"]),
        metadata=dict(payload.get("metadata") or {}),
        digest=str(payload.get("digest") or ""),
    )
    actual = manifest.compute_digest()
    if payload.get("digest") != actual:
        errors.append(f"bundle digest mismatch: manifest={payload.get('digest')} computed={actual}")
    return errors


def verify_bundle(path: Path) -> list[str]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return [f"cannot read bundle {path}: {exc}"]
    if not isinstance(payload, dict):
        return [f"bundle {path} must contain a JSON object"]
    return verify_bundle_payload(payload)


def verify_all(
    *,
    root: Path | None = None,
    golden: bool = False,
    contract: bool = False,
    suite: str | None = None,
    baseline_path: Path = DEFAULT_BASELINE,
    bundle_path: Path | None = None,
) -> list[str]:
    repo = root or discover_repo_root()
    errors: list[str] = []
    if golden:
        errors.extend(verify_golden(repo, baseline_path))
    if contract:
        errors.extend(verify_contracts(repo, suite))
    if bundle_path is not None:
        errors.extend(verify_bundle(bundle_path))
    return errors


__all__ = [
    "verify_all",
    "verify_bundle",
    "verify_bundle_payload",
    "verify_contracts",
    "verify_golden",
]
