"""Deterministic golden hashes for the compiled EFE artifacts.

The baseline is deliberately stored as a plain JSON file with sorted paths and
no timestamps.  ``render`` may be refactored freely as long as the byte
content of every compiled task config and suite file stays unchanged.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

SCHEMA = "efe.golden/v1"
DEFAULT_BASELINE = Path(__file__).resolve().parents[2] / "golden" / "baseline.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _entry(root: Path, path: Path) -> dict[str, Any]:
    return {
        "path": path.relative_to(root).as_posix(),
        "sha256": sha256_file(path),
        "size": path.stat().st_size,
    }


def collect_baseline(root: Path) -> dict[str, Any]:
    """Collect the current compiled artifacts in canonical order."""
    task_paths = sorted(path for path in (root / "configs" / "tasks" / "efe").rglob("*.yaml") if path.is_file())
    suite_paths = sorted(path for path in (root / "data" / "suites").glob("efe_*.yaml") if path.is_file())
    task_configs = [_entry(root, path) for path in task_paths]
    suites = [_entry(root, path) for path in suite_paths]
    task_configs.sort(key=lambda item: item["path"])
    suites.sort(key=lambda item: item["path"])
    digest = hashlib.sha256()
    for entry in (*task_configs, *suites):
        digest.update(entry["path"].encode("utf-8"))
        digest.update(b"\0")
        digest.update(entry["sha256"].encode("ascii"))
        digest.update(b"\n")
    return {
        "schema": SCHEMA,
        "digest": digest.hexdigest(),
        "counts": {
            "task_configs": len(task_configs),
            "suites": len(suites),
        },
        "task_configs": task_configs,
        "suites": suites,
    }


def baseline_text(root: Path) -> str:
    """Return canonical JSON suitable for committing."""
    return json.dumps(collect_baseline(root), indent=2, sort_keys=True) + "\n"


def write_baseline(root: Path, out_path: Path = DEFAULT_BASELINE) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(baseline_text(root), encoding="utf-8", newline="\n")
    return out_path


def load_baseline(path: Path = DEFAULT_BASELINE) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _diff_group(label: str, expected: list[dict[str, Any]], actual: list[dict[str, Any]]) -> list[str]:
    errors: list[str] = []
    expected_paths = [str(item.get("path")) for item in expected]
    if expected_paths != sorted(expected_paths):
        errors.append(f"{label}: baseline entries are not sorted")
    if len(expected_paths) != len(set(expected_paths)):
        errors.append(f"{label}: baseline contains duplicate paths")
    expected_map = {str(item.get("path")): item for item in expected}
    actual_map = {str(item.get("path")): item for item in actual}
    for path in sorted(expected_map.keys() - actual_map.keys()):
        errors.append(f"{label}: missing {path}")
    for path in sorted(actual_map.keys() - expected_map.keys()):
        errors.append(f"{label}: unexpected {path}")
    for path in sorted(expected_map.keys() & actual_map.keys()):
        want = expected_map[path]
        got = actual_map[path]
        if want.get("sha256") != got.get("sha256"):
            errors.append(f"{label}: changed {path} ({want.get('sha256')} -> {got.get('sha256')})")
        if want.get("size") != got.get("size"):
            errors.append(f"{label}: size changed {path} ({want.get('size')} -> {got.get('size')})")
    return errors


def verify_baseline(root: Path, baseline: dict[str, Any]) -> list[str]:
    """Return every drift between the committed baseline and the checkout."""
    errors: list[str] = []
    if baseline.get("schema") != SCHEMA:
        return [f"unsupported golden schema {baseline.get('schema')!r}"]
    actual = collect_baseline(root)
    counts = baseline.get("counts") or {}
    for key in ("task_configs", "suites"):
        if counts.get(key) != actual["counts"][key]:
            errors.append(f"counts.{key}: baseline={counts.get(key)} actual={actual['counts'][key]}")
    errors.extend(_diff_group("task_configs", baseline.get("task_configs") or [], actual["task_configs"]))
    errors.extend(_diff_group("suites", baseline.get("suites") or [], actual["suites"]))
    if baseline.get("digest") != actual["digest"]:
        errors.append(f"digest: baseline={baseline.get('digest')} actual={actual['digest']}")
    return errors
