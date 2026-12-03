"""Golden-baseline gates for the 897 task configs and 30 suite files."""

from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
os.environ.setdefault("EFE_IMPORT_REPO_ROOT", str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from efe_import.golden import DEFAULT_BASELINE, collect_baseline, load_baseline, verify_baseline  # noqa: E402


def test_baseline_has_the_expected_artifact_counts() -> None:
    baseline = collect_baseline(REPO_ROOT)
    assert baseline["counts"] == {"task_configs": 897, "suites": 30}
    assert len(baseline["task_configs"]) == 897
    assert len(baseline["suites"]) == 30


def test_committed_baseline_is_in_sync() -> None:
    assert DEFAULT_BASELINE.is_file()
    assert verify_baseline(REPO_ROOT, load_baseline(DEFAULT_BASELINE)) == []
