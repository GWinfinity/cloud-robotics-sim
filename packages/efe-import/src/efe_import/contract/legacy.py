"""Convert legacy compile knowledge bases into TaskIR records."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .ir import TaskIR


def load_legacy_kb(path: str | Path) -> dict[str, Any]:
    """Load one compile knowledge-base YAML file."""
    import yaml

    return yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}


def task_irs_from_kb(suite: str, kb: Mapping[str, Any]) -> list[TaskIR]:
    """Convert every resolved task in a compile KB to TaskIR."""
    from ..suites import SuiteSpecError, load_suite_spec

    try:
        spec = load_suite_spec(suite)
    except SuiteSpecError:
        spec = None
    source = kb.get("source") or {}
    return [
        TaskIR.from_legacy(suite, name, record, source, spec)
        for name, record in sorted((kb.get("tasks") or {}).items())
    ]
