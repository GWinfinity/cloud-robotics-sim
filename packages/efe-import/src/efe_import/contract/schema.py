"""Load the JSON Schemas shipped with the contract."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

_DIR = Path(__file__).resolve().parent


def _load(name: str) -> dict[str, Any]:
    return json.loads((_DIR / name).read_text(encoding="utf-8"))


def load_task_schema() -> dict[str, Any]:
    return _load("task-ir.schema.json")


def load_bundle_schema() -> dict[str, Any]:
    return _load("bundle.schema.json")
