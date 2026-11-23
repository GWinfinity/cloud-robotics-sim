"""Loader shim: the mjlab bridge lives in ``src/cloud_robotics_sim`` so the
Genesis runtime (project venv) and this pinned exporter venv share one
implementation.  Loaded by file path to avoid importing the package (and
its heavy deps) into the exporter venv."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[2] / "src" / "cloud_robotics_sim" / "mjlab_bridge.py"
_spec = importlib.util.spec_from_file_location("crs_mjlab_bridge", _SRC)
if _spec is None or _spec.loader is None:
    raise ImportError(f"cannot load mjlab bridge from {_SRC}")
_module = importlib.util.module_from_spec(_spec)
sys.modules[__name__] = _module
_spec.loader.exec_module(_module)

register = _module.register
load_slot_configs = _module.load_slot_configs
SLOT_CONFIGS = _module.SLOT_CONFIGS
