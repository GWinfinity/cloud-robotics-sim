"""Suite policy declarations (one small YAML per suite)."""

from __future__ import annotations

from .spec import SuiteSpec, SuiteSpecError, load_all_specs, load_suite_spec, suite_spec_paths

__all__ = ["SuiteSpec", "SuiteSpecError", "load_all_specs", "load_suite_spec", "suite_spec_paths"]
