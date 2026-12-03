"""Source/resolver adapters."""

from __future__ import annotations

from .registry import (
    ModuleSuiteAdapter,
    PredicateAdapter,
    ResolveContext,
    ResolverAdapter,
    adapter_for,
    adapter_from_ref,
    register,
    registered_suites,
    resolve_suite,
)

__all__ = [
    "ModuleSuiteAdapter",
    "PredicateAdapter",
    "ResolveContext",
    "ResolverAdapter",
    "adapter_for",
    "adapter_from_ref",
    "register",
    "registered_suites",
    "resolve_suite",
]
