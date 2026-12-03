"""Resolver adapter registry keyed by suite policy.

The old compiler had one ``_resolve_*`` wrapper per suite.  A suite policy now
names its resolver, and the registry materialises a small adapter.  The three
built-in tabletop resolvers stay in ``compile.py`` for now because they need
the MetaWorld/VLABench MJCF helpers; that is still an adapter boundary, not a
special case in the pipeline.
"""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Protocol

from ...suites import SuiteSpec, load_suite_spec


@dataclass(frozen=True)
class ResolveContext:
    suite: str
    spec: SuiteSpec
    predicates: Mapping[str, Any]
    inventory: Mapping[str, Any]


class ResolverAdapter(Protocol):
    name: str

    def resolve(self, context: ResolveContext) -> dict[str, Any]: ...


@dataclass(frozen=True)
class ModuleSuiteAdapter:
    """Call ``module:function(suite, inventory)``."""

    module: str
    function: str = "resolve_suite"
    name: str = ""

    def resolve(self, context: ResolveContext) -> dict[str, Any]:
        target = importlib.import_module(self.module)
        return getattr(target, self.function)(context.suite, dict(context.inventory))


@dataclass(frozen=True)
class PredicateAdapter:
    """Call ``module:function(predicates)`` for tabletop-style resolvers."""

    module: str
    function: str
    name: str = ""

    def resolve(self, context: ResolveContext) -> dict[str, Any]:
        target = importlib.import_module(self.module)
        return getattr(target, self.function)(dict(context.predicates))


_REGISTRY: dict[str, ResolverAdapter] = {}


def register(suite: str, adapter: ResolverAdapter) -> None:
    _REGISTRY[suite] = adapter


def registered_suites() -> list[str]:
    return sorted(_REGISTRY)


def adapter_from_ref(ref: str) -> ResolverAdapter:
    module, sep, function = ref.partition(":")
    if not sep:
        function = "resolve_suite"
    if module == "efe_import.compile":
        return PredicateAdapter(module, function, name=ref)
    return ModuleSuiteAdapter(module, function, name=ref)


def adapter_for(suite: str, spec: SuiteSpec | None = None) -> ResolverAdapter:
    if suite in _REGISTRY:
        return _REGISTRY[suite]
    policy = spec or load_suite_spec(suite)
    return adapter_from_ref(policy.resolver)


def resolve_suite(
    suite: str,
    predicates: Mapping[str, Any],
    inventory: Mapping[str, Any],
    *,
    spec: SuiteSpec | None = None,
) -> dict[str, Any]:
    policy = spec or load_suite_spec(suite)
    context = ResolveContext(suite=suite, spec=policy, predicates=predicates, inventory=inventory)
    return adapter_for(suite, policy).resolve(context)


register("metaworldplus", PredicateAdapter("efe_import.compile", "resolve_metaworldplus", "metaworldplus"))
register("vlabench", PredicateAdapter("efe_import.compile", "resolve_vlabench", "vlabench"))
register("libero-max", PredicateAdapter("efe_import.compile", "resolve_liberomax", "libero-max"))
register("kinder", ModuleSuiteAdapter("efe_import.resolvers.kinder_resolver", name="kinder"))
register("bigym2", ModuleSuiteAdapter("efe_import.resolvers.bigym2_resolver", name="bigym2"))
register("autobio", ModuleSuiteAdapter("efe_import.resolvers.autobio_resolver", name="autobio"))
for _suite in ("robocasa", "robocasa365", "robocasa-gr1"):
    register(_suite, ModuleSuiteAdapter("efe_import.resolvers.robocasa_resolver", name=_suite))
