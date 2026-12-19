"""Scene Language upstream script port metadata and explicit integration status."""

from __future__ import annotations

from typing import Any

__version__ = "0.1.0"
__source__ = "genesis-scene-language"
__paper__ = "CVPR 2025"

__all__: list[str] = []

_UNINTEGRATED_EXPORTS = frozenset(
    {
        "SceneGenerator",
        "ProgramExecutor",
        "MitsubaRenderer",
        "MinecraftRenderer",
        "LanguageModelClient",
    }
)


def __getattr__(name: str) -> Any:
    if name in _UNINTEGRATED_EXPORTS:
        raise NotImplementedError(
            f"{name} is not integrated into plugins.predictors.scene_language; "
            "this port currently provides upstream files under core/ rather than "
            "a root-level generator API"
        )
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
