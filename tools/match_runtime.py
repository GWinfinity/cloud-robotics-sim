"""Build one Olympics - Match plugin world (used by tools/match_worlds.py).

Mirrors the service boot path (core/serve.py main): assemble env, load the
``RO_PLUGIN`` module exactly like ``core.episode.load_plugin`` (plugin dir
first on sys.path) and build the Match via ``SPORT.build(cfg)`` with
``core.serve.config_from_env``.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def build_match(stage: Path, env: dict[str, str]):
    """Construct the genuine plugin Match for one assembled stage.

    ``stage`` mimics the container root (``stage/srv``, ``stage/opt``).
    Returns (match, sport, format).
    """
    srv = stage / "srv"
    sys.path.insert(0, str(srv))
    from core.episode import load_plugin  # noqa: PLC0415
    from core.serve import config_from_env  # noqa: PLC0415

    plugin = env.get("RO_PLUGIN", "/srv/sport/plugin.py")
    plugin_path = stage / plugin.lstrip("/")
    if not plugin_path.is_file():
        cands = sorted((stage / "srv").rglob("plugin.py"))
        if not cands:
            raise FileNotFoundError(f"plugin.py 缺失: {plugin_path}")
        plugin_path = cands[0]
    sport = load_plugin(str(plugin_path))
    saved = dict(os.environ)
    os.environ.update(env)
    try:
        cfg = config_from_env()
        match = sport.build(cfg)
    finally:
        for k in list(os.environ):
            if k not in saved:
                os.environ.pop(k, None)
        os.environ.update(saved)
    return match, cfg.sport, cfg.format
