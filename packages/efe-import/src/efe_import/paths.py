# Repository root discovery shared by the importer adapters.
#
# The importer is a separate project: it produces artifacts for a consumer
# repository but does not live inside it. The consumer root is therefore an
# explicit input, discovered from EFE_IMPORT_REPO_ROOT or by walking up from
# the current working directory until data/efe is found.

from __future__ import annotations

import os
from pathlib import Path


def discover_repo_root() -> Path:
    # Return the repository that owns the data/efe registry.
    override = os.environ.get("EFE_IMPORT_REPO_ROOT")
    candidates: list[Path] = []
    if override:
        candidates.append(Path(override))
    candidates.append(Path.cwd())
    candidates.extend(Path.cwd().parents)
    for candidate in candidates:
        try:
            resolved = candidate.resolve()
        except OSError:
            continue
        if (resolved / "data" / "efe").is_dir():
            return resolved
    raise RuntimeError(
        "cannot locate the consumer repository (data/efe); run from the " "repository root or set EFE_IMPORT_REPO_ROOT"
    )
