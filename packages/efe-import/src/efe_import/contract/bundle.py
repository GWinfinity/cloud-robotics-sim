"""Deterministic bundle manifests."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any

from .types import BUNDLE_SCHEMA


@dataclass
class BundleManifest:
    """A deterministic description of the artifacts produced for one checkout.

    There is deliberately no wall-clock timestamp.  Reproducible builds must
    produce the same bytes for the same inputs.
    """

    name: str
    importer_version: str
    files: list[dict[str, Any]]
    counts: dict[str, int]
    schema: str = BUNDLE_SCHEMA
    metadata: dict[str, Any] = field(default_factory=dict)
    digest: str = ""

    def canonical_payload(self) -> dict[str, Any]:
        files = sorted(self.files, key=lambda item: str(item.get("path", "")))
        return {
            "schema": self.schema,
            "name": self.name,
            "importer_version": self.importer_version,
            "counts": dict(sorted(self.counts.items())),
            "files": files,
            "metadata": self.metadata,
        }

    def compute_digest(self) -> str:
        payload = json.dumps(self.canonical_payload(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        payload = self.canonical_payload()
        payload["digest"] = self.digest or self.compute_digest()
        return payload
