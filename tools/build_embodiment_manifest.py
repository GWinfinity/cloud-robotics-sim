#!/usr/bin/env python3
"""Build the embodiment manifest: the Menagerie-style index for assets_genesis.

The strategic benchmark for the Genesis asset base is MuJoCo Menagerie, not
SimReady Central (see docs/ROBOWITS_GAP_ANALYSIS.md context): a *curated*
embodiment library where every entry passes a published quality bar, not a
bulk package dump. This tool is the index/audit half of that bar.

It reads ``conversion_report.json`` (per-URDF conversion facts: dofs,
missing inertial fields, missing meshes, load status) written when the
RoboTwin embodiments were converted to Genesis, folds in each embodiment
directory's control config (``config.yml``: homestate = keyframe analog,
gripper mimic wiring), and emits ``manifest.json`` with a three-tier
certification per asset:

* ``gold``   — loads, every link carries explicit inertial properties,
  all meshes resolved. The Menagerie-grade bar.
* ``silver`` — loads; inertial gaps confined to cosmetic links
  (camera / base / end-effector marker links outside the actuated chain).
  Usable for scene work; gold not yet claimed.
* ``bronze`` — loads, but actuated links lack inertial properties.
  Physics quality is degraded; do not benchmark against these without
  fixing the URDF.
* ``failed`` — did not load, or meshes are missing. ``--check`` fails.

Usage::

    uv run python tools/build_embodiment_manifest.py            # write manifest
    uv run python tools/build_embodiment_manifest.py --check    # CI gate
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import yaml

logger = logging.getLogger(__name__)

#: Upstream source of the converted embodiments (RoboTwin asset bundle,
#: MIT-licensed — same provenance rule as tools/build_asset_manifest.py).
UPSTREAM_LICENSE = "MIT (RoboTwin upstream)"

#: Cosmetic links: outside the actuated chain, inertial gaps here only block
#: the gold tier, not silver.
_COSMETIC_LINK_RE = re.compile(r"(camera|^base_link$|_base$|^ee_link$)")

_TIER_RANK = {"gold": 3, "silver": 2, "bronze": 1, "failed": 0, "unverified": -1}


def cosmetic_link(name: str) -> bool:
    """True when a link is outside the actuated chain (camera/base/ee)."""
    return bool(_COSMETIC_LINK_RE.search(name))


def asset_tier(record: Mapping[str, Any]) -> str:
    """Certify one converted URDF from its conversion record."""
    if not record.get("load_ok", False) or record.get("missing_meshes"):
        return "failed"
    missing = [str(link) for link in record.get("missing_inertial") or []]
    if not missing:
        return "gold"
    if all(cosmetic_link(link) for link in missing):
        return "silver"
    return "bronze"


def summarize_config(config_path: Path) -> dict[str, Any]:
    """Extract the quality-bar facts we track from an embodiment config.yml."""
    summary: dict[str, Any] = {"present": config_path.is_file()}
    if not summary["present"]:
        return summary
    try:
        data = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        summary["parse_error"] = str(exc)
        return summary
    if isinstance(data, dict):
        summary["has_homestate"] = "homestate" in data
        summary["has_gripper_wiring"] = bool(data.get("gripper_name"))
    return summary


def build_manifest(embodiments_dir: Path) -> dict[str, Any]:
    """Assemble the manifest from the conversion report + per-dir configs."""
    report_path = embodiments_dir / "conversion_report.json"
    if not report_path.is_file():
        raise FileNotFoundError(f"conversion report not found: {report_path}")
    report = json.loads(report_path.read_text(encoding="utf-8"))

    by_dir: dict[str, list[Mapping[str, Any]]] = {}
    for record in report.get("assets", []):
        urdf = str(record.get("urdf", ""))
        top_dir = urdf.split("\\")[0].split("/")[0]
        by_dir.setdefault(top_dir, []).append(record)

    embodiments: list[dict[str, Any]] = []
    warnings: list[str] = []
    totals = {"embodiments": 0, "assets": 0, "failed": 0}
    for counts_key in ("gold", "silver", "bronze", "unverified"):
        totals[counts_key] = 0

    for directory in sorted(p for p in embodiments_dir.iterdir() if p.is_dir()):
        records = by_dir.pop(directory.name, [])
        if not records:
            warnings.append(
                f"{directory.name}: no conversion record "
                f"(unconverted or newly added; run the URDF conversion first)"
            )
            embodiments.append(
                {
                    "name": directory.name,
                    "dir": directory.name,
                    "license": UPSTREAM_LICENSE,
                    "tier": "unverified",
                    "config": summarize_config(directory / "config.yml"),
                    "assets": [],
                }
            )
            totals["unverified"] += 1
            totals["embodiments"] += 1
            continue

        assets = []
        for record in records:
            tier = asset_tier(record)
            assets.append(
                {
                    "urdf": str(record.get("urdf")),
                    "n_dofs": record.get("n_dofs"),
                    "fixed_base": record.get("fixed_base"),
                    "mimic_joints": bool(record.get("mimic_map")),
                    "missing_inertial": list(record.get("missing_inertial") or []),
                    "missing_meshes": list(record.get("missing_meshes") or []),
                    "tier": tier,
                }
            )
            totals["assets"] += 1
            totals[tier] += 1
        embodiment_tier = min(
            (str(a["tier"]) for a in assets), key=lambda t: _TIER_RANK[t]
        )
        embodiments.append(
            {
                "name": directory.name,
                "dir": directory.name,
                "license": UPSTREAM_LICENSE,
                "tier": embodiment_tier,
                "config": summarize_config(directory / "config.yml"),
                "assets": assets,
            }
        )
        totals["embodiments"] += 1

    for orphan in sorted(by_dir):
        warnings.append(f"conversion record without directory: {orphan}")

    return {
        "version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "upstream": "assets/robotwin/embodiments (RoboTwin bundle)",
        "policy": {
            "gold": "load_ok, explicit inertial on every link, meshes resolved",
            "silver": "load_ok; inertial gaps only on cosmetic "
            "(camera/base/ee-marker) links",
            "bronze": "load_ok; actuated links missing inertial properties",
            "failed": "did not load or meshes missing; blocks --check",
        },
        "embodiments": embodiments,
        "totals": totals,
        "warnings": warnings,
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entry point; ``--check`` returns 1 when any asset failed."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--embodiments-dir",
        default="assets_genesis/embodiments",
        help="converted embodiment library root (default: %(default)s)",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="manifest output path (default: <embodiments-dir>/manifest.json)",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="exit 1 if any asset is tier 'failed' (CI certification gate)",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    embodiments_dir = Path(args.embodiments_dir)
    manifest = build_manifest(embodiments_dir)
    out = Path(args.out) if args.out else embodiments_dir / "manifest.json"
    out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    totals = manifest["totals"]
    print(
        f"manifest -> {out} | embodiments={totals['embodiments']} "
        f"assets={totals['assets']} "
        f"gold={totals['gold']} silver={totals['silver']} "
        f"bronze={totals['bronze']} failed={totals['failed']} "
        f"unverified={totals['unverified']}"
    )
    for warning in manifest["warnings"]:
        logger.warning("%s", warning)
    if args.check and totals["failed"]:
        logger.error("certification gate failed: failed assets present")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
