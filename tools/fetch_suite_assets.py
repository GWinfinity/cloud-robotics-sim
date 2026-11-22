#!/usr/bin/env python3
"""Idempotently fetch EFE asset packs (COS cache) into the workspace.

Usage::

    uv run python tools/fetch_suite_assets.py --suite kinder
    uv run python tools/fetch_suite_assets.py --all-efe

Each unit is verified against its committed manifest
(``data/efe/packs/efe_<unit>.manifest.json``); only missing/corrupt content is
downloaded from COS and re-verified after extraction.  With
COS_SECRET_ID / COS_SECRET_KEY set the download is signed; public-read buckets
work without credentials.  When a unit is complete this tool is a no-op, so it
is safe to run before test sessions and in CI.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from efe_packs import (  # noqa: E402
    EFE_UNITS,
    PackError,
    ensure_unit,
    units_for_suite,
)


def _all_units() -> list[str]:
    return list(EFE_UNITS)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--suite", action="append", help="EFE suite name")
    group.add_argument("--unit", action="append", help="asset unit under assets/")
    group.add_argument(
        "--all-efe", action="store_true", help="every unit referenced by a suite"
    )
    args = parser.parse_args()

    try:
        if args.suite:
            units: list[str] = []
            for suite in args.suite:
                units.extend(units_for_suite(suite))
        elif args.unit:
            units = args.unit
        else:
            units = _all_units()
    except PackError as error:
        print(error, file=sys.stderr)
        return 2

    root = Path(__file__).resolve().parents[1]
    failed = 0
    for unit in units:
        try:
            print(f"[fetch] {ensure_unit(root, unit)}")
        except PackError as error:
            print(f"[fetch] {unit}: ERROR {error}", file=sys.stderr)
            failed += 1
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
