#!/usr/bin/env python3
"""Pack EFE asset units into staged tarballs + SHA-256 manifests.

Usage::

    uv run python tools/pack_suite_assets.py --suite kinder
    uv run python tools/pack_suite_assets.py --all-efe
    uv run python tools/pack_suite_assets.py --suite kinder --upload

Packing archives ``assets/<unit>/`` into ``.efe_stage/packs/`` and writes a
manifest next to it.  Copy the manifest into ``data/efe/packs/`` and commit it
(the manifest is the verification anchor; tarballs never enter git).
``--upload`` publishes tarball + manifest to the COS bucket (requires
COS_SECRET_ID / COS_SECRET_KEY in the environment).
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from efe_packs import (  # noqa: E402
    EFE_UNITS,
    MANIFEST_DIR,
    PackError,
    manifest_path,
    pack_unit,
    units_for_suite,
    upload_pack,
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
    parser.add_argument(
        "--upload",
        action="store_true",
        help="publish staged packs to COS (needs COS_SECRET_ID/COS_SECRET_KEY)",
    )
    parser.add_argument(
        "--stage",
        default=None,
        help="staging dir for tarballs (default .efe_stage/packs)",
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
    stage = Path(args.stage) if args.stage else None
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    failed = 0
    for unit in units:
        try:
            manifest = pack_unit(root, unit, stage=stage)
        except PackError as error:
            print(f"[pack] {unit}: ERROR {error}", file=sys.stderr)
            failed += 1
            continue
        committed = manifest_path(root, unit)
        staged = (stage or root / ".efe_stage" / "packs") / committed.name
        shutil.copyfile(staged, committed)
        print(
            f"[pack] {unit}: {manifest['tar']} "
            f"({manifest['tar_bytes']} bytes, {manifest['file_count']} files)"
        )
        print(f"[manifest] {committed}")
        if args.upload:
            try:
                keys = upload_pack(root, unit, stage=stage)
            except PackError as error:
                print(f"[upload] {unit}: ERROR {error}", file=sys.stderr)
                failed += 1
                continue
            for key in keys:
                print(f"[upload] cos://{key}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
