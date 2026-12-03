#!/usr/bin/env python3
"""Mirror AM-Bench robot assets into the suite asset dir.

Copies the FA-Hexa ``hexa_scorpion`` URDF + STL meshes from the upstream
mirror (``.efe_stage/ambench-git``, ambench @ 60bf5b7, Apache-2.0) into
``assets/ambench/robots/`` so the runtime robot factory and the world
exporter see a stable, hash-lockable layout. Manual/offline tool (CI
never runs it); upstream stays the fact source.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = (
    ROOT
    / ".efe_stage"
    / "ambench-git"
    / "source"
    / "ambench"
    / "ambench"
    / "assets"
    / "robots"
)
DST = ROOT / "assets" / "ambench" / "robots"


def _balance_base_inertia(urdf: Path) -> None:
    """Fix base_link's triangle-inequality violation (0.198+0.198 < 0.46).

    Genesis' MJCF compiler refuses unbalanced inertia; the base is pinned
    kinematically by the runtime, so an isotropic bump is behavior-free.
    """
    import xml.etree.ElementTree as ET

    tree = ET.parse(urdf)
    for link in tree.getroot().findall("link"):
        if link.get("name") != "base_link":
            continue
        inertia = link.find("inertial/inertia")
        if inertia is None:
            return
        ixx = float(inertia.get("ixx", "0"))
        iyy = float(inertia.get("iyy", "0"))
        izz = float(inertia.get("izz", "0"))
        if ixx + iyy < izz or ixx + izz < iyy or iyy + izz < ixx:
            fixed = max(izz / 2.0, ixx, iyy) * 1.05
            inertia.set("ixx", f"{fixed:.6g}")
            inertia.set("iyy", f"{fixed:.6g}")
    tree.write(urdf, encoding="utf-8", xml_declaration=True)


def main() -> int:
    """Mirror the FA-Hexa URDF + meshes into the suite asset dir."""
    urdf = SRC / "urdf" / "hexa_scorpion.urdf"
    if not urdf.is_file():
        print(f"上游镜像缺失：{urdf}（先拉取 ambench @ 60bf5b7）", file=sys.stderr)
        return 1
    if DST.exists():
        shutil.rmtree(DST)
    shutil.copytree(SRC / "urdf", DST / "urdf")
    _balance_base_inertia(DST / "urdf" / "hexa_scorpion.urdf")
    n = sum(1 for p in DST.rglob("*") if p.is_file())
    print(f"mirrored {n} files -> {DST}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
