#!/usr/bin/env python3
"""ARX X5 arm template for the RoboDojo EFE port.

Parses the in-library ``assets_genesis/embodiments/ARX-X5/X5A.urdf`` (the
same description RoboDojo ships as ``Assets/Robots/x5/X5A.urdf`` — verified
byte-equivalent up to XML formatting) into a joint-tree template that
``tools/robodojo_worlds.py`` bakes into whole-world MJCF: per-link pose in
the parent joint frame (URDF origin xyz/rpy -> pos/quat), joint axis/limits,
link inertials and collision mesh file references.

Pure stdlib + numpy; no USD or Genesis imports.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_URDF = ROOT / "assets_genesis" / "embodiments" / "ARX-X5" / "X5A.urdf"

#: Links that carry no physics (fixed camera mounts) are folded into their
#: parent body as visual-only geoms.
_FIXED_VISUAL_LINKS = ("camera_base", "camera")


def _rpy_to_quat_wxyz(rpy: list[float]) -> list[float]:
    """URDF fixed-axis roll/pitch/yaw -> wxyz quaternion."""
    r, p, y = (float(v) for v in rpy)
    cr, sr = np.cos(r / 2), np.sin(r / 2)
    cp, sp = np.cos(p / 2), np.sin(p / 2)
    cy, sy = np.cos(y / 2), np.sin(y / 2)
    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    yq = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy
    return [float(w), float(x), float(yq), float(z)]


def _floats(text: str | None, default: list[float]) -> list[float]:
    """Parse a URDF whitespace-separated float triple."""
    if not text:
        return list(default)
    return [float(v) for v in text.split()]


def _link_inertial(link: ET.Element) -> dict[str, Any]:
    """Extract mass/com/diag-inertia (zeroes when the link has none)."""
    iner = link.find("inertial")
    out = {"mass": 0.0, "com": [0.0, 0.0, 0.0], "diag_inertia": [0.0, 0.0, 0.0]}
    if iner is None:
        return out
    mass = iner.find("mass")
    if mass is not None:
        out["mass"] = float(mass.get("value", 0.0))
    origin = iner.find("origin")
    if origin is not None:
        out["com"] = _floats(origin.get("xyz"), [0.0, 0.0, 0.0])
    inertia = iner.find("inertia")
    if inertia is not None:
        out["diag_inertia"] = [
            float(inertia.get("ixx", 0.0)),
            float(inertia.get("iyy", 0.0)),
            float(inertia.get("izz", 0.0)),
        ]
    return out


def _link_meshes(link: ET.Element, urdf_dir: Path) -> list[dict[str, Any]]:
    """Collision (fallback visual) mesh file references of one link."""
    meshes: list[dict[str, Any]] = []
    for tag, collider in (("collision", True), ("visual", False)):
        for elem in link.findall(tag):
            geo = elem.find("geometry")
            if geo is None or not len(geo):
                continue
            mesh = geo[0]
            if mesh.tag != "mesh" or not mesh.get("filename"):
                continue
            origin = elem.find("origin")
            meshes.append(
                {
                    "file": str((urdf_dir / mesh.get("filename")).resolve()),
                    "collider": collider,
                    "pos": _floats(
                        origin.get("xyz") if origin is not None else None, [0, 0, 0]
                    ),
                    "quat_wxyz": _rpy_to_quat_wxyz(
                        _floats(
                            origin.get("rpy") if origin is not None else None, [0, 0, 0]
                        )
                    ),
                }
            )
    colliders = [m for m in meshes if m["collider"]]
    return colliders or meshes


def load_arm_template(urdf_path: str | Path = DEFAULT_URDF) -> dict[str, Any]:
    """Parse the X5A URDF into the arm template dict.

    Returns ``{"links": {name: {inertial, meshes}}, "tree": [joint nodes]}``
    where each joint node is ``{name, type, child, pos, quat_wxyz, axis,
    limits, children}`` rooted at the joints whose parent is ``base_link``.
    """
    urdf_path = Path(urdf_path)
    tree = ET.parse(urdf_path)
    root = tree.getroot()
    urdf_dir = urdf_path.parent

    links: dict[str, Any] = {}
    for link in root.findall("link"):
        name = link.get("name")
        links[name] = {
            "inertial": _link_inertial(link),
            "meshes": _link_meshes(link, urdf_dir),
            "visual_only": name in _FIXED_VISUAL_LINKS,
        }

    children_of: dict[str, list[ET.Element]] = {}
    child_links: set[str] = set()
    for joint in root.findall("joint"):
        parent_link = joint.find("parent").get("link")
        child_link = joint.find("child").get("link")
        children_of.setdefault(parent_link, []).append(joint)
        child_links.add(child_link)

    # The URDF root link is the one no joint points at (``base_link`` on the
    # X5A, ``panda_link0`` on the Franka).
    root_links = [name for name in children_of if name not in child_links]

    def emit(joint: ET.Element) -> dict[str, Any]:
        origin = joint.find("origin")
        axis = joint.find("axis")
        limit = joint.find("limit")
        child = joint.find("child").get("link")
        node: dict[str, Any] = {
            "name": joint.get("name"),
            "type": joint.get("type"),
            "child": child,
            "pos": _floats(
                origin.get("xyz") if origin is not None else None, [0, 0, 0]
            ),
            "quat_wxyz": _rpy_to_quat_wxyz(
                _floats(origin.get("rpy") if origin is not None else None, [0, 0, 0])
            ),
            "axis": _floats(axis.get("xyz") if axis is not None else None, [0, 0, 1]),
            "limits": (
                [float(limit.get("lower", 0.0)), float(limit.get("upper", 0.0))]
                if limit is not None
                else None
            ),
            "children": [emit(j) for j in children_of.get(child, [])],
        }
        return node

    tree_nodes = [emit(j) for rl in root_links for j in children_of.get(rl, [])]
    return {"links": links, "tree": tree_nodes, "urdf": str(urdf_path)}


if __name__ == "__main__":
    import json
    import sys

    template = load_arm_template(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_URDF)
    n_links = len(template["links"])
    n_joints = sum(1 for _ in str(template["tree"]).split("'name':")) - 1
    print(json.dumps({"links": n_links, "joints": n_joints}, indent=1))
