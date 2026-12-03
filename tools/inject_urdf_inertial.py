#!/usr/bin/env python3
"""Inject explicit ``<inertial>`` blocks into a URDF from a YAML parameter file.

Menagerie-grade gold tier requires explicit inertial properties on every
actuated link (see data/embodiments/README.md). Upstream bundles
(e.g. the RoboTwin franka-panda URDF) ship without them; this tool applies a
reviewed parameter file (``data/embodiments/*.yaml``) to a converted URDF.

Behavior:

* Idempotent — an existing ``<inertial>`` on a parameterised link is
  replaced, others are untouched.
* Validating — positive mass, finite origin, positive-definite inertia
  tensor (Sylvester: leading minors > 0); violations abort before writing.
* Total — every parameterised link must exist in the URDF and vice versa;
  a params/URDF link-set mismatch aborts before writing.

Usage::

    uv run python tools/inject_urdf_inertial.py \
        --urdf assets_genesis/embodiments/franka-panda/panda.urdf \
        --params data/embodiments/franka_panda_inertial.yaml
"""

from __future__ import annotations

import argparse
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Mapping

import yaml

_INERTIA_KEYS = ("ixx", "ixy", "ixz", "iyy", "iyz", "izz")


class InertialError(ValueError):
    """A parameter file or URDF failed validation."""


def load_params(path: Path) -> dict[str, dict[str, Any]]:
    """Parse and sanity-check a YAML inertial parameter file."""
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("links"), dict):
        raise InertialError(f"{path}: expected mapping with a 'links' mapping")
    links: dict[str, dict[str, Any]] = {}
    for name, spec in data["links"].items():
        if not isinstance(spec, dict):
            raise InertialError(f"{path}: links.{name} must be a mapping")
        mass = float(spec.get("mass", 0.0))
        if not math.isfinite(mass) or mass <= 0:
            raise InertialError(f"{path}: links.{name}.mass must be positive")
        origin = spec.get("origin") or {}
        xyz = [float(v) for v in origin.get("xyz", [0.0, 0.0, 0.0])]
        if len(xyz) != 3 or not all(math.isfinite(v) for v in xyz):
            raise InertialError(f"{path}: links.{name}.origin.xyz invalid")
        inertia = {k: float(spec.get("inertia", {}).get(k, 0.0)) for k in _INERTIA_KEYS}
        _check_positive_definite(name, inertia)
        links[str(name)] = {"mass": mass, "xyz": xyz, "inertia": inertia}
    if not links:
        raise InertialError(f"{path}: no links parameterised")
    return links


def _check_positive_definite(name: str, i: Mapping[str, float]) -> None:
    """Sylvester's criterion on the symmetric 3x3 inertia tensor."""
    m1 = i["ixx"]
    m2 = i["ixx"] * i["iyy"] - i["ixy"] ** 2
    det = (
        i["ixx"] * (i["iyy"] * i["izz"] - i["iyz"] ** 2)
        - i["ixy"] * (i["ixy"] * i["izz"] - i["iyz"] * i["ixz"])
        + i["ixz"] * (i["ixy"] * i["iyz"] - i["iyy"] * i["ixz"])
    )
    if m1 <= 0 or m2 <= 0 or det <= 0:
        raise InertialError(
            f"links.{name}: inertia tensor not positive definite "
            f"(ixx={m1}, 2x2 minor={m2}, det={det})"
        )


def _inertial_element(spec: Mapping[str, Any]) -> ET.Element:
    """Build the URDF <inertial> element (schema order: origin, mass, inertia)."""
    element = ET.Element("inertial")
    ET.SubElement(
        element,
        "origin",
        {"xyz": " ".join(f"{v:.10g}" for v in spec["xyz"]), "rpy": "0 0 0"},
    )
    ET.SubElement(element, "mass", {"value": f"{spec['mass']:.10g}"})
    ET.SubElement(
        element, "inertia", {k: f"{spec['inertia'][k]:.10g}" for k in _INERTIA_KEYS}
    )
    return element


def _policy_exempt(root: ET.Element, link: ET.Element) -> bool:
    """Links the certification policy does not require inertials for.

    Mirrors ``find_missing_inertial`` in tools/convert_assets.py: the fixed
    root link (never a <child> of any joint) and geometry-less marker links
    (e.g. ``panda_link8``) are exempt.
    """
    if link.find("visual") is None and link.find("collision") is None:
        return True
    children: set[str] = set()
    for joint in root.iter("joint"):
        child = joint.find("child")
        if child is not None and child.get("link"):
            children.add(str(child.get("link")))
    return link.get("name") not in children


def inject_inertial_tree(
    root: ET.Element, params: Mapping[str, dict[str, Any]]
) -> tuple[int, int]:
    """Inject parameters into an in-memory URDF tree.

    Returns ``(injected, replaced)`` counts. Raises on any link-set mismatch:
    every parameterised link must exist, and every non-exempt URDF link must
    be parameterised. Mutations may be partial when raising — callers that
    need atomicity should operate on a fresh parse and only persist on
    success (as :func:`inject_inertial` does).
    """
    links: dict[str, ET.Element] = {}
    for link in root.iter("link"):
        name = link.get("name")
        if name:
            links[name] = link

    unknown = sorted(set(params) - set(links))
    if unknown:
        raise InertialError(f"params reference links absent from URDF: {unknown}")
    uncovered = [
        name
        for name in sorted(set(links) - set(params))
        if not _policy_exempt(root, links[name])
    ]
    if uncovered:
        raise InertialError(
            f"URDF links missing from params (refusing partial coverage): {uncovered}"
        )

    injected = replaced = 0
    for name, spec in params.items():
        link = links[name]
        existing = link.find("inertial")
        element = _inertial_element(spec)
        if existing is not None:
            link[list(link).index(existing)] = element
            replaced += 1
        else:
            link.insert(0, element)  # schema: inertial precedes visual/collision
            injected += 1
    return injected, replaced


def inject_inertial(
    urdf_path: Path, params: Mapping[str, dict[str, Any]]
) -> tuple[int, int]:
    """Inject parameters into ``urdf_path`` in place.

    Returns ``(injected, replaced)`` counts. Aborts without writing on any
    link-set mismatch: every parameterised link must exist, and every
    non-exempt URDF link must be parameterised.
    """
    tree = ET.parse(urdf_path)
    injected, replaced = inject_inertial_tree(tree.getroot(), params)
    ET.indent(tree, space="  ")
    tree.write(urdf_path, encoding="utf-8", xml_declaration=True)
    return injected, replaced


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--urdf", required=True, type=Path, help="target URDF")
    parser.add_argument(
        "--params", required=True, type=Path, help="YAML parameter file"
    )
    args = parser.parse_args(argv)

    try:
        params = load_params(args.params)
        injected, replaced = inject_inertial(args.urdf, params)
    except (InertialError, OSError, ET.ParseError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"{args.urdf}: injected {injected}, replaced {replaced} inertial block(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
