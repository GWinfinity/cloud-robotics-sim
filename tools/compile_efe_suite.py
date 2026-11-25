#!/usr/bin/env python3
"""Compile an EFE suite's tasks into schema v1 task configs.

An EFE suite port is data, not code, wherever possible: this tool renders one
``configs/tasks/efe/<suite>/<task>.yaml`` per EFE task (plus a
``data/suites/efe_<suite>.yaml`` aggregate) from three committed inputs:

* the task inventory ``data/efe/tasks/<suite>.json`` (names, modes, budgets —
  generated from the upstream snapshot by ``tools/fetch_efe_inventory.py``);
* the suite knowledge base ``data/efe/compile/<suite>.yaml`` — one resolved
  record per task: robot, scene, success spec, assets, init ranges, EFE
  metadata. For MJCF-backed suites the KB is produced by ``--resolve`` from
  the curated predicate table (``data/efe/compile/<suite>.predicates.yaml``)
  plus the upstream model files under ``assets/``;
* the schema v1 contract of ``core/task_loader.py``.

``--check`` re-renders and diffs, making compiled configs CI-gated artifacts
(same pattern as the registry/embodiment manifest tools).

Usage::

    uv run python tools/compile_efe_suite.py --suite metaworldplus --resolve
    uv run python tools/compile_efe_suite.py --suite metaworldplus
    uv run python tools/compile_efe_suite.py --suite metaworldplus --check
"""

from __future__ import annotations

import argparse
import difflib
import json
import logging
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
import yaml

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_EFE = REPO_ROOT / "data" / "efe"
COMPILE_DIR = DATA_EFE / "compile"
CONFIGS_OUT = REPO_ROOT / "configs" / "tasks" / "efe"
SUITES_OUT = REPO_ROOT / "data" / "suites"

EFAIL = "EFE 迁移编译物（{suite}）；由 tools/compile_efe_suite.py 生成，--check 门禁。"


def exclusion_reasons(suite: str) -> dict[str, str]:
    """Return the permanent exclusion reasons for one suite.

    ``data/efe/exclusions.yaml`` is the single decision record shared with
    ``tools/check_efe_execution_scope.py``. Excluded tasks are kept out of
    the compile knowledge base entirely and only explain inventory gaps.
    """
    path = DATA_EFE / "exclusions.yaml"
    if not path.is_file():
        return {}
    manifest = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    for record in manifest.get("suites") or []:
        if record.get("suite") != suite:
            continue
        reason = str(record.get("reason") or "excluded by embodiment gate")
        return {str(name): reason for name in record.get("tasks") or []}
    return {}


# ---------------------------------------------------------------------------
# MetaWorld+ resolver: curated predicate table + env MJCF -> resolved KB
# ---------------------------------------------------------------------------

MW_ENV_XML = {
    # env name -> (xml filename under assets/metaworld/envs/assets/sawyer_xyz,
    #              goal body name in the xml)
}


def _mw_xml_dir() -> Path:
    return REPO_ROOT / "assets" / "metaworld" / "envs" / "assets"


def _load_mjcf_inlined(xml_path: Path, _depth: int = 0) -> ET.Element:
    """Parse an MJCF file with ``<include>`` files spliced in (cycle-guarded)."""
    if _depth > 8:
        raise ValueError(f"MJCF include depth exceeded at {xml_path}")
    tree = ET.parse(xml_path)
    root = tree.getroot()
    _splice_includes(root, xml_path.parent, _depth)
    return root


def _splice_includes(element: ET.Element, base_dir: Path, depth: int) -> None:
    """Replace every ``<include>`` child with the included root's children.

    Spliced subtrees are tagged with ``_include_src`` so the resolver can
    tell task bodies from the robot model (``xyz_base.xml``) bodies.
    """
    for child in list(element):
        if child.tag == "include":
            rel = child.get("file")
            included_path = (base_dir / rel).resolve() if rel else None
            if included_path is None or not included_path.is_file():
                element.remove(child)
                continue
            included = _load_mjcf_inlined(included_path, depth + 1)
            idx = list(element).index(child)
            element.remove(child)
            for offset, grandchild in enumerate(list(included)):
                grandchild.set("_include_src", rel)
                element.insert(idx + offset, grandchild)
        else:
            _splice_includes(child, base_dir, depth)


def _quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product of two wxyz quaternions."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ]
    )


def _quat_rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate vector ``v`` by wxyz quaternion ``q``."""
    w, x, y, z = q
    u = np.array([x, y, z])
    return v + 2.0 * np.cross(u, np.cross(u, v) + w * v)


def resolve_mjcf(xml_path: Path) -> dict[str, Any]:
    """Resolve an env MJCF into world-frame bodies and sites.

    Returns ``{"bodies": {name: {...}}, "sites": {name: [x, y, z]}}`` where
    each body records its world position, geom description and whether it is
    movable (free joint or a mechanism slider like MetaWorld's buttons).
    Fixture composition (nested bodies, quaternions, includes) is honoured.
    """
    root = _load_mjcf_inlined(xml_path)
    bodies: dict[str, dict[str, Any]] = {}
    sites: dict[str, list[float]] = {}

    def walk(
        element: ET.Element,
        base_pos: np.ndarray,
        base_quat: np.ndarray,
        include_src: str | None = None,
    ) -> None:
        for child in list(element):
            if child.tag == "site" and include_src is None:
                # worldbody-level sites (MetaWorld goal markers) carry the
                # current base transform directly.
                spos = np.array(
                    [float(v) for v in (child.get("pos") or "0 0 0").split()]
                )
                sites[child.get("name")] = [
                    round(float(v), 4) for v in base_pos + _quat_rotate(base_quat, spos)
                ]
            if child.tag == "body":
                src = child.get("_include_src", include_src)
                local = np.array(
                    [float(v) for v in (child.get("pos") or "0 0 0").split()]
                )
                quat = np.array(
                    [float(v) for v in (child.get("quat") or "1 0 0 0").split()]
                )
                world = base_pos + _quat_rotate(base_quat, local)
                world_quat = _quat_mul(base_quat, quat)
                name = child.get("name") or f"body_{len(bodies)}"
                jointed = (
                    child.find("freejoint") is not None
                    or child.find("joint") is not None
                )
                is_robot = src is not None and "xyz_base" in src
                geom = child.find("geom")
                bodies[name] = {
                    "world_pos": [round(float(v), 4) for v in world],
                    "geom_type": (
                        geom.get("type", "sphere") if geom is not None else "sphere"
                    ),
                    "size": (
                        [float(v) for v in (geom.get("size") or "0.02").split()]
                        if geom is not None
                        else [0.02]
                    ),
                    "rgba": (
                        [float(v) for v in (geom.get("rgba") or "1 0 0 1").split()]
                        if geom is not None
                        else [1.0, 0.0, 0.0, 1.0]
                    ),
                    "movable": jointed and not is_robot,
                }
                for site in child.findall("site"):
                    spos = np.array(
                        [float(v) for v in (site.get("pos") or "0 0 0").split()]
                    )
                    sites[site.get("name")] = [
                        round(float(v), 4)
                        for v in world + _quat_rotate(world_quat, spos)
                    ]
                walk(child, world, world_quat, src)

    for worldbody in root.iter("worldbody"):
        walk(worldbody, np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0]))
    return {"bodies": bodies, "sites": sites}


def parse_mjcf_objects(xml_path: Path) -> dict[str, dict[str, Any]]:
    """Movable bodies of an env MJCF (free or slide-jointed), world frame."""
    resolved = resolve_mjcf(xml_path)
    return {
        name: {**body, "pos": body["world_pos"]}
        for name, body in resolved["bodies"].items()
        if body["movable"]
    }


def parse_mjcf_sites(xml_path: Path) -> dict[str, list[float]]:
    """Named sites of an env MJCF in world coordinates."""
    return resolve_mjcf(xml_path)["sites"]


def resolve_metaworldplus(predicates: dict[str, Any]) -> dict[str, Any]:
    """Build the resolved knowledge base for MetaWorld+ from env MJCFs.

    Entries marked ``pending: true`` (predicate sentence not yet mirrored
    from upstream) are recorded in ``pending_tasks`` and skipped; the
    inventory gate accounts for them explicitly.
    """
    xml_dir = _mw_xml_dir() / "sawyer_xyz"
    table = predicates["envs"]
    tasks: dict[str, Any] = {}
    pending: list[str] = []
    for env_name, spec in table.items():
        if spec.get("pending"):
            pending.append(f"metaworldplus-{env_name}-i00")
            continue
        xml_file = spec.get("xml", f"sawyer_{env_name}.xml")
        xml_path = xml_dir / xml_file
        if not xml_path.is_file():
            logger.warning("metaworld+ env XML missing: %s", xml_path)
            pending.append(f"metaworldplus-{env_name}-i00")
            continue
        objects = parse_mjcf_objects(xml_path)
        sites = parse_mjcf_sites(xml_path)
        resolved = resolve_mjcf(xml_path)
        goal_body = spec.get("object")
        obj = objects.get(goal_body) if goal_body else None
        if goal_body is not None and obj is None:
            # Mechanism envs teleport bodies that carry no joint in the XML
            # (door/window/lever outer bodies): rebuild them as dynamic
            # entities tracking the same pose semantics.
            candidate = resolved["bodies"].get(goal_body)
            if candidate is not None:
                obj = {**candidate, "pos": candidate["world_pos"]}
            else:
                logger.warning(
                    "metaworld+ %s: object %r not found in %s",
                    env_name,
                    goal_body,
                    xml_file,
                )
        target = None
        if spec.get("goal_site"):
            target = sites.get(spec["goal_site"])
        elif spec.get("goal_body"):
            body_info = resolved["bodies"].get(spec["goal_body"])
            if body_info is not None:
                target = body_info["world_pos"]

        success = json.loads(json.dumps(spec["success"]))  # deep copy
        params = success.get("params", {})
        if spec.get("point") and params.get("offset") is None:
            point_world = sites.get(spec["point"])
            body_world = (obj or {}).get("pos")
            if point_world is not None and body_world is not None:
                params["offset"] = [
                    round(p - b, 4) for p, b in zip(point_world, body_world)
                ]
        if params.get("target_position") == "from_site":
            if target is None:
                raise SystemExit(
                    f"metaworldplus/{env_name}: success needs the goal site, "
                    f"but {xml_file} has none"
                )
            resolved = [round(float(v), 4) for v in target]
            for axis, value in (spec.get("target_override") or {}).items():
                resolved["xyz".index(axis)] = float(value)
            params["target_position"] = resolved
        elif "region" in params and params["region"] is None:
            if target is None:
                raise SystemExit(
                    f"metaworldplus/{env_name}: region needs the goal site"
                )
            cx, cy, cz = (float(v) for v in target)
            half = spec.get("goal_half_size", 0.05)
            params["region"] = [
                round(cx - half, 4),
                round(cx + half, 4),
                round(cy - half, 4),
                round(cy + half, 4),
                round(cz - half, 4),
                round(cz + half, 4),
            ]
        assets = []
        if obj is not None:
            shape_map = {"box": "box", "cylinder": "cylinder", "sphere": "sphere"}
            position = spec.get("init_override", obj["pos"])
            asset = {
                "name": goal_body,
                "shape_type": shape_map.get(obj["geom_type"], "sphere"),
                "size": obj["size"][:3],
                "position": position,
                "color": obj["rgba"],
                "mass": 0.75,
                "static": False,
                "friction": 1.0,
            }
            yaw_deg = spec.get("init_yaw_deg")
            if yaw_deg is not None:
                import math

                half = math.radians(float(yaw_deg)) / 2.0
                asset["orientation"] = [
                    round(math.cos(half), 6),
                    0.0,
                    0.0,
                    round(math.sin(half), 6),
                ]
            assets.append(asset)
        for extra in spec.get("extra_entities") or []:
            assets.append(
                {
                    "name": extra["name"],
                    "shape_type": extra.get("shape_type", "box"),
                    "size": extra.get("size", [0.02, 0.02, 0.02]),
                    "position": extra["position"],
                    "color": extra.get("color", [0.7, 0.7, 0.7, 1.0]),
                    "mass": extra.get("mass", 0.2),
                    "static": False,
                    "friction": 1.0,
                }
            )
        task_key = f"metaworldplus-{env_name}-i00"
        tasks[task_key] = {
            "family": f"metaworld/{env_name}",
            "goal": spec["goal"],
            "robot": "sawyer",
            "scene": "efe_tabletop",
            "task_type": "efe_static",
            "assets_task_relevant": assets,
            "success": success,
            "max_episode_steps": spec.get("max_episode_steps", 500),
            "efe": {"fidelity": "spec", "notes": spec.get("notes", "")},
        }
    return {
        "suite": "metaworldplus",
        "robot": "sawyer",
        "scene": "efe_tabletop",
        "source": predicates.get("source", {}),
        "pending_tasks": sorted(pending),
        "tasks": tasks,
    }


# ---------------------------------------------------------------------------
# VLABench resolver: frozen instance.json + component MJCF -> resolved KB
# ---------------------------------------------------------------------------

VLB_MIRROR = REPO_ROOT / "assets" / "vlabench"
VLB_INSTANCES = DATA_EFE / "upstream" / "tasks" / "vlabench"


def _vlb_worldbody_sites(
    xml_path: Path, names: tuple[str, ...]
) -> dict[str, list[float]]:
    """Local offsets of named sites that are direct ``worldbody`` children."""
    root = _load_mjcf_inlined(xml_path)
    found: dict[str, list[float]] = {}
    for worldbody in root.iter("worldbody"):
        for site in worldbody.findall("site"):
            name = site.get("name")
            if name in names:
                found[name] = [
                    round(float(v), 6) for v in (site.get("pos") or "0 0 0").split()
                ]
    return found


def _vlb_group_sites(xml_path: Path, group: str) -> dict[str, list[float]]:
    """Model-frame positions of sites with ``group`` set (transform-aware).

    Container keypoint sites (group="3") define the containment bbox upstream
    (``Entity.key_sites``); sites under positioned sub-bodies are transformed
    by the body chain. ``group`` may come from a site ``class=`` default
    (``dclass="keypoint"`` → ``<default class="keypoint"><site group="3">``),
    so defaults are resolved before filtering.
    """
    root = _load_mjcf_inlined(xml_path)
    defaults: dict[str, str] = {}
    for default_class in root.iter("default"):
        cls = default_class.get("class")
        if cls is None:
            continue
        site_default = default_class.find("site")
        if site_default is not None and site_default.get("group"):
            defaults[cls] = site_default.get("group")

    def site_group(site: ET.Element) -> str | None:
        if site.get("group"):
            return site.get("group")
        cls = site.get("class") or site.get("dclass")
        return defaults.get(cls) if cls else None

    found: dict[str, list[float]] = {}

    def walk(element: ET.Element, base_pos: np.ndarray, base_quat: np.ndarray) -> None:
        for child in list(element):
            if child.tag == "site" and site_group(child) == group:
                spos = np.array(
                    [float(v) for v in (child.get("pos") or "0 0 0").split()]
                )
                found[child.get("name") or f"site_{len(found)}"] = [
                    round(float(v), 6) for v in base_pos + _quat_rotate(base_quat, spos)
                ]
            if child.tag == "body":
                local = np.array(
                    [float(v) for v in (child.get("pos") or "0 0 0").split()]
                )
                quat = np.array(
                    [float(v) for v in (child.get("quat") or "1 0 0 0").split()]
                )
                world = base_pos + _quat_rotate(base_quat, local)
                world_quat = _quat_mul(base_quat, quat)
                walk(child, world, world_quat)

    for worldbody in root.iter("worldbody"):
        walk(worldbody, np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0]))
    return found


def _euler_xyz_to_quat(euler: list[float]) -> list[float]:
    """Extrinsic XYZ euler radians (MuJoCo ``eulerseq`` default) to wxyz quat."""
    axes = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))

    def axis_quat(axis: tuple[float, float, float], angle: float) -> np.ndarray:
        half = angle / 2.0
        return np.array([np.cos(half), *(np.sin(half) * np.asarray(axis))], dtype=float)

    qx, qy, qz = (axis_quat(a, e) for a, e in zip(axes, euler))
    q = _quat_mul(qz, _quat_mul(qy, qx))
    return [round(float(v), 6) for v in q]


def _vlb_orientation(value: Any, task_label: str, entity: str) -> list[float]:
    """Normalise an instance orientation to wxyz (4-vec pass-through)."""
    vals = [float(v) for v in (value if value is not None else [1.0, 0.0, 0.0, 0.0])]
    if len(vals) == 4:
        return vals
    if len(vals) == 3:
        return _euler_xyz_to_quat(vals)
    raise SystemExit(
        f"{task_label}: orientation of {entity!r} must have 3 (euler xyz) or "
        f"4 (wxyz quat) numbers, got {vals}"
    )


def _vlb_body_positions(xml_path: Path) -> dict[str, list[float]]:
    """Model-frame positions of all named bodies (pos chain, quat-aware)."""
    root = _load_mjcf_inlined(xml_path)
    positions: dict[str, list[float]] = {}

    def walk(element: ET.Element, base_pos: np.ndarray, base_quat: np.ndarray) -> None:
        for child in list(element):
            if child.tag != "body":
                continue
            local = np.array([float(v) for v in (child.get("pos") or "0 0 0").split()])
            quat = np.array(
                [float(v) for v in (child.get("quat") or "1 0 0 0").split()]
            )
            world = base_pos + _quat_rotate(base_quat, local)
            world_quat = _quat_mul(base_quat, quat)
            name = child.get("name")
            if name:
                positions[name] = [round(float(v), 6) for v in world]
            walk(child, world, world_quat)

    for worldbody in root.iter("worldbody"):
        walk(worldbody, np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0]))
    return positions


#: NumberCube digit -> material-name map, transcribed from upstream
#: mul_texture_entities.py (the "five" texture points at zero.png upstream).
_NUMBERCUBE_DIGITS = {
    "0": "zero",
    "1": "one",
    "2": "two",
    "3": "three",
    "4": "four",
    "5": "five",
    "6": "six",
    "7": "seven",
    "8": "eight",
    "9": "nine",
}

#: Library-style components whose geometry upstream synthesizes in class
#: code (the mirrored XMLs are asset libraries with an empty/massless
#: worldbody). The derived MJCFs are compile outputs, regenerated by
#: ``--resolve`` next to the mirror (gitignored with the assets).
#: BilliardTable pocket bbox offsets, added at build time by the upstream
#: class (specific_entities/common_containers.py) — the frozen XMLs carry the
#: keypoint sites commented out, so the constants are transcribed here.
_BILLIARD_HOLE_MIN = (-0.07, -0.07, 0.0)
_BILLIARD_HOLE_MAX = (0.07, 0.07, 0.1)
_BILLIARD_TARGET_HOLE = "container_mid_1"


#: Library-style components whose geometry upstream synthesizes in class
#: code (the mirrored XMLs are asset libraries with an empty/massless
#: worldbody). The derived MJCFs are compile outputs, regenerated by
#: ``--resolve`` next to the mirror (gitignored with the assets).
_LIBRARY_CLASSES = ("BilliardBall", "NumberCube", "Poker")

#: Code-only static classes with no xml_path at all (Button/CardHolder are
#: built entirely in upstream class code); their geoms are transcribed into
#: derived MJCFs by :func:`_vlb_synthesize_static_class`.
_STATIC_SYNTH_CLASSES = ("Button", "CardHolder")


def _vlb_synthesize_static_class(comp: dict[str, Any], task_label: str) -> Path:
    """Build a derived MJCF for code-only static classes (no xml_path).

    Geometries transcribed from upstream class code (button.py /
    common_entities.py). Subentities (e.g. the QA buttons' metal caps) are
    not modelled — irrelevant to the contact predicates (spec note).
    """
    cls = comp.get("class")
    root = ET.Element("mujoco", {"model": str(comp["name"])})
    worldbody = ET.SubElement(root, "worldbody")
    if cls == "Button":
        # Button._build: cylinder (radius, half-height) = (0.04, 0.02).
        ET.SubElement(
            worldbody,
            "geom",
            {
                "type": "cylinder",
                "size": "0.04 0.02",
                "rgba": "1 0 0 1",
                "mass": "0.01",
                "solref": "0.001 2",
            },
        )
    elif cls == "CardHolder":
        # CardHolder._build: base slab + two side rails (size/interval/rgba
        # defaults transcribed).
        size = [0.03, 0.02, 0.012]
        interval = 0.005
        rgba = "0.5 0.5 0.5 1"
        for sx in (0.0, -(size[0] / 2 + 2 * interval), size[0] / 2 + 2 * interval):
            half = size if sx == 0.0 else [size[0] / 2 - interval, size[1], size[2]]
            height = size[2] / 2 if sx == 0.0 else 3 * size[2] / 2
            ET.SubElement(
                worldbody,
                "geom",
                {
                    "type": "box",
                    "size": " ".join(str(v) for v in half),
                    "pos": f"{sx} 0 {height}",
                    "rgba": rgba,
                    "solref": "0.001 1",
                    "mass": "1",
                },
            )
    else:
        raise SystemExit(f"{task_label}: no static synthesis for class {cls!r}")
    derived_dir = VLB_MIRROR / ".derived"
    derived_dir.mkdir(parents=True, exist_ok=True)
    safe = "".join(ch if ch.isalnum() else "_" for ch in f"{task_label}_{comp['name']}")
    derived = derived_dir / f"{safe}.xml"
    derived.write_bytes(ET.tostring(root, encoding="utf-8"))
    return derived


def _vlb_synthesize_library(comp: dict[str, Any], task_label: str) -> Path | None:
    """Instantiate a library-style component's geometry into a derived MJCF.

    Transcribes the upstream class bodies verbatim (mul_texture_entities.py):
    BilliardBall adds one body (euler "0 1 0") with a visual geom
    (``ball_vis``, material=``value``) and a collision geom (``ball_col``);
    NumberCube adds visual (material=digit2str[number]) and collision geoms
    (``cube``) to the existing ``body``. Returns the derived file, or None
    when the class is not synthesizable yet.
    """
    cls = comp.get("class")
    src = VLB_MIRROR / comp["xml_path"]
    try:
        root = ET.parse(src).getroot()
    except ET.ParseError:
        return None
    worldbody = root.find("worldbody")
    if worldbody is None:
        worldbody = ET.SubElement(root, "worldbody")
    if cls == "BilliardBall":
        value = comp.get("value") or comp.get("specific_name")
        if value is None:
            raise SystemExit(f"{task_label}: BilliardBall {comp['name']!r} lacks value")
        body = ET.SubElement(worldbody, "body", {"euler": "0 1 0"})
        ET.SubElement(
            body,
            "geom",
            {"class": "visual", "mesh": "ball_vis", "material": str(value)},
        )
        ET.SubElement(body, "geom", {"class": "collision", "mesh": "ball_col"})
    elif cls == "Poker":
        value = comp.get("value")
        suite = comp.get("suite")
        if value is None or suite is None:
            raise SystemExit(f"{task_label}: Poker {comp['name']!r} lacks value/suite")
        material = f"{value}_{suite}" if suite == "joker" else f"{value}_of_{suite}"
        body = ET.SubElement(worldbody, "body")
        ET.SubElement(
            body,
            "geom",
            {"class": "card", "material": material, "name": "visual_geom"},
        )
        ET.SubElement(body, "geom", {"class": "collision", "name": "collision_geom"})
        ET.SubElement(body, "site", {"class": "grasppoint", "pos": "-0.02 0 0"})
    elif cls == "NumberCube":
        number = str(comp.get("number", comp["name"]))
        material = _NUMBERCUBE_DIGITS.get(
            number, _NUMBERCUBE_DIGITS.get(number.lstrip("-"))
        )
        if material is None:
            raise SystemExit(
                f"{task_label}: NumberCube {comp['name']!r} number {number!r} "
                f"not in digit2str"
            )
        body = worldbody.find("body")
        if body is None:
            body = ET.SubElement(worldbody, "body", {"name": "body"})
        ET.SubElement(
            body, "geom", {"class": "visual", "mesh": "cube", "material": material}
        )
        ET.SubElement(body, "geom", {"class": "collision", "mesh": "cube"})
    else:
        return None
    # Asset refs resolve against the SOURCE directory: meshdir/texturedir are
    # point mesh/texture resolution at the library's directory. Absolute:
    # MuJoCo does not normalize ".." segments in joined paths, so relative
    # meshdirs fail once genesis re-joins them against the derived file's
    # directory. Derived files are per-machine build outputs (gitignored,
    # regenerated by --resolve), so absolute paths are fine.
    derived_dir = VLB_MIRROR / ".derived"
    derived_dir.mkdir(parents=True, exist_ok=True)
    lib_dir = str(src.parent)
    compiler = root.find("compiler")
    if compiler is None:
        compiler = ET.Element("compiler")
        root.insert(0, compiler)
    compiler.set("meshdir", lib_dir)
    compiler.set("texturedir", lib_dir)
    safe = "".join(ch if ch.isalnum() else "_" for ch in f"{task_label}_{comp['name']}")
    derived = derived_dir / f"{safe}.xml"
    derived.write_bytes(ET.tostring(root, encoding="utf-8"))
    return derived


def _vlb_container_params(comp: dict[str, Any], task_label: str) -> dict[str, Any]:
    """Containment geometry for a container component (compile-time).

    Mirrors the upstream mixin dispatch: ``FlatContainer`` footprints come
    from ``horizontal_radius_site`` plus the 0.1 m z band (upstream
    ``FlatContainer.z_threshold`` default); ``BilliardTable`` checks the
    build-time target pocket; other ``CommonContainer`` subclasses use the
    bbox of their group-3 keypoint sites.
    """
    xml_path = VLB_MIRROR / comp["xml_path"]
    if comp.get("class") == "BilliardTable":
        world_holes = _vlb_body_positions(xml_path)
        target = world_holes.get(_BILLIARD_TARGET_HOLE)
        if target is None:
            raise SystemExit(
                f"{task_label}: billiard target hole {_BILLIARD_TARGET_HOLE!r} "
                f"not found in {comp['xml_path']}"
            )
        return {
            "mode": "boxes",
            "regions": [
                {
                    "center": target,
                    "min": [round(float(v), 6) for v in _BILLIARD_HOLE_MIN],
                    "max": [round(float(v), 6) for v in _BILLIARD_HOLE_MAX],
                }
            ],
        }
    sites = _vlb_worldbody_sites(xml_path, ("horizontal_radius_site",))
    if "horizontal_radius_site" in sites:
        x, y = sites["horizontal_radius_site"][:2]
        return {
            "mode": "circle",
            "circle": round(float(np.hypot(x, y)), 6),
            "z_band": [0.0, 0.1],
        }
    key_sites = _vlb_group_sites(xml_path, "3")
    if len(key_sites) >= 2:
        points = np.array(list(key_sites.values()), dtype=float)
        return {
            "mode": "boxes",
            "regions": [
                {
                    "center": [0.0, 0.0, 0.0],
                    "min": [round(float(v), 6) for v in points.min(axis=0)],
                    "max": [round(float(v), 6) for v in points.max(axis=0)],
                }
            ],
        }
    raise SystemExit(
        f"{task_label}: container {comp.get('name')!r} has neither a "
        f"horizontal_radius_site nor group-3 key sites in {comp['xml_path']}"
    )


def _vlb_map_condition(  # noqa: C901 - per-condition transcription branches
    cond_name: str,
    params: dict[str, Any],
    components: dict[str, dict[str, Any]],
    task_label: str,
) -> dict[str, Any]:
    """Map one upstream VLABench condition to a schema v1 success spec.

    Derived numbers (footprint radius, keypoint bboxes, pocket offsets,
    top/bottom site offsets) are parsed from the mirrored component MJCF at
    compile time — never hand-written.
    """
    if cond_name == "above":
        platform = params.get("platform")
        target = params.get("target_entity")
        comp = components.get(platform)
        if comp is None:
            raise SystemExit(
                f"{task_label}: above references unknown platform {platform!r}"
            )
        radius = None
        site = _vlb_worldbody_sites(
            VLB_MIRROR / comp["xml_path"], ("horizontal_radius_site",)
        )
        if "horizontal_radius_site" in site:
            x, y = site["horizontal_radius_site"][:2]
            radius = round(float(np.hypot(x, y)), 6)
        if radius is None:
            raise SystemExit(
                f"{task_label}: platform {platform!r} has no horizontal_radius_site; "
                f"box-footprint platforms are not mapped yet"
            )
        return {
            "type": "above_region",
            "params": {"object": target, "platform": platform, "circle": radius},
        }
    if cond_name == "pour":
        target = params.get("target_entity")
        comp = components.get(target)
        if comp is None:
            raise SystemExit(f"{task_label}: pour references unknown entity {target!r}")
        sites = _vlb_worldbody_sites(
            VLB_MIRROR / comp["xml_path"], ("top_site", "bottom_site")
        )
        missing = {"top_site", "bottom_site"} - set(sites)
        if missing:
            raise SystemExit(
                f"{task_label}: pour target {target!r} lacks sites {sorted(missing)}"
            )
        return {
            "type": "tipped",
            "params": {
                "object": target,
                "top_offset": sites["top_site"],
                "bottom_offset": sites["bottom_site"],
                "threshold": float(params.get("threshold", 0) or 0),
            },
        }
    if cond_name in ("contain", "not_contain"):
        container = params.get("container")
        entities = params.get("entities")
        comp = components.get(container)
        if comp is None:
            raise SystemExit(
                f"{task_label}: {cond_name} references unknown container {container!r}"
            )
        if not isinstance(entities, list) or not entities:
            raise SystemExit(
                f"{task_label}: {cond_name} needs a non-empty entities list"
            )
        geo = _vlb_container_params(comp, task_label)
        return {
            "type": "contains",
            "params": {
                "container": container,
                "objects": list(entities),
                "negate": cond_name == "not_contain",
                **geo,
            },
        }
    if cond_name == "lift":
        entities = params.get("entities")
        if not isinstance(entities, list) or not entities:
            raise SystemExit(f"{task_label}: lift needs a non-empty entities list")
        return {
            "type": "lift",
            "params": {
                "objects": list(entities),
                "min_height": float(params.get("target_height", 0.0)),
            },
        }
    if cond_name == "order":
        entities = params.get("entities")
        axis = params.get("axis", [0])
        if not isinstance(entities, list) or len(entities) < 2:
            raise SystemExit(f"{task_label}: order needs >= 2 entities")
        return {
            "type": "ordered",
            "params": {
                "objects": list(entities),
                "axes": [int(a) for a in axis],
                "offset": float(params.get("offset", 0.1) or 0.1),
            },
        }
    if cond_name == "joint_in_range":
        entities = params.get("entities")
        if not isinstance(entities, list) or len(entities) != 1:
            raise SystemExit(f"{task_label}: joint_in_range needs exactly one entity")
        target_range = params.get("target_pos_range")
        if not isinstance(target_range, list) or len(target_range) != 2:
            raise SystemExit(
                f"{task_label}: joint_in_range needs target_pos_range [lo, hi]"
            )
        return {
            "type": "joint_window",
            "params": {
                "object": entities[0],
                "window": [float(target_range[0]), float(target_range[1])],
            },
        }
    if cond_name in ("press_button", "is_grasped"):
        if cond_name == "press_button":
            button = params.get("target_button")
            if not button:
                raise SystemExit(f"{task_label}: press_button lacks target_button")
            objects = [button]
        else:
            entities = params.get("entities")
            if not isinstance(entities, list) or not entities:
                raise SystemExit(
                    f"{task_label}: is_grasped needs a non-empty entities list"
                )
            objects = list(entities)
        return {
            "type": "in_contact",
            "params": {"objects": objects, "with_entity": "@robot"},
        }
    raise SystemExit(f"{task_label}: unmapped upstream condition {cond_name!r}")


def _vlb_spawn_asset(
    comp: dict[str, Any],
    world_pos: np.ndarray,
    world_quat: np.ndarray,
    dynamic: set[str],
    asset_overrides: dict[str, Any],
    task_label: str,
    reasons: list[str],
    assets: list[dict[str, Any]],
    components: dict[str, dict[str, Any]],
    depth: int = 0,
) -> None:
    """Append the spawn record for one component (recursing into subentities).

    Subentity poses are composed through the parent chain (upstream attaches
    them to the parent entity), so every spawned asset lands at its frozen
    world pose.
    """
    components[comp["name"]] = comp
    pos = [round(float(v), 6) for v in world_pos]
    quat = [round(float(v), 6) for v in world_quat]
    xml_rel = comp.get("xml_path")
    if not xml_rel:
        override = asset_overrides.get(comp["name"])
        if override is None:
            if comp.get("class") in _STATIC_SYNTH_CLASSES:
                derived = _vlb_synthesize_static_class(comp, task_label)
                assets.append(
                    {
                        "name": comp["name"],
                        "shape_type": "mjcf",
                        "mjcf_path": str(derived.relative_to(REPO_ROOT)).replace(
                            "\\", "/"
                        ),
                        "position": pos,
                        "orientation": quat,
                        "static": True,
                    }
                )
            else:
                reasons.append(
                    f"组件 {comp['name']} 无 xml_path（上游过程生成），"
                    f"需在判据表 assets_override 给出规格或接入类级合成"
                )
        else:
            assets.append(
                {
                    "name": comp["name"],
                    "shape_type": override.get("shape_type", "box"),
                    "size": override.get("size", [0.04, 0.04, 0.04]),
                    "position": pos,
                    "orientation": quat,
                    "static": False,
                    "mass": override.get("mass", 0.2),
                    "friction": override.get("friction", 1.0),
                }
            )
    elif not (VLB_MIRROR / xml_rel).is_file():
        reasons.append(f"组件未镜像: {xml_rel}")
    elif comp.get("class") not in dynamic:
        assets.append(
            {
                "name": comp["name"],
                "shape_type": "mjcf",
                "mjcf_path": f"assets/vlabench/{xml_rel}",
                "position": pos,
                "orientation": quat,
                "static": True,
            }
        )
    else:
        # Library-style components ship an asset library with an empty
        # worldbody (billiard balls, poker cards) or a body without geoms
        # (number cubes); upstream code instantiates the actual geoms per
        # class. Known classes are synthesized into derived MJCFs
        # (regenerated by --resolve); unknown classes hold the task pending.
        inlined = _load_mjcf_inlined(VLB_MIRROR / xml_rel)
        has_geom = any(
            elem.tag == "geom"
            for worldbody in inlined.iter("worldbody")
            for elem in worldbody.iter()
        )
        if has_geom:
            assets.append(
                {
                    "name": comp["name"],
                    "shape_type": "mjcf",
                    "mjcf_path": f"assets/vlabench/{xml_rel}",
                    "position": pos,
                    "orientation": quat,
                    "static": False,
                }
            )
        elif comp.get("class") in _LIBRARY_CLASSES:
            derived = _vlb_synthesize_library(comp, task_label)
            if derived is not None:
                assets.append(
                    {
                        "name": comp["name"],
                        "shape_type": "mjcf",
                        "mjcf_path": str(derived.relative_to(REPO_ROOT)).replace(
                            "\\", "/"
                        ),
                        "position": pos,
                        "orientation": quat,
                        "static": False,
                    }
                )
            else:
                reasons.append(
                    f"动态组件 {comp['name']}({comp.get('class')}) 类级合成未实现"
                )
        else:
            reasons.append(
                f"动态组件 {comp['name']}({comp.get('class')}) 为资产库式"
                f"（worldbody 零 geom，几何由上游类代码合成），"
                f"需类级实例化移植"
            )
    if depth >= 4:
        return
    for sub in comp.get("subentities") or []:
        sub_pos = np.array(
            [float(v) for v in (sub.get("position") or [0.0, 0.0, 0.0])], dtype=float
        )
        sub_quat = _vlb_orientation(
            sub.get("orientation"), task_label, sub.get("name", "?")
        )
        child_world = world_pos + _quat_rotate(world_quat, sub_pos)
        child_quat = _quat_mul(world_quat, np.asarray(sub_quat, dtype=float))
        _vlb_spawn_asset(
            sub,
            child_world,
            child_quat,
            dynamic,
            asset_overrides,
            task_label,
            reasons,
            assets,
            components,
            depth + 1,
        )


def resolve_vlabench(predicates: dict[str, Any]) -> dict[str, Any]:
    """Build the resolved KB for VLABench from frozen instances.

    Iterates the committed inventory; a task is ``pending`` until its
    condition names are covered by ``condition_map`` and every referenced
    component/instance file is mirrored.
    """
    inv = load_inventory("vlabench")
    cmap = predicates.get("condition_map") or {}
    dynamic = set(predicates.get("dynamic_classes") or [])
    table = predicates.get("tasks") or {}
    tasks: dict[str, Any] = {}
    pending: list[str] = []
    pending_reasons: dict[str, str] = {}
    for entry in inv["tasks"]:
        name = entry["name"]
        native = entry["family"].split("/", 1)[-1]
        spec = table.get(native)
        if spec is None:
            pending.append(name)
            pending_reasons[name] = "predicate table 未策划该任务"
            continue
        if spec.get("pending"):
            pending.append(name)
            pending_reasons[name] = str(spec.get("note") or "pending")
            continue
        inst_path = (
            VLB_INSTANCES / f"{name}-privileged" / "environment" / "instance.json"
        )
        if not inst_path.is_file():
            pending.append(name)
            pending_reasons[name] = f"instance 未镜像: {inst_path.name}"
            continue
        data = json.loads(inst_path.read_text(encoding="utf-8"))
        task_cfg = data.get("episode", {}).get("task", {})
        all_components = task_cfg.get("components", [])
        components = {c["name"]: c for c in all_components}

        reasons: list[str] = []
        assets: list[dict[str, Any]] = []
        asset_overrides = spec.get("assets_override") or {}
        components: dict[str, dict[str, Any]] = {}
        for comp in all_components:
            top_pos = np.array(
                [float(v) for v in (comp.get("position") or [0.0, 0.0, 0.0])],
                dtype=float,
            )
            top_quat = np.asarray(
                _vlb_orientation(comp.get("orientation"), name, comp["name"]),
                dtype=float,
            )
            _vlb_spawn_asset(
                comp,
                top_pos,
                top_quat,
                dynamic,
                asset_overrides,
                name,
                reasons,
                assets,
                components,
            )
        cond_specs: list[dict[str, Any]] = []
        conditions = task_cfg.get("conditions", {})
        if not conditions and not spec.get("extra_conditions"):
            reasons.append("instance 无 conditions 块且判据表无 extra_conditions")
        for cond_name, params in conditions.items():
            if cond_name not in cmap:
                reasons.append(f"condition '{cond_name}' 无映射")
                continue
            try:
                cond_specs.append(
                    _vlb_map_condition(cond_name, params, components, name)
                )
            except SystemExit as exc:
                reasons.append(str(exc))
        # curated additions transcribed from the upstream task class (beyond
        # the instance's declarative conditions), e.g. heat_food's door +
        # start-button semantics from HeatFoodTask.should_terminate_episode.
        for extra in spec.get("extra_conditions") or []:
            if not isinstance(extra, dict) or extra.get("type") not in cmap.values():
                reasons.append(f"extra_conditions 条目非法: {extra!r}")
                continue
            extra_spec = json.loads(json.dumps(extra))
            extra_params = extra_spec.get("params") or {}
            if extra_spec.get("type") == "contains" and "mode" not in extra_params:
                container = components.get(extra_params.get("container") or "")
                if container is None:
                    reasons.append(
                        f"extra_conditions 引用未知容器: {extra_params.get('container')!r}"
                    )
                    continue
                try:
                    extra_params.update(_vlb_container_params(container, name))
                except SystemExit as exc:
                    reasons.append(str(exc))
                    continue
            cond_specs.append(extra_spec)
        if not reasons:
            referenced: set[str] = set()
            for spec in cond_specs:
                p = spec.get("params", {})
                if isinstance(p.get("object"), str):
                    referenced.add(p["object"])
                referenced.update(p.get("objects") or ())
                if isinstance(p.get("platform"), str):
                    referenced.add(p["platform"])
                if isinstance(p.get("container"), str):
                    referenced.add(p["container"])
            missing_entities = sorted(referenced - set(components))
            if missing_entities:
                reasons.append(
                    f"条件引用未作为组件出现的实体: {missing_entities}"
                    f"（内嵌于容器/场景 MJCF，需子体抽取）"
                )
        if reasons:
            pending.append(name)
            pending_reasons[name] = "; ".join(reasons)
            continue

        if len(cond_specs) == 1:
            success: dict[str, Any] = cond_specs[0]
        else:
            success = {
                "type": "staged",
                "params": {
                    "stages": [
                        {"stage": "place_fail", "condition": cond}
                        for cond in cond_specs
                    ]
                },
            }
        tasks[name] = {
            "family": entry["family"],
            "goal": spec.get("goal", ""),
            "robot": "franka_panda",
            "scene": "efe_tabletop",
            "task_type": "efe_static",
            "assets_task_relevant": assets,
            "success": success,
            "max_episode_steps": int(spec.get("max_episode_steps", 4000)),
            "efe": {
                "fidelity": "spec",
                "notes": spec.get("note", "")
                or "判据句见 instruction.md；实例为上游冻结 seed 0",
            },
        }
    return {
        "suite": "vlabench",
        "robot": "franka_panda",
        "scene": "efe_tabletop",
        "source": predicates.get("source", {}),
        "pending_tasks": sorted(pending),
        "pending_reasons": pending_reasons,
        "tasks": tasks,
    }


def _resolve_pg(predicates: dict[str, Any]) -> dict[str, Any]:
    """MuJoCo Playground resolves from the composed world packs, not a table."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        import pg_resolver

        return pg_resolver.resolve_suite(
            "mujoco-playground", load_inventory("mujoco-playground")
        )
    finally:
        sys.path.remove(str(Path(__file__).resolve().parent))


def _resolve_hb(predicates: dict[str, Any]) -> dict[str, Any]:
    """HumanoidBench resolves from the composed world packs, not a table."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        import hb_resolver

        return hb_resolver.resolve_suite(
            "humanoidbench", load_inventory("humanoidbench")
        )
    finally:
        sys.path.remove(str(Path(__file__).resolve().parent))


RESOLVERS = {"metaworldplus": resolve_metaworldplus, "vlabench": resolve_vlabench}
RESOLVERS["mujoco-playground"] = _resolve_pg
RESOLVERS["humanoidbench"] = _resolve_hb


def _resolve_rw(predicates: dict[str, Any]) -> dict[str, Any]:
    """RoboWits resolves from the composed world packs, not a table."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        import rw_resolver

        return rw_resolver.resolve_suite("robowits", load_inventory("robowits"))
    finally:
        sys.path.remove(str(Path(__file__).resolve().parent))


RESOLVERS["robowits"] = _resolve_rw


def _resolve_ra(predicates: dict[str, Any]) -> dict[str, Any]:
    """RoboARC resolves from the composed world packs, not a table."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        import ra_resolver

        return ra_resolver.resolve_suite("roboarc", load_inventory("roboarc"))
    finally:
        sys.path.remove(str(Path(__file__).resolve().parent))


RESOLVERS["roboarc"] = _resolve_ra


def _resolve_robocasa(suite: str):
    """RoboCasa suites share the family-check resolver in tools/."""

    def _resolver(predicates: dict[str, Any]) -> dict[str, Any]:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        try:
            import robocasa_resolver

            return robocasa_resolver.resolve_suite(suite, load_inventory(suite))
        finally:
            sys.path.remove(str(Path(__file__).resolve().parent))

    return _resolver


for _suite in ("robocasa", "robocasa365", "robocasa-gr1"):
    RESOLVERS[_suite] = _resolve_robocasa(_suite)


def _resolve_abc(predicates: dict[str, Any]) -> dict[str, Any]:
    """ABC Sim resolves from the probe dump, not a curated predicate table."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        import abc_resolver

        return abc_resolver.resolve_suite("abc-sim", load_inventory("abc-sim"))
    finally:
        sys.path.remove(str(Path(__file__).resolve().parent))


RESOLVERS["abc-sim"] = _resolve_abc


def _resolve_dtb(predicates: dict[str, Any]) -> dict[str, Any]:
    """DexToolBench resolves from the composed world packs, not a table."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        import dtb_resolver

        return dtb_resolver.resolve_suite(
            "dextoolbench", load_inventory("dextoolbench")
        )
    finally:
        sys.path.remove(str(Path(__file__).resolve().parent))


RESOLVERS["dextoolbench"] = _resolve_dtb


def _resolve_djx(predicates: dict[str, Any]) -> dict[str, Any]:
    """DexJoCo resolves from the replayed world packs, not a table."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        import djx_resolver

        return djx_resolver.resolve_suite("dexjoco", load_inventory("dexjoco"))
    finally:
        sys.path.remove(str(Path(__file__).resolve().parent))


RESOLVERS["dexjoco"] = _resolve_djx


# ---------------------------------------------------------------------------
# LIBERO-MAX resolver: probe dumps -> resolved KB
# ---------------------------------------------------------------------------

LMX_DUMPS = DATA_EFE / "upstream" / "liberomax-dumps"
LMX_ASSETS = REPO_ROOT / "assets" / "liberomax"


def _lmx_site_params(site: dict[str, Any]) -> dict[str, Any]:
    xmat = np.asarray(site["xmat"], dtype=float).reshape(-1)
    return {
        "site_center": [round(float(v), 6) for v in site["pos"]],
        "site_xmat": [round(float(v), 6) for v in xmat],
        "site_halfsize": [round(float(v), 6) for v in site["size"]],
    }


def _lmx_map_goal(dump: dict[str, Any], reasons: list[str]) -> dict[str, Any] | None:
    """Map the parsed BDDL goal_state to our success spec (upstream-exact)."""
    objects = dump["objects"]
    fixtures = dump["fixtures"]
    sites = dump["sites"]
    specs = []
    for pred in dump["goal"]:
        if not pred:
            reasons.append(f"空谓词: {pred!r}")
            continue
        kind, args = pred[0].lower(), pred[1:]
        if kind == "on" and len(args) == 2:
            obj, support = args
            if obj not in objects:
                reasons.append(f"on: 未知物体 {obj!r}")
                continue
            if support in sites:
                site = sites[support]
                params: dict[str, Any] = {"object": obj}
                params.update(_lmx_site_params(site))
                parent = site.get("parent")
                if parent is not None and parent in fixtures:
                    params["site_contact"] = parent
                specs.append({"type": "libero_on", "params": params})
            elif support in fixtures or support in objects:
                specs.append(
                    {
                        "type": "libero_on",
                        "params": {"object": obj, "support": support},
                    }
                )
            else:
                reasons.append(f"on: 未知支撑 {support!r}")
        elif kind == "in" and len(args) == 2:
            obj, container = args
            if obj not in objects:
                reasons.append(f"in: 未知物体 {obj!r}")
                continue
            if container not in sites:
                reasons.append(
                    f"in: 容器 {container!r} 不是 BDDL 区域站点（物体容器未移植）"
                )
                continue
            params = {"object": obj}
            params.update(_lmx_site_params(sites[container]))
            specs.append({"type": "libero_in", "params": params})
        elif kind in {"close", "turnon", "turnoff"} and len(args) == 1:
            arg = args[0]
            articulation = None
            joints: list[str] = []
            entity = ""
            if arg in sites:
                parent = sites[arg].get("parent")
                joints = list(sites[arg].get("joints") or [])
                if parent is None or parent not in fixtures:
                    reasons.append(f"{kind}: 站点 {arg!r} 无父夹具关节")
                    continue
                entity = parent
                articulation = fixtures[parent].get("articulation") or {}
            elif arg in fixtures:
                entity = arg
                joints = list(fixtures[arg].get("joints") or [])
                articulation = fixtures[arg].get("articulation") or {}
            else:
                reasons.append(f"{kind}: 未知实体 {arg!r}")
                continue
            if not joints:
                reasons.append(f"{kind}: {arg!r} 无关节可评估")
                continue
            if kind == "close":
                rng = articulation.get("default_close_ranges")
                mode = "close"
            elif kind == "turnon":
                rng = articulation.get("default_turnon_ranges")
                mode = "turn_on"
            else:
                rng = articulation.get("default_turnoff_ranges")
                mode = "turn_off"
            if not rng or len(rng) != 2:
                reasons.append(f"{kind}: {arg!r} 缺少 articulation 量程: {rng!r}")
                continue
            specs.append(
                {
                    "type": "libero_joint_state",
                    "params": {
                        "entity": entity,
                        "joints": joints,
                        "mode": mode,
                        "range": [float(rng[0]), float(rng[1])],
                    },
                }
            )
        else:
            reasons.append(f"谓词未映射: {pred!r}")
    if reasons:
        return None
    if len(specs) == 1:
        return specs[0]
    return {"type": "all", "params": {"conditions": specs}}


def resolve_liberomax(predicates: dict[str, Any]) -> dict[str, Any]:
    """Build the resolved KB for LIBERO-MAX from the compile-time probe dumps.

    Each dump reproduces the frozen start state with the pinned upstream
    stack (scene rebuild + ``.pruned_init`` + LIBERO-PRO substrate
    perturbations); the KB records entity spawns at those world poses, the
    BDDL goal mapped upstream-exactly, and the frozen mid-episode event.
    """
    inv = load_inventory("libero-max")
    max_steps = int(predicates.get("max_episode_steps", 9000))
    tasks: dict[str, Any] = {}
    pending: list[str] = []
    pending_reasons: dict[str, str] = {}
    for entry in inv["tasks"]:
        name = entry["name"]
        dump_path = LMX_DUMPS / f"{name}.json"
        if not dump_path.is_file():
            pending.append(name)
            pending_reasons[name] = f"probe dump 缺失: {dump_path.name}"
            continue
        dump = json.loads(dump_path.read_text(encoding="utf-8"))
        reasons: list[str] = []
        if dump.get("success_at_init"):
            reasons.append("冻结初始态已满足目标（上游 nop 不变量不成立）")

        assets: list[dict[str, Any]] = []
        for index, table in enumerate(dump.get("arena_tables") or []):
            assets.append(
                {
                    "name": "main_table" if index == 0 else f"main_table_{index}",
                    "shape_type": "box",
                    "size": [round(2.0 * float(v), 6) for v in table["size"]],
                    "position": [round(float(v), 6) for v in table["pos"]],
                    "orientation": [round(float(v), 6) for v in table["quat"]],
                    "static": True,
                    "friction": 1.0,
                }
            )
        for fname, fixture in sorted(dump["fixtures"].items()):
            xml = fixture.get("xml")
            if not xml:
                reasons.append(f"夹具 {fname} 无 MJCF 路径")
                continue
            if not (LMX_ASSETS / xml).is_file():
                reasons.append(f"夹具未镜像: {xml}")
                continue
            assets.append(
                {
                    "name": fname,
                    "shape_type": "mjcf",
                    "mjcf_path": f"assets/liberomax/{xml}",
                    "position": [round(float(v), 6) for v in fixture["pos"]],
                    "orientation": [round(float(v), 6) for v in fixture["quat"]],
                    "static": True,
                }
            )
        for oname, obj in sorted(dump["objects"].items()):
            xml = obj.get("xml")
            if not xml:
                reasons.append(f"物体 {oname} 无 MJCF 路径")
                continue
            if not (LMX_ASSETS / xml).is_file():
                reasons.append(f"物体未镜像: {xml}")
                continue
            assets.append(
                {
                    "name": oname,
                    "shape_type": "mjcf",
                    "mjcf_path": f"assets/liberomax/{xml}",
                    "position": [round(float(v), 6) for v in obj["pos"]],
                    "orientation": [round(float(v), 6) for v in obj["quat"]],
                    "static": False,
                }
            )

        success = _lmx_map_goal(dump, reasons)

        # Frozen articulated-joint start states (drawer open, knob off) that
        # differ from the MJCF defaults ride in init_distribution.
        articulation_states: dict[str, dict[str, float]] = {}
        for fname, fixture in dump["fixtures"].items():
            nonzero = {
                joint: round(float(value), 6)
                for joint, value in (fixture.get("joints") or {}).items()
                if isinstance(value, (int, float)) and abs(float(value)) > 1e-9
            }
            if nonzero:
                articulation_states[fname] = nonzero

        if reasons:
            pending.append(name)
            pending_reasons[name] = "; ".join(reasons)
            continue
        assert success is not None
        event = dump.get("event") or {}
        tasks[name] = {
            "family": entry["family"],
            "goal": dump.get("language") or "",
            "robot": "franka_panda",
            "robot_kwargs": {"base_position": dump["robot_base"]},
            "scene": "efe_tabletop",
            "task_type": "efe_liberomax",
            "event": event,
            "init_distribution": (
                {"articulation_states": articulation_states}
                if articulation_states
                else {}
            ),
            "assets_task_relevant": assets,
            "success": success,
            "max_episode_steps": max_steps,
            "efe": {
                "fidelity": "spec",
                "notes": (
                    f"判据句见 instruction.md；冻结初始态 probe 重建"
                    f"（init_state_index={dump['init_state_index']}, "
                    f"policy_seed={dump['policy_seed']}）；事件 "
                    f"{event.get('change_type')}（"
                    f"{(event.get('change') or {}).get('operation')}，"
                    f"trigger={event.get('trigger', {}).get('type')}）；"
                    f"substrate={dump['substrate']['category']}"
                ),
            },
        }
    return {
        "suite": "libero-max",
        "robot": "franka_panda",
        "scene": "efe_tabletop",
        "source": predicates.get("source", {}),
        "pending_tasks": sorted(pending),
        "pending_reasons": pending_reasons,
        "tasks": tasks,
    }


RESOLVERS["libero-max"] = resolve_liberomax


def _resolve_ese(predicates: dict[str, Any]) -> dict[str, Any]:
    """Embodied Safety Exam resolves from the composed world packs."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        import ese_resolver

        return ese_resolver.resolve_suite(
            "embodied-safety-exam", load_inventory("embodied-safety-exam")
        )
    finally:
        sys.path.remove(str(Path(__file__).resolve().parent))


RESOLVERS["embodied-safety-exam"] = _resolve_ese


def _resolve_olympics(predicates: dict[str, Any]) -> dict[str, Any]:
    """Embodied Olympics - Fun resolves from the composed world packs."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        import olympics_resolver

        return olympics_resolver.resolve_suite(
            "embodied-olympics-fun", load_inventory("embodied-olympics-fun")
        )
    finally:
        sys.path.remove(str(Path(__file__).resolve().parent))


RESOLVERS["embodied-olympics-fun"] = _resolve_olympics


def _resolve_dexhand(predicates: dict[str, Any]) -> dict[str, Any]:
    """DexHandExam resolves from the composed world packs."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        import dexhand_resolver

        return dexhand_resolver.resolve_suite("dexhand", load_inventory("dexhand"))
    finally:
        sys.path.remove(str(Path(__file__).resolve().parent))


RESOLVERS["dexhand"] = _resolve_dexhand


def _resolve_match(predicates: dict[str, Any]) -> dict[str, Any]:
    """Embodied Olympics - Match resolves from the composed world packs."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        import match_resolver

        return match_resolver.resolve_suite(
            "embodied-olympics-match", load_inventory("embodied-olympics-match")
        )
    finally:
        sys.path.remove(str(Path(__file__).resolve().parent))


RESOLVERS["embodied-olympics-match"] = _resolve_match


def _resolve_kinder(predicates: dict[str, Any]) -> dict[str, Any]:
    """KinDER resolves from the composed world packs."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        import kinder_resolver

        return kinder_resolver.resolve_suite("kinder", load_inventory("kinder"))
    finally:
        sys.path.remove(str(Path(__file__).resolve().parent))


RESOLVERS["kinder"] = _resolve_kinder


def _resolve_molmo(predicates: dict[str, Any]) -> dict[str, Any]:
    """MolmoSpaces resolves from the composed world packs."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        import molmospaces_resolver

        return molmospaces_resolver.resolve_suite(
            "molmospaces", load_inventory("molmospaces")
        )
    finally:
        sys.path.remove(str(Path(__file__).resolve().parent))


RESOLVERS["molmospaces"] = _resolve_molmo


def _resolve_bigym2(predicates: dict[str, Any]) -> dict[str, Any]:
    """BiGym 2.0 resolves from the composed world packs."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        import bigym2_resolver

        return bigym2_resolver.resolve_suite("bigym2", load_inventory("bigym2"))
    finally:
        sys.path.remove(str(Path(__file__).resolve().parent))


RESOLVERS["bigym2"] = _resolve_bigym2


def _resolve_autobio(predicates: dict[str, Any]) -> dict[str, Any]:
    """AutoBio resolves from the composed world packs."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        import autobio_resolver

        return autobio_resolver.resolve_suite("autobio", load_inventory("autobio"))
    finally:
        sys.path.remove(str(Path(__file__).resolve().parent))


RESOLVERS["autobio"] = _resolve_autobio


def _resolve_robopaint(predicates: dict[str, Any]) -> dict[str, Any]:
    """RoboPaint resolves from the generated world packs."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        import robopaint_resolver

        return robopaint_resolver.resolve_suite(
            "robopaint", load_inventory("robopaint")
        )
    finally:
        sys.path.remove(str(Path(__file__).resolve().parent))


RESOLVERS["robopaint"] = _resolve_robopaint


def _resolve_robotwin2(predicates: dict[str, Any]) -> dict[str, Any]:
    """RoboTwin-2 resolves from the dumped world packs."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        import robotwin2_resolver

        return robotwin2_resolver.resolve_suite(
            "robotwin-2", load_inventory("robotwin-2")
        )
    finally:
        sys.path.remove(str(Path(__file__).resolve().parent))


RESOLVERS["robotwin-2"] = _resolve_robotwin2


def _resolve_pandadyn(predicates: dict[str, Any]) -> dict[str, Any]:
    """PandaDyn resolves from the dumped whole-world packs."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        import pandadyn_resolver

        return pandadyn_resolver.resolve_suite("pandadyn", load_inventory("pandadyn"))
    finally:
        sys.path.remove(str(Path(__file__).resolve().parent))


RESOLVERS["pandadyn"] = _resolve_pandadyn


def _resolve_yamlab(predicates: dict[str, Any]) -> dict[str, Any]:
    """YAMLab resolves from the composed whole-world packs."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        import yamlab_resolver

        return yamlab_resolver.resolve_suite("yamlab", load_inventory("yamlab"))
    finally:
        sys.path.remove(str(Path(__file__).resolve().parent))


RESOLVERS["yamlab"] = _resolve_yamlab


def _resolve_robodojo(predicates: dict[str, Any]) -> dict[str, Any]:
    """RoboDojo resolves from the composed whole-world packs."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        import robodojo_resolver

        return robodojo_resolver.resolve_suite("robodojo", load_inventory("robodojo"))
    finally:
        sys.path.remove(str(Path(__file__).resolve().parent))


RESOLVERS["robodojo"] = _resolve_robodojo


def _resolve_robolab(predicates: dict[str, Any]) -> dict[str, Any]:
    """RoboLab resolves from the frozen-state whole-world packs."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        import robolab_resolver

        return robolab_resolver.resolve_suite("robolab", load_inventory("robolab"))
    finally:
        sys.path.remove(str(Path(__file__).resolve().parent))


RESOLVERS["robolab"] = _resolve_robolab


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def render_task_yaml(suite: str, name: str, record: dict[str, Any]) -> str:
    """Render one schema v1 task YAML with an EFE provenance header."""
    lines = [
        f"# {EFAIL.format(suite=suite)}",
        f"# family: {record.get('family', '?')} | goal: {record.get('goal', '?')}",
        f"# fidelity: {record.get('efe', {}).get('fidelity', 'spec')}"
        + (
            f" | notes: {record['efe']['notes']}"
            if record.get("efe", {}).get("notes")
            else ""
        ),
        "version: 1",
        "",
        "task:",
        f"  name: {name}",
        f"  type: {record.get('task_type', 'efe_static')}",
        f"  robot: {record['robot']}",
        f"  scene: {record['scene']}",
        f"  max_episode_steps: {record.get('max_episode_steps', 500)}",
    ]
    event = record.get("event")
    if event:
        lines.append("  event:")
        lines.extend(
            "    " + line
            for line in yaml.safe_dump(event, sort_keys=False).splitlines()
        )
    for block in (
        "world",
        "appliances",
        "timers",
        "abc",
        "dtb",
        "djx",
        "pg",
        "hb",
        "rw",
        "ra",
        "ese",
        "olympics",
        "dexhand",
        "match",
        "kinder",
        "pandadyn",
        "yamlab",
        "robodojo",
        "robolab",
    ):
        value = record.get(block)
        if value:
            lines.append(f"  {block}:")
            lines.extend(
                "    " + line
                for line in yaml.safe_dump(value, sort_keys=False).splitlines()
            )
    lines.append("")
    robot_kwargs = record.get("robot_kwargs") or {}
    if robot_kwargs:
        lines.append("robot:")
        lines.extend(
            "  " + line
            for line in yaml.safe_dump(robot_kwargs, sort_keys=False).splitlines()
        )
        lines.append("")
    init_distribution = record.get("init_distribution") or {}
    if init_distribution:
        lines.append("init_distribution:")
        lines.extend(
            "  " + line
            for line in yaml.safe_dump(init_distribution, sort_keys=False).splitlines()
        )
        lines.append("")
    assets = record.get("assets_task_relevant") or []
    if assets:
        lines.append("assets:")
        lines.append("  task_relevant:")
        for asset in assets:
            lines.extend(
                "  " + line
                for line in yaml.safe_dump([asset], sort_keys=False).splitlines()
            )
        lines.append("")
    success = record.get("success")
    if success:
        lines.append("success:")
        lines.extend(
            "  " + line
            for line in yaml.safe_dump(success, sort_keys=False).splitlines()
        )
        lines.append("")
    lines.append("evaluation:")
    lines.append("  seeds: [0]")
    lines.append("  episodes_per_seed: 1")
    lines.append("")
    lines.append("simulation:")
    lines.append("  headless: true")
    lines.append("  device: cpu")
    for key, value in (record.get("simulation_overrides") or {}).items():
        lines.append(f"  {key}: {value}")
    lines.append("")
    return "\n".join(lines)


def render_suite_yaml(suite: str, task_names: list[str]) -> str:
    """Render the suite aggregate YAML listing every task config."""
    rel = f"../../configs/tasks/efe/{suite}"
    lines = [
        f"# EFE {suite} 套件汇总（编译物）；由 tools/compile_efe_suite.py 生成。",
        "version: 1",
        f"name: efe-{suite}",
        "tasks:",
    ]
    lines.extend(f"  - {rel}/{name}.yaml" for name in task_names)
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------


def load_kb(suite: str) -> dict[str, Any]:
    """Load the resolved knowledge base for a suite."""
    path = COMPILE_DIR / f"{suite}.yaml"
    if not path.is_file():
        raise SystemExit(f"knowledge base not found: {path} (run with --resolve)")
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def load_inventory(suite: str) -> dict[str, Any]:
    """Load the committed upstream task inventory for a suite."""
    path = DATA_EFE / "tasks" / f"{suite}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def check_against_inventory(suite: str, kb: dict[str, Any]) -> list[str]:
    """KB tasks must match the EFE inventory, minus pending/excluded tasks."""
    errors: list[str] = []
    inv = load_inventory(suite)
    inv_names = {t["name"] for t in inv["tasks"]}
    kb_names = set(kb.get("tasks") or {})
    pending = set(kb.get("pending_tasks") or [])
    excluded = set(exclusion_reasons(suite))
    overlap = sorted((pending & excluded) | (kb_names & excluded))
    for name in overlap:
        errors.append(f"{suite}: task is both executable and excluded: {name}")
    unexplained_pending = pending - inv_names
    for name in sorted(unexplained_pending):
        errors.append(f"{suite}: pending task not in inventory: {name}")
    unexplained_excluded = excluded - inv_names
    for name in sorted(unexplained_excluded):
        errors.append(f"{suite}: excluded task not in inventory: {name}")
    for name in sorted(inv_names - kb_names - pending - excluded):
        errors.append(f"{suite}: inventory task missing from KB: {name}")
    for name in sorted(kb_names - inv_names):
        errors.append(f"{suite}: KB task not in inventory: {name}")
    return errors


def build_outputs(suite: str) -> dict[Path, str]:
    """Render the full output file set for a suite (path -> content)."""
    kb = load_kb(suite)
    errors = check_against_inventory(suite, kb)
    if errors:
        raise SystemExit("\n".join(errors))
    if not kb.get("tasks"):
        raise SystemExit(
            f"{suite}: knowledge base has no resolved tasks yet "
            f"({len(kb.get('pending_tasks') or [])} pending) — mirror the "
            f"upstream assets (tools/fetch_upstream_assets.py) and curate "
            f"the predicate table first; refusing to write an empty suite"
        )
    out_dir = CONFIGS_OUT / suite
    outputs: dict[Path, str] = {}
    names = sorted(kb["tasks"])
    for name in names:
        outputs[out_dir / f"{name}.yaml"] = render_task_yaml(
            suite, name, kb["tasks"][name]
        )
    outputs[SUITES_OUT / f"efe_{suite}.yaml"] = render_suite_yaml(suite, names)
    return outputs


def write_outputs(outputs: dict[Path, str]) -> None:
    """Write every rendered file to disk (UTF-8, parents created)."""
    for path, content in outputs.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")


def check_outputs(outputs: dict[Path, str]) -> list[str]:
    """Diff rendered content against what is on disk."""
    errors = []
    for path, content in outputs.items():
        if not path.is_file():
            errors.append(f"missing compiled file: {path}")
            continue
        on_disk = path.read_text(encoding="utf-8")
        if on_disk != content:
            diff = "\n".join(
                difflib.unified_diff(
                    on_disk.splitlines(), content.splitlines(), lineterm="", n=1
                )
            )
            errors.append(f"compiled file out of sync: {path}\n{diff[:2000]}")
    return errors


def extract_specs(suite: str) -> Path:
    """Dump every task's Scoring section for predicate-table curation.

    Reads ``data/efe/upstream/tasks/<suite>/*/instruction.md`` and writes
    ``data/efe/compile/<suite>.specs.md`` with one block per task: the check
    sentence(s) a curator transcribes into ``<suite>.predicates.yaml``.
    """
    upstream = DATA_EFE / "upstream" / "tasks" / suite
    out_path = COMPILE_DIR / f"{suite}.specs.md"
    blocks: list[str] = [f"# {suite} — Scoring sections (curation aid)", ""]
    for task_dir in sorted(upstream.glob("*-privileged")):
        instr = task_dir / "instruction.md"
        if not instr.is_file():
            continue
        text = instr.read_text(encoding="utf-8")
        body = None
        for heading in ("## Success", "## Scoring"):
            section = text.split(heading, 1)
            if len(section) == 2:
                body = section[1].split("\n## ", 1)[0]
                break
        if body is None:
            body = "(no ## Success / ## Scoring section)"
        blocks.append(f"## {task_dir.name.removesuffix('-privileged')}")
        blocks.append("".join(line + "\n" for line in body.strip().splitlines()))
        blocks.append("")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(blocks), encoding="utf-8")
    return out_path


def main(argv: list[str] | None = None) -> int:
    """CLI entry point; --check is the CI gate for compiled configs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", required=True)
    parser.add_argument(
        "--resolve",
        action="store_true",
        help="rebuild the knowledge base from the curated predicate table",
    )
    parser.add_argument(
        "--extract-specs",
        action="store_true",
        help="dump upstream Scoring sections for predicate curation",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="verify compiled configs are in sync (CI gate); does not write",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if args.extract_specs:
        out_path = extract_specs(args.suite)
        print(f"specs -> {out_path}")
        return 0

    if args.resolve:
        pred_path = COMPILE_DIR / f"{args.suite}.predicates.yaml"
        if not pred_path.is_file():
            raise SystemExit(f"predicate table not found: {pred_path}")
        predicates = yaml.safe_load(pred_path.read_text(encoding="utf-8"))
        resolver = RESOLVERS.get(args.suite)
        if resolver is None:
            raise SystemExit(f"no resolver registered for suite {args.suite!r}")
        kb = resolver(predicates)
        kb_path = COMPILE_DIR / f"{args.suite}.yaml"
        kb_path.parent.mkdir(parents=True, exist_ok=True)
        kb_path.write_text(
            "# 编译知识库（生成物）：--resolve 从判据表+上游模型生成；"
            "人工修正会被下次 --resolve 覆盖，\n"
            "# 持久标注请改 .predicates.yaml。\n"
            + yaml.safe_dump(kb, allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )
        logger.info("resolved KB -> %s (%d tasks)", kb_path, len(kb["tasks"]))

    outputs = build_outputs(args.suite)
    if args.check:
        errors = check_outputs(outputs)
        print(
            f"compile --check {args.suite} | files={len(outputs)} "
            f"errors={len(errors)}"
        )
        for error in errors:
            logger.error("%s", error)
        return 1 if errors else 0

    write_outputs(outputs)
    print(f"compiled {args.suite} -> {len(outputs)} files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
