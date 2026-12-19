"""Small programs shared by the world_authoring tests.

Everything here is plain data in the JSON form a ``ProgramAST`` accepts, so the
tests read like the documents an agent or a tool would exchange.
"""

from __future__ import annotations

import copy
from collections.abc import Callable
from typing import Any

HALF_PI = 1.5707963267948966
MESH_REF = "sha256:" + "ab" * 32

Mutator = Callable[[dict[str, Any]], object]


def catalog(value: Any, unit: str = "m") -> dict[str, Any]:
    """Return a parameter backed by a catalog entry."""
    return {
        "value": value,
        "unit": unit,
        "source": "catalog",
        "provenance_ref": {
            "kind": "catalog",
            "catalog": "ikea",
            "catalog_version": "2024",
            "entry_id": "METOD-60",
        },
    }


def assumed(value: Any, unit: str = "m") -> dict[str, Any]:
    """Return an assumed parameter."""
    return {"value": value, "unit": unit, "source": "assumed"}


def measured(value: Any, unit: str = "m") -> dict[str, Any]:
    """Return a measured parameter with its measurement receipt."""
    return {
        "value": value,
        "unit": unit,
        "source": "measured",
        "provenance_ref": {
            "kind": "measurement",
            "receipt_id": "m-1",
            "observation_id": "view-0",
            "algorithm": "free_space_obb",
            "algorithm_version": "1.0",
            "measured_value": value,
            "valid_points": 120,
            "mask_coverage": 0.9,
            "residual": 0.004,
        },
    }


def fitted(value: Any, low: float, high: float, unit: str = "m") -> dict[str, Any]:
    """Return a fitted parameter with bounds and its fit receipt."""
    return {
        "value": value,
        "unit": unit,
        "source": "fitted",
        "bounds": [low, high],
        "provenance_ref": {
            "kind": "fit",
            "receipt_id": "f-1",
            "optimizer": "cem",
            "optimizer_version": "1.0",
            "initial_value": 0.5,
            "accepted_value": value,
            "loss_before": {"silhouette": 0.4, "depth": 0.02},
            "loss_after": {"silhouette": 0.1, "depth": 0.004},
            "admission_report": "admit-1",
        },
    }


def box(size: tuple[Any, Any, Any]) -> dict[str, Any]:
    """Return a box node."""
    return {"kind": "box", "size": list(size)}


def placed(
    geometry: dict[str, Any],
    translate: tuple[Any, Any, Any] | None = None,
    rotation: dict[str, Any] | None = None,
    scale: Any = None,
) -> dict[str, Any]:
    """Return a transform node around ``geometry``."""
    node: dict[str, Any] = {"kind": "transform", "geometry": geometry}
    if translate is not None:
        node["translate"] = list(translate)
    if rotation is not None:
        node["rotation"] = rotation
    if scale is not None:
        node["scale"] = scale
    return node


def cabinet_program() -> dict[str, Any]:
    """Return a cabinet whose hinged door opens towards ``-y`` for positive angles."""
    panel = box(("door_w", "door_t", "cab_h"))
    return {
        "schema_version": 1,
        "params": {
            "cab_w": catalog(0.6),
            "cab_d": measured(0.4),
            "cab_h": fitted(0.8, 0.5, 1.0),
            "gap": assumed(0.01),
            "door_w": assumed("cab_w - 2*gap"),
            "door_t": assumed(0.02),
            "handle_inset": assumed(0.05),
            "handle_len": assumed(0.12),
            "handle_r": assumed(0.01),
            "hinge_max": assumed(1.7453292519943295, "rad"),
            "half_pi": assumed(HALF_PI, "rad"),
        },
        "parts": [
            {
                "part_id": "body",
                "visual": [box(("cab_w", "cab_d", "cab_h"))],
                "collision": [box(("cab_w", "cab_d", "cab_h"))],
                "density_kg_m3": 600,
            },
            {
                "part_id": "door",
                "visual": [
                    placed(panel, ("door_w/2", "-door_t/2", "cab_h/2")),
                    {
                        "kind": "union_parts",
                        "children": [
                            placed(
                                {
                                    "kind": "cylinder",
                                    "radius": "handle_r",
                                    "height": "handle_len",
                                    "segments": 12,
                                },
                                (
                                    "door_w - handle_inset",
                                    "-door_t - handle_r",
                                    "cab_h/2",
                                ),
                                {"kind": "rpy", "rpy": [0, "half_pi", 0]},
                            )
                        ],
                    },
                ],
                "collision": [placed(panel, ("door_w/2", "-door_t/2", "cab_h/2"))],
            },
        ],
        "joints": [
            {
                "joint_id": "hinge",
                "parent": "body",
                "child": "door",
                "joint_type": "revolute",
                "origin_xyz": ["-cab_w/2", "-cab_d/2", 0],
                "axis": [0, 0, -1],
                "lower": 0,
                "upper": "hinge_max",
                "q0": 0,
                "effort": 5,
                "velocity": 2,
            }
        ],
    }


def drawer_program() -> dict[str, Any]:
    """Return a box with a sliding drawer and a fixed lid."""
    return {
        "schema_version": 1,
        "params": {
            "w": catalog(0.5),
            "d": assumed(0.4),
            "t": assumed(0.02),
            "travel": assumed(0.3),
            "drawer_w": assumed("w - 2*t"),
        },
        "parts": [
            {
                "part_id": "body",
                "visual": [box(("w", "d", "w"))],
                "collision": [box(("w", "d", "w"))],
            },
            {
                "part_id": "drawer",
                "visual": [placed(box(("drawer_w", "d", "t")), (0, 0, "-w/4"))],
                "collision": [box(("drawer_w", "d", "t"))],
            },
            {
                "part_id": "lid",
                "visual": [box(("w", "d", "t"))],
                "collision": [box(("w", "d", "t"))],
            },
        ],
        "joints": [
            {
                "joint_id": "slide",
                "parent": "body",
                "child": "drawer",
                "joint_type": "prismatic",
                "origin_xyz": [0, 0, "-w/4"],
                "axis": [0, -1, 0],
                "lower": 0,
                "upper": "travel",
                "q0": 0,
                "effort": 40,
                "velocity": 0.5,
            },
            {
                "joint_id": "lid_mount",
                "parent": "body",
                "child": "lid",
                "joint_type": "fixed",
                "origin_xyz": [0, 0, "w/2 + t/2"],
            },
        ],
    }


def edited(program: dict[str, Any], mutate: Mutator) -> dict[str, Any]:
    """Return a deep copy of ``program`` with ``mutate`` applied to it."""
    copy_of = copy.deepcopy(program)
    mutate(copy_of)
    return copy_of


def mesh_ref_part() -> dict[str, Any]:
    """Return a convex-part node that references :data:`MESH_REF`."""
    return {"kind": "convex_part", "mesh_ref": MESH_REF}


def square(half: float) -> list[tuple[float, float]]:
    """Return a counter-clockwise unit square of half extent ``half``."""
    h = half
    return [(-h, -h), (h, -h), (h, h), (-h, h)]


def polygon_part(points: list[tuple[Any, Any]], depth: Any = 0.1) -> dict[str, Any]:
    """Return an extruded-polygon node."""
    return {
        "kind": "extruded_polygon",
        "points_2d": [list(p) for p in points],
        "depth": depth,
    }


def prism_volume(points: list[tuple[float, float]], depth: float) -> float:
    """Return the exact volume of a prism over a convex polygon."""
    area = 0.0
    for (x0, y0), (x1, y1) in zip(points, points[1:] + points[:1]):
        area += x0 * y1 - x1 * y0
    return abs(area) / 2.0 * depth
