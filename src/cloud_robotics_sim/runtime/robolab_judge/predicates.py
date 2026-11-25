"""Scalar transcription of RoboLab's success conditionals (Genesis runtime).

Re-implements, with numpy scalars, the 14 conditional functions the 53 EFE
RoboLab tasks use, following ``robolab/core/task/conditionals.py`` +
``predicate_logic.py`` + ``geometry_utils.py`` semantics:

* container checks are centroid-in-convex-hull tests on the exporter's baked
  hulls (``planes_open_top`` / ``planes_full``);
* ``object_on_top`` = ``is_supported_on_surface`` (contact-force cone) AND
  ``centroid_in_footprint``;
* directional checks (left/right/front/behind) run in the robot base frame
  with the 45° cone rule, AND-ed with ``level`` when neither contact nor
  gripper-detached is required (upstream default);
* ``objects_placed_in_container_in_order`` latches first-placement steps in
  the world state's predicate storage.

Every function takes the :class:`RobolabWorldState` as ``world`` and returns
a plain ``bool``.
"""

from __future__ import annotations

import math
from functools import reduce
from typing import Any, Callable

import numpy as np

from .world_state import RobolabJudgeError, RobolabWorldState

# ----------------------------------------------------------------------
# logic helpers (upstream predicate_logic._and/_not/evaluate_logicals)
# ----------------------------------------------------------------------


def _and(a: bool, b: bool) -> bool:
    return bool(a and b)


def _not(a: bool) -> bool:
    return not a


def evaluate_logicals(results: list[bool], logical: str, n: int = 1) -> bool:
    """Combine per-object results by ``all``/``any``/``choose`` (upstream)."""
    if logical == "all":
        return all(results)
    if logical == "any":
        return any(results)
    if logical == "choose":
        return results.count(True) == n
    raise ValueError(f"Invalid logical: {logical}")


def evaluate_spatial_condition(
    world: RobolabWorldState,
    object: str | list[str],
    condition_func: Callable[[RobolabWorldState, str], bool],
    logical: str = "all",
    k: int = 1,
) -> bool:
    """Evaluate ``condition_func`` over one or many objects (scalar path)."""
    if logical not in ("any", "all", "choose"):
        raise ValueError(f"Invalid logical: {logical}")
    objects = [object] if isinstance(object, str) else list(object)
    results = [condition_func(world, obj) for obj in objects]
    return evaluate_logicals(results, logical, k)


# ----------------------------------------------------------------------
# containment primitives (upstream _obj_centroid_in_container et al.)
# ----------------------------------------------------------------------


def inside(
    world: RobolabWorldState, inside_obj: str, outside_obj: str, tolerance: float = 0.0
) -> bool:
    """Object hull-centroid inside the container's open-top hull."""
    return world.centroid_in_hull(inside_obj, outside_obj, "planes_open_top")


def in_opentop_container(
    world: RobolabWorldState, inside_obj: str, outside_obj: str, tolerance: float = 0.0
) -> bool:
    """Alias of :func:`inside` (open-top container model)."""
    return world.centroid_in_hull(inside_obj, outside_obj, "planes_open_top")


def enclosed(
    world: RobolabWorldState, inside_obj: str, outside_obj: str, tolerance: float = 0.0
) -> bool:
    """Object hull-centroid inside the container's closed hull."""
    return world.centroid_in_hull(inside_obj, outside_obj, "planes_full")


def centroid_in_footprint(
    world: RobolabWorldState, obj: str, surface: str, tolerance: float = 0.01
) -> bool:
    """Object centroid xy within the surface AABB footprint (z ignored)."""
    surface_corners, _ = world.get_bbox(surface)
    _, centroid = world.get_bbox(obj)
    min_x, max_x = surface_corners[:, 0].min(), surface_corners[:, 0].max()
    min_y, max_y = surface_corners[:, 1].min(), surface_corners[:, 1].max()
    return bool(
        min_x - tolerance <= centroid[0] <= max_x + tolerance
        and min_y - tolerance <= centroid[1] <= max_y + tolerance
    )


# ----------------------------------------------------------------------
# vertical primitives (upstream _vertical_check)
# ----------------------------------------------------------------------


def _vertical_check(
    world: RobolabWorldState,
    obj: str,
    surface: str,
    tolerance: float,
    z_margin: float,
    mode: str,
    use_max_z: bool,
    obj_above: bool,
) -> bool:
    surface_corners, _ = world.get_bbox(surface)
    ref_z = surface_corners[:, 2].max() if use_max_z else surface_corners[:, 2].min()
    _, centroid = world.get_bbox(obj)
    xy_ok = (
        surface_corners[:, 0].min() - tolerance
        <= centroid[0]
        <= surface_corners[:, 0].max() + tolerance
        and surface_corners[:, 1].min() - tolerance
        <= centroid[1]
        <= surface_corners[:, 1].max() + tolerance
    )
    if mode == "centroid":
        z_ok = (
            centroid[2] >= ref_z + z_margin
            if obj_above
            else centroid[2] <= ref_z - z_margin
        )
        return bool(xy_ok and z_ok)
    obj_corners, _ = world.get_bbox(obj)
    if obj_above:
        z_ok = bool((obj_corners[:, 2] >= ref_z + z_margin).all())
    else:
        z_ok = bool((obj_corners[:, 2] <= ref_z - z_margin).all())
    return bool(xy_ok and z_ok)


def above_top(
    world: RobolabWorldState,
    above_obj: str,
    surface: str,
    tolerance: float = 0.01,
    z_margin: float = 0.0,
    mode: str = "bbox",
) -> bool:
    """Object above the reference's top (bbox or centroid mode)."""
    return _vertical_check(
        world, above_obj, surface, tolerance, z_margin, mode, True, True
    )


def above_bottom(
    world: RobolabWorldState,
    above_obj: str,
    surface: str,
    tolerance: float = 0.01,
    z_margin: float = 0.0,
    mode: str = "bbox",
) -> bool:
    """Object above the reference's bottom (bbox or centroid mode)."""
    return _vertical_check(
        world, above_obj, surface, tolerance, z_margin, mode, False, True
    )


# ----------------------------------------------------------------------
# alignment / state primitives
# ----------------------------------------------------------------------


def center_of(
    world: RobolabWorldState, obj: str, reference_object: str, tolerance: float = 0.01
) -> bool:
    """Object centroid XY-aligned with the reference centroid."""
    c1 = world.get_centroid(obj)
    c2 = world.get_centroid(reference_object)
    return bool(np.allclose(c1[:2], c2[:2], atol=tolerance))


def level(
    world: RobolabWorldState, obj: str, reference_object: str, tolerance: float = 0.1
) -> bool:
    """Object centroid z within tolerance of the reference centroid z."""
    c1 = world.get_centroid(obj)
    c2 = world.get_centroid(reference_object)
    return bool(abs(c1[2] - c2[2]) <= tolerance)


def stationary(
    world: RobolabWorldState,
    obj: str,
    linear_threshold: float = 0.01,
    angular_threshold: float = 0.1,
    check_angular: bool = True,
) -> bool:
    """Object linear (and optionally angular) velocity below thresholds."""
    velocity = world.get_velocity(obj)
    result = bool(np.linalg.norm(velocity[:3]) < linear_threshold)
    if result and check_angular:
        result = bool(np.linalg.norm(velocity[3:]) < angular_threshold)
    return result


def upright(
    world: RobolabWorldState, obj: str, tolerance: float = 0.1, up_axis: str = "z"
) -> bool:
    """Local up-axis aligned with world up (cos tolerance)."""
    _, quat = world.get_pose(obj)
    w, x, y, z = (float(v) for v in quat)
    axis_idx = {"x": 0, "y": 1, "z": 2}[up_axis.lower()]
    if axis_idx == 0:
        up_z = 2 * (x * z - w * y)
    elif axis_idx == 1:
        up_z = 2 * (y * z + w * x)
    else:
        up_z = 1 - 2 * (x * x + y * y)
    return bool(up_z >= math.cos(tolerance))


# ----------------------------------------------------------------------
# contact primitives
# ----------------------------------------------------------------------


def in_contact(
    world: RobolabWorldState,
    object1: str | list[str],
    object2: str | list[str],
    force_threshold: float = 0.1,
) -> bool:
    """ALL pairs in contact (upstream all-pairs semantics)."""
    list1 = [object1] if isinstance(object1, str) else list(object1)
    list2 = [object2] if isinstance(object2, str) else list(object2)
    return all(
        world.in_contact(o1, o2, force_threshold) for o1 in list1 for o2 in list2
    )


def gripper_detached(
    world: RobolabWorldState, obj: str, gripper_name: str | list[str]
) -> bool:
    """Object touches NONE of the given grippers (upstream list rule)."""
    names = [gripper_name] if isinstance(gripper_name, str) else list(gripper_name)
    return reduce(
        _and, [_not(in_contact(world, obj, name, 0.1)) for name in names], True
    )


# ----------------------------------------------------------------------
# directional primitives (upstream spatial_condition_check_vector_based)
# ----------------------------------------------------------------------


def _directional_check(
    world: RobolabWorldState,
    obj: str,
    reference_object: str,
    condition: str,
    frame_of_reference: str = "robot",
    mirrored: bool = False,
    cone_deg: int = 45,
) -> bool:
    pos1, _ = world.get_pose(obj)
    pos2, _ = world.get_pose(reference_object)
    vector = pos1 - pos2
    if frame_of_reference != "world":
        _, ref_quat = world.get_pose(frame_of_reference)
        # Both poses share the frame transform, so only the vector rotates.
        w, x, y, z = ref_quat
        rot = np.array(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
            ]
        )
        vector = rot.T @ vector
    vx, vy = float(vector[0]), float(vector[1])
    norm_xy = math.hypot(vx, vy)
    if norm_xy <= 1e-6:
        return False
    cos_cone = math.cos(math.radians(cone_deg))
    if (condition == "left_of" and not mirrored) or (
        condition == "right_of" and mirrored
    ):
        return vy > 0 and vy / norm_xy >= cos_cone
    if (condition == "right_of" and not mirrored) or (
        condition == "left_of" and mirrored
    ):
        return vy < 0 and -vy / norm_xy >= cos_cone
    if (condition == "behind" and not mirrored) or (
        condition == "in_front_of" and mirrored
    ):
        return vx > 0 and vx / norm_xy >= cos_cone
    if (condition == "in_front_of" and not mirrored) or (
        condition == "behind" and mirrored
    ):
        return vx < 0 and -vx / norm_xy >= cos_cone
    raise ValueError(f"Invalid spatial condition: {condition}")


def _make_directional(condition: str) -> Callable[..., bool]:
    def check(
        world: RobolabWorldState,
        obj: str,
        reference_object: str,
        frame_of_reference: str = "robot",
        mirrored: bool = False,
        cone_deg: int = 45,
    ) -> bool:
        return _directional_check(
            world,
            obj,
            reference_object,
            condition,
            frame_of_reference,
            mirrored,
            cone_deg,
        )

    return check


left_of = _make_directional("left_of")
right_of = _make_directional("right_of")
in_front_of = _make_directional("in_front_of")
behind = _make_directional("behind")


# ----------------------------------------------------------------------
# stacking (upstream check_stacked)
# ----------------------------------------------------------------------


def check_stacked(
    world: RobolabWorldState,
    objects: list[str],
    order: str | None = None,
    tolerance: float = 0.01,
) -> bool:
    """Objects stacked, optionally in the given bottom/top order."""
    if order is not None and order not in ("bottom_to_top", "top_to_bottom"):
        raise ValueError(f"Invalid order: {order}")
    if len(objects) < 2:
        return True

    def pair_ok(upper: str, lower: str) -> bool:
        contact = world.in_contact(upper, lower, 0.1)
        on_top = above_top(world, upper, lower, tolerance)
        on_bottom = above_bottom(world, upper, lower, tolerance=0)
        return bool(contact and (on_top or on_bottom))

    if order == "bottom_to_top":
        return all(pair_ok(objects[i + 1], objects[i]) for i in range(len(objects) - 1))
    if order == "top_to_bottom":
        return all(pair_ok(objects[i], objects[i + 1]) for i in range(len(objects) - 1))
    positions = [(obj, world.get_pose(obj)[0][2]) for obj in objects]
    sorted_objects = [obj for obj, _ in sorted(positions, key=lambda item: -item[1])]
    return all(
        pair_ok(sorted_objects[j], sorted_objects[j + 1])
        for j in range(len(sorted_objects) - 1)
    )


# ----------------------------------------------------------------------
# the 14 conditionals (upstream conditionals.py signatures, scalar)
# ----------------------------------------------------------------------


def object_grabbed(
    world: RobolabWorldState, object: str, gripper_name: str | list[str] = "gripper"
) -> bool:
    """Object in contact with the gripper."""
    return in_contact(world, object, gripper_name)


def object_dropped(
    world: RobolabWorldState, object: str, gripper_name: str | list[str] = "gripper"
) -> bool:
    """Object in contact with none of the given grippers."""
    return gripper_detached(world, object, gripper_name)


def object_above(
    world: RobolabWorldState,
    object: str | list[str],
    reference_object: str,
    tolerance: float = 0.01,
    z_margin: float = 0.0,
    mode: str = "bbox",
    require_contact_with: Any = False,
    require_gripper_detached: bool = False,
    gripper_name: str | list[str] = "gripper",
    logical: str = "all",
    k: int = 1,
) -> bool:
    """Object geometrically above the reference top (``z_margin`` lift)."""

    def condition(w: RobolabWorldState, obj: str) -> bool:
        result = above_top(w, obj, reference_object, tolerance, z_margin, mode)
        if require_contact_with is True:
            result = _and(result, in_contact(w, obj, reference_object))
        elif require_contact_with:
            result = _and(result, in_contact(w, obj, require_contact_with))
        if require_gripper_detached:
            result = _and(result, gripper_detached(w, obj, gripper_name))
        return result

    return evaluate_spatial_condition(world, object, condition, logical, k)


def object_picked_up(
    world: RobolabWorldState,
    object: str,
    surface: str,
    distance: float = 0.05,
) -> bool:
    """Object grabbed and lifted ``distance`` above the surface."""
    return _and(
        object_grabbed(world, object),
        object_above(world, object=object, reference_object=surface, z_margin=distance),
    )


def object_in_container(
    world: RobolabWorldState,
    object: str | list[str],
    container: str,
    tolerance: float = 0.01,
    require_contact_with: Any = False,
    require_gripper_detached: bool = False,
    require_stationary: bool = False,
    stationary_threshold: float = 0.05,
    gripper_name: str | list[str] = "gripper",
    logical: str = "all",
    k: int = 1,
) -> bool:
    """Objects in an open-top container (hull centroid test)."""

    def condition(w: RobolabWorldState, obj: str) -> bool:
        result = in_opentop_container(w, obj, container, tolerance)
        if require_contact_with is True:
            result = _and(result, in_contact(w, obj, container))
        elif require_contact_with:
            result = _and(result, in_contact(w, obj, require_contact_with))
        if require_gripper_detached:
            result = _and(result, gripper_detached(w, obj, gripper_name))
        if require_stationary:
            result = _and(
                result,
                stationary(
                    w, obj, linear_threshold=stationary_threshold, check_angular=False
                ),
            )
        return result

    return evaluate_spatial_condition(world, object, condition, logical, k)


def object_on_top(
    world: RobolabWorldState,
    object: str | list[str],
    reference_object: str,
    tolerance: float = 0.01,
    require_contact_with: Any = None,
    require_gripper_detached: bool = False,
    gripper_name: str | list[str] = "gripper",
    logical: str = "all",
    k: int = 1,
) -> bool:
    """Objects stably supported on the reference top (force cone + footprint)."""

    def condition(w: RobolabWorldState, obj: str) -> bool:
        result = w.is_supported_on_surface(obj, reference_object)
        result = _and(
            result, centroid_in_footprint(w, obj, reference_object, tolerance)
        )
        if require_contact_with is not None:
            result = _and(result, in_contact(w, obj, require_contact_with))
        if require_gripper_detached:
            result = _and(result, gripper_detached(w, obj, gripper_name))
        return result

    return evaluate_spatial_condition(world, object, condition, logical, k)


def object_on_center(
    world: RobolabWorldState,
    object: str | list[str],
    reference_object: str,
    tolerance: float = 0.01,
    require_contact_with: Any = False,
    require_gripper_detached: bool = False,
    gripper_name: str | list[str] = "gripper",
    logical: str = "all",
    k: int = 1,
) -> bool:
    """Objects centered on the reference (XY alignment)."""

    def condition(w: RobolabWorldState, obj: str) -> bool:
        result = center_of(w, obj, reference_object, tolerance)
        if require_contact_with is True:
            result = _and(result, in_contact(w, obj, reference_object))
        elif require_contact_with:
            result = _and(result, in_contact(w, obj, require_contact_with))
        if require_gripper_detached:
            result = _and(result, gripper_detached(w, obj, gripper_name))
        return result

    return evaluate_spatial_condition(world, object, condition, logical, k)


def _make_directional_conditional(
    directional: Callable[..., bool],
) -> Callable[..., bool]:
    def conditional(
        world: RobolabWorldState,
        object: str | list[str],
        reference_object: str,
        frame_of_reference: str = "robot",
        mirrored: bool = False,
        cone_deg: int = 45,
        require_contact_with: Any = False,
        require_gripper_detached: bool = False,
        gripper_name: str | list[str] = "gripper",
        logical: str = "all",
        k: int = 1,
    ) -> bool:
        def condition(w: RobolabWorldState, obj: str) -> bool:
            result = directional(
                w, obj, reference_object, frame_of_reference, mirrored, cone_deg
            )
            if not require_contact_with and not require_gripper_detached:
                result = _and(result, level(w, obj, reference_object))
            if require_contact_with is True:
                result = _and(result, in_contact(w, obj, reference_object))
            elif require_contact_with:
                result = _and(result, in_contact(w, obj, require_contact_with))
            if require_gripper_detached:
                result = _and(result, gripper_detached(w, obj, gripper_name))
            return result

        return evaluate_spatial_condition(world, object, condition, logical, k)

    return conditional


object_left_of = _make_directional_conditional(left_of)
object_right_of = _make_directional_conditional(right_of)
object_in_front_of = _make_directional_conditional(in_front_of)
object_behind = _make_directional_conditional(behind)


def object_inside(
    world: RobolabWorldState,
    object: str | list[str],
    container: str,
    tolerance: float = 0.01,
    require_contact_with: Any = False,
    require_gripper_detached: bool = False,
    gripper_name: str | list[str] = "gripper",
    logical: str = "all",
    k: int = 1,
) -> bool:
    """Object centroids inside the container hull."""

    def condition(w: RobolabWorldState, obj: str) -> bool:
        result = inside(w, obj, container, tolerance)
        if require_contact_with is True:
            result = _and(result, in_contact(w, obj, container))
        elif require_contact_with:
            result = _and(result, in_contact(w, obj, require_contact_with))
        if require_gripper_detached:
            result = _and(result, gripper_detached(w, obj, gripper_name))
        return result

    return evaluate_spatial_condition(world, object, condition, logical, k)


def object_outside_of(
    world: RobolabWorldState,
    object: str | list[str],
    container: str,
    tolerance: float = 0.01,
    require_contact_with: Any = False,
    require_gripper_detached: bool = False,
    gripper_name: str | list[str] = "gripper",
    logical: str = "all",
    k: int = 1,
) -> bool:
    """Objects outside the container (not open-top-contained)."""

    def condition(w: RobolabWorldState, obj: str) -> bool:
        result = _not(in_opentop_container(w, obj, container, tolerance))
        if require_contact_with is True:
            result = _and(result, in_contact(w, obj, container))
        elif require_contact_with:
            result = _and(result, in_contact(w, obj, require_contact_with))
        if require_gripper_detached:
            result = _and(result, gripper_detached(w, obj, gripper_name))
        return result

    return evaluate_spatial_condition(world, object, condition, logical, k)


def object_upright(
    world: RobolabWorldState,
    object: str | list[str],
    tolerance: float = 0.1,
    up_axis: str = "z",
    require_contact_with: Any = False,
    require_gripper_detached: bool = False,
    gripper_name: str | list[str] = "gripper",
    logical: str = "all",
    k: int = 1,
) -> bool:
    """Objects standing upright (local up-axis near world up)."""

    def condition(w: RobolabWorldState, obj: str) -> bool:
        result = upright(w, obj, tolerance, up_axis)
        if require_contact_with is True:
            raise ValueError(
                "object_upright(require_contact_with=True) is invalid: "
                "object_upright has no reference_object."
            )
        if require_contact_with:
            result = _and(result, in_contact(w, obj, require_contact_with))
        if require_gripper_detached:
            result = _and(result, gripper_detached(w, obj, gripper_name))
        return result

    return evaluate_spatial_condition(world, object, condition, logical, k)


def object_outside_of_and_on_surface(
    world: RobolabWorldState,
    object: str | list[str],
    container: str,
    surface: str,
    tolerance: float = 0.01,
    require_gripper_detached: bool = False,
    gripper_name: str | list[str] = "gripper",
    logical: str = "all",
    k: int = 1,
) -> bool:
    """Objects outside a container AND supported on a surface."""

    def condition(w: RobolabWorldState, obj: str) -> bool:
        result = _and(
            _not(in_opentop_container(w, obj, container, tolerance)),
            w.is_supported_on_surface(obj, surface),
        )
        if require_gripper_detached:
            result = _and(result, gripper_detached(w, obj, gripper_name))
        return result

    return evaluate_spatial_condition(world, object, condition, logical, k)


def stacked(
    world: RobolabWorldState,
    objects: list[str],
    order: str | None = None,
    tolerance: float = 0.01,
) -> bool:
    """Objects stacked in the given order (``"None"`` -> any order)."""
    if order == "None":
        order = None
    return check_stacked(world, list(objects), order, tolerance)


def objects_placed_in_container_in_order(
    world: RobolabWorldState,
    objects: list[str],
    container: str,
    tolerance: float = 0.01,
    require_contact_with: Any = True,
    require_gripper_detached: bool = True,
    gripper_name: str | list[str] = "gripper",
    strict: bool = False,
    key: str | None = None,
) -> bool:
    """Stateful: every object placed in ``container`` in the listed order."""
    objects = list(objects)
    state_key = key or f"placed_in_order::{container}::{','.join(objects)}"

    def _make_state() -> dict:
        return {
            "first_placed_step": {obj: -1 for obj in objects},
            "__reset__": lambda env_ids: None,
        }

    state = world.get_or_init_predicate_state(state_key, _make_state)
    first_placed: dict[str, int] = state["first_placed_step"]
    ep_step = world.episode_step

    def _currently_placed(obj: str) -> bool:
        result = in_opentop_container(world, obj, container, tolerance)
        if require_contact_with is True:
            result = _and(result, in_contact(world, obj, container))
        elif require_contact_with:
            result = _and(result, in_contact(world, obj, require_contact_with))
        if require_gripper_detached:
            result = _and(result, gripper_detached(world, obj, gripper_name))
        return result

    currently = {obj: _currently_placed(obj) for obj in objects}
    for obj in objects:
        if first_placed[obj] < 0 and currently[obj]:
            first_placed[obj] = ep_step

    all_in = all(currently[obj] for obj in objects)
    ordered = True
    for a, b in zip(objects[:-1], objects[1:]):
        fa, fb = first_placed[a], first_placed[b]
        if fa < 0 or fb < 0:
            ordered = False
            break
        if strict:
            if not fa < fb:
                ordered = False
                break
        elif not fa <= fb:
            ordered = False
            break
    return bool(all_in and ordered)


#: func name -> conditional, for the judge dispatcher.
CONDITIONALS: dict[str, Callable[..., bool]] = {
    "object_grabbed": object_grabbed,
    "object_dropped": object_dropped,
    "object_above": object_above,
    "object_picked_up": object_picked_up,
    "object_in_container": object_in_container,
    "object_on_top": object_on_top,
    "object_on_center": object_on_center,
    "object_left_of": object_left_of,
    "object_right_of": object_right_of,
    "object_in_front_of": object_in_front_of,
    "object_behind": object_behind,
    "object_inside": object_inside,
    "object_outside_of": object_outside_of,
    "object_upright": object_upright,
    "object_outside_of_and_on_surface": object_outside_of_and_on_surface,
    "stacked": stacked,
    "objects_placed_in_container_in_order": objects_placed_in_container_in_order,
}


def dispatch(world: RobolabWorldState, func: str, params: dict) -> bool:
    """Evaluate one conditional by name (the task's success DoneTerm)."""
    fn = CONDITIONALS.get(func)
    if fn is None:
        raise RobolabJudgeError(f"unsupported robolab conditional {func!r}")
    # Upstream's choose-count kwarg is ``K`` (ruff N803 here → ``k``).
    normalized = {("k" if key == "K" else key): value for key, value in params.items()}
    return bool(fn(world, **normalized))
