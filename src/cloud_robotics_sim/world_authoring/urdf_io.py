"""URDF import and export for articulated assets.

Export writes a :class:`~cloud_robotics_sim.world_authoring.ast.ProgramAST` as
one URDF file and the OBJ meshes it refers to: one visual mesh per visual
entry of a part, one file per convex collision piece, the full inertia tensor
of every link, and actuator limits that are finite, non-zero and inside policy
ceilings. Import reads a URDF back, checks it statically and rebuilds a
program from its shapes.

Conventions are those of URDF: metres, radians, right-handed, ``+z`` up. The
inertia of a link is given about its centre of mass, in the link frame.
"""

from __future__ import annotations

import math
import os
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path, PurePosixPath
from xml.etree import ElementTree as ET
from xml.sax.saxutils import quoteattr

import numpy as np
from numpy.typing import NDArray

from cloud_robotics_sim.world_authoring.ast import (
    Box,
    ConvexPart,
    Cylinder,
    Geometry,
    Joint,
    JointType,
    Part,
    ProgramAST,
    RpyRotation,
    Sphere,
    Transform,
    UnionParts,
    joint_axis,
    joint_limits,
    resolve_vec3,
)
from cloud_robotics_sim.world_authoring.collision import check_convex
from cloud_robotics_sim.world_authoring.errors import WorldAuthoringError
from cloud_robotics_sim.world_authoring.expr import Expr
from cloud_robotics_sim.world_authoring.geometry import Mesh, MeshError, PartGeometry
from cloud_robotics_sim.world_authoring.physics_props import (
    MassProperties,
    check_inertia,
)
from cloud_robotics_sim.world_authoring.schema import ExprVec3

FloatArray = NDArray[np.float64]

__all__ = [
    "DEFAULT_DAMPING",
    "EFFORT_CEILING",
    "JOINT_CLASSES",
    "VELOCITY_CEILING",
    "ActuatorLimits",
    "ImportedProgram",
    "JointClass",
    "JointModel",
    "LinkModel",
    "MeshLoader",
    "Shape",
    "UrdfError",
    "UrdfModel",
    "UrdfPackage",
    "actuator_limits",
    "check_actuator_limits",
    "export_urdf",
    "read_obj",
    "read_urdf",
    "resolve_in_package",
    "safe_relative_path",
    "to_program",
    "write_obj",
]


class UrdfError(WorldAuthoringError):
    """A URDF file or a package path cannot be used."""


def _exprs(values: Sequence[float]) -> ExprVec3:
    """Three numbers as constant expressions."""
    return (Expr(float(values[0])), Expr(float(values[1])), Expr(float(values[2])))


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


def safe_relative_path(*parts: str) -> str:
    """Join ``parts`` into a package-relative POSIX path that cannot escape.

    Args:
        parts: Path segments: plain names without separators.

    Returns:
        The segments joined by ``/``.

    Raises:
        UrdfError: A segment is empty, holds a separator, a drive letter or a
            leading dot, or is a dot entry.
    """
    for part in parts:
        if not _NAME_RE.match(part):
            raise UrdfError(f"{part!r} is not a package path segment")
    return "/".join(parts)


def resolve_in_package(root: Path, reference: str) -> Path:
    """Resolve a mesh reference of a URDF to a path inside ``root``.

    ``package://<name>/...`` references and plain relative POSIX paths are
    accepted. Anything that leaves ``root`` is refused before a file is
    opened: absolute paths, ``..``, backslashes, drive letters and symbolic
    links that point out of the package.

    Args:
        root: Package directory.
        reference: File name as written in the URDF.

    Returns:
        The path inside ``root``. It may not exist.

    Raises:
        UrdfError: The reference is absolute, malformed or escapes ``root``.
    """
    cleaned = reference.strip()
    if cleaned.startswith("package://"):
        _, _, cleaned = cleaned[len("package://") :].partition("/")
    candidate = PurePosixPath(cleaned)
    if (
        not cleaned
        or "\\" in cleaned
        or ":" in cleaned
        or candidate.is_absolute()
        or any(part in ("", ".", "..") for part in candidate.parts)
    ):
        raise UrdfError(f"mesh reference {reference!r} must be a relative POSIX path")
    target = root.joinpath(*candidate.parts)
    base = Path(os.path.abspath(root)).resolve()
    resolved = Path(os.path.abspath(target)).resolve()
    if resolved != base and base not in resolved.parents:
        raise UrdfError(f"mesh reference {reference!r} leaves the package directory")
    return target


# ---------------------------------------------------------------------------
# OBJ meshes
# ---------------------------------------------------------------------------


def write_obj(mesh: Mesh) -> str:
    """Write ``mesh`` as Wavefront OBJ text.

    Numbers are written as the shortest decimal strings that read back to the
    same doubles, so writing and reading a mesh gives the same vertices.
    """
    lines = ["# cloud_robotics_sim.world_authoring.urdf_io"]
    lines += [f"v {x!r} {y!r} {z!r}" for x, y, z in mesh.vertices.tolist()]
    lines += [f"f {a + 1} {b + 1} {c + 1}" for a, b, c in mesh.faces.tolist()]
    return "\n".join(lines) + "\n"


def _face_corner(token: str, vertex_count: int) -> int:
    """Vertex index of one face token, zero-based."""
    index = int(token.split("/")[0])
    return index - 1 if index > 0 else vertex_count + index


def read_obj(text: str) -> Mesh:
    """Read a triangle or polygon OBJ text into a mesh.

    Polygons are split into a fan. Face tokens may carry texture and normal
    indices (``f 1/1/1 2/2/2 3/3/3``); only the vertex index is used.

    Raises:
        UrdfError: The text has no solid, or a number or an index is invalid.
    """
    vertices: list[list[float]] = []
    faces: list[int] = []
    try:
        for line in text.splitlines():
            tokens = line.split()
            if tokens[:1] == ["v"] and len(tokens) >= 4:
                vertices.append([float(token) for token in tokens[1:4]])
            elif tokens[:1] == ["f"] and len(tokens) >= 4:
                corners = [_face_corner(token, len(vertices)) for token in tokens[1:]]
                for corner, following in zip(corners[1:-1], corners[2:]):
                    faces.extend((corners[0], corner, following))
    except ValueError as exc:
        raise UrdfError(f"invalid OBJ: {exc}") from exc
    try:
        return Mesh(
            np.asarray(vertices, dtype=np.float64).reshape(-1, 3),
            np.asarray(faces, dtype=np.int64).reshape(-1, 3),
        )
    except (MeshError, ValueError) as exc:
        raise UrdfError(f"invalid OBJ: {exc}") from exc


# ---------------------------------------------------------------------------
# Actuator limits
# ---------------------------------------------------------------------------

#: Largest effort and speed a movable joint may declare in this platform, by
#: joint type. An unset or zero effort means "unbounded" to URDF importers,
#: so both limits must always be present, positive and inside these ceilings.
EFFORT_CEILING: dict[str, float] = {"revolute": 100.0, "prismatic": 500.0}
VELOCITY_CEILING: dict[str, float] = {"revolute": 10.0, "prismatic": 2.0}

#: Damping written for a movable joint that declares none, by joint type.
DEFAULT_DAMPING: dict[str, float] = {"revolute": 0.05, "prismatic": 0.5}

_GRAVITY = 9.81
#: Sliding friction and acceleration a prismatic joint is sized for.
_SLIDE_FRICTION = 0.3
_SLIDE_ACCELERATION = 1.0
#: Safety factor on the torque that holds a part against gravity.
_HOLD_MARGIN = 1.5


@dataclass(frozen=True)
class JointClass:
    """A kind of movable part and the actuator effort and speed it may get.

    Attributes:
        kind: ``revolute`` or ``prismatic``.
        effort_max: Largest effort, in N·m or N.
        velocity: Speed of the joint, in rad/s or m/s.
    """

    kind: str
    effort_max: float
    velocity: float


#: Actuator budget by kind of part: a knob needs little torque and turns
#: fast, a heavy door needs much and moves slowly.
JOINT_CLASSES: dict[str, JointClass] = {
    "knob": JointClass("revolute", 2.0, 6.0),
    "lid": JointClass("revolute", 8.0, 3.0),
    "door": JointClass("revolute", 20.0, 3.0),
    "heavy_door": JointClass("revolute", 80.0, 2.0),
    "drawer": JointClass("prismatic", 80.0, 0.6),
    "slider": JointClass("prismatic", 200.0, 1.0),
}
_DEFAULT_JOINT_CLASS: dict[str, str] = {"revolute": "door", "prismatic": "drawer"}


@dataclass(frozen=True)
class ActuatorLimits:
    """Effort, speed and damping of one joint.

    Attributes:
        effort: Maximum effort, in N·m for a revolute joint and N for a
            prismatic one.
        velocity: Maximum speed, in rad/s or m/s.
        damping: Joint damping, in N·m·s/rad or N·s/m.
        stiffness: Joint stiffness; ``0`` for an undriven joint.
        source: ``declared`` when the program stated effort or velocity,
            ``derived`` when they were sized from the moving part.
    """

    effort: float
    velocity: float
    damping: float = 0.0
    stiffness: float = 0.0
    source: str = "derived"


def check_actuator_limits(joint_type: str, effort: float, velocity: float) -> None:
    """Check that a movable joint's limits are finite, non-zero and bounded.

    Raises:
        UrdfError: ``joint_type`` has no ceiling, or the effort or the speed is
            not finite and positive, or exceeds its ceiling.
    """
    if joint_type not in EFFORT_CEILING:
        raise UrdfError(f"joint type {joint_type!r} has no actuator ceiling")
    for label, value, ceiling in (
        ("effort", effort, EFFORT_CEILING[joint_type]),
        ("velocity", velocity, VELOCITY_CEILING[joint_type]),
    ):
        if not math.isfinite(value) or value <= 0.0:
            raise UrdfError(
                f"{label} must be finite and positive, got {value!r}; "
                "an unset or zero limit is unbounded in URDF"
            )
        if value > ceiling:
            raise UrdfError(f"{label} {value:g} exceeds the ceiling of {ceiling:g}")


def actuator_limits(
    joint_class: str, moving: MassProperties, lever_arm: float | None = None
) -> ActuatorLimits:
    """Size the actuator of a joint from the part it moves and its class.

    A revolute joint gets the torque that holds the moving part against
    gravity with a margin, times the distance between its centre of mass and
    the axis. A prismatic joint gets the force that slides the part against
    friction and accelerates it. Both stay inside the budget of the class and
    never drop below one percent of it.

    Args:
        joint_class: Key of :data:`JOINT_CLASSES`.
        moving: Mass properties of the child part, in its own frame.
        lever_arm: Distance between the centre of mass and the joint axis, in
            metres; ``None`` uses the distance to the child frame origin.

    Raises:
        UrdfError: The class is unknown.
    """
    budget = JOINT_CLASSES.get(joint_class)
    if budget is None:
        raise UrdfError(
            f"unknown joint class {joint_class!r}; choose one of {sorted(JOINT_CLASSES)}"
        )
    floor = 0.01 * budget.effort_max
    if budget.kind == "revolute":
        arm = (
            float(np.linalg.norm(moving.center_of_mass))
            if lever_arm is None
            else lever_arm
        )
        effort = min(
            budget.effort_max, max(_HOLD_MARGIN * moving.mass * _GRAVITY * arm, floor)
        )
    else:
        load = moving.mass * (_SLIDE_FRICTION * _GRAVITY + _SLIDE_ACCELERATION)
        effort = min(budget.effort_max, max(load, floor))
    check_actuator_limits(budget.kind, effort, budget.velocity)
    return ActuatorLimits(effort=effort, velocity=budget.velocity)


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------


def _num(value: float) -> str:
    """Write a number as the shortest text that reads back to the same double."""
    return repr(float(value))


def _vec(values: Sequence[float]) -> str:
    return " ".join(_num(value) for value in values)


def _origin(xyz: Sequence[float], rpy: Sequence[float] = (0.0, 0.0, 0.0)) -> str:
    return f'<origin xyz="{_vec(xyz)}" rpy="{_vec(rpy)}"/>'


def _mesh_element(tag: str, path: str) -> str:
    return (
        f"    <{tag}>\n"
        f"      {_origin((0.0, 0.0, 0.0))}\n"
        f'      <geometry><mesh filename={quoteattr(path)} scale="1 1 1"/></geometry>\n'
        f"    </{tag}>\n"
    )


@dataclass(frozen=True)
class UrdfPackage:
    """A URDF file and the mesh files it refers to.

    Attributes:
        robot_name: Name written in the ``<robot>`` element.
        urdf: Text of the URDF file.
        files: Mesh files by package-relative POSIX path.
        limits: Actuator limits by joint id.
    """

    robot_name: str
    urdf: str
    files: dict[str, str]
    limits: dict[str, ActuatorLimits] = field(default_factory=dict)

    def write_to(self, root: Path) -> list[Path]:
        """Write the meshes and ``model.urdf`` under ``root``; returns the paths."""
        root.mkdir(parents=True, exist_ok=True)
        written: list[Path] = []
        for relative in sorted(self.files):
            target = resolve_in_package(root, relative)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(self.files[relative], encoding="utf-8", newline="\n")
            written.append(target)
        model = resolve_in_package(root, "model.urdf")
        model.write_text(self.urdf, encoding="utf-8", newline="\n")
        written.append(model)
        return written


def _lever_arm(moving: MassProperties, axis: FloatArray) -> float:
    """Distance between the centre of mass of ``moving`` and the joint axis."""
    centre = np.asarray(moving.center_of_mass, dtype=np.float64)
    return float(np.linalg.norm(centre - float(centre @ axis) * axis))


def _link_text(
    part_id: str, part: PartGeometry, mass: MassProperties, files: dict[str, str]
) -> str:
    """URDF text of one link: full inertia, visual meshes, convex collision meshes."""
    if not part.visual and not part.collision:
        raise UrdfError(f"part {part_id!r} has no geometry")
    lines = [f"  <link name={quoteattr(part_id)}>\n", "    <inertial>\n"]
    lines.append(f"      {_origin(mass.center_of_mass)}\n")
    lines.append(f'      <mass value="{_num(mass.mass)}"/>\n')
    inertia = mass.urdf_inertia()
    lines.append(
        "      <inertia "
        + " ".join(f'{name}="{_num(value)}"' for name, value in inertia.items())
        + "/>\n"
    )
    lines.append("    </inertial>\n")
    for index, mesh in enumerate(part.visual):
        path = safe_relative_path("visual", f"{part_id}_{index}.obj")
        files[path] = write_obj(mesh)
        lines.append(_mesh_element("visual", path))
    for piece in part.collision:
        # identical pieces of different links share one file
        path = safe_relative_path("collision", f"{piece.content_hash}.obj")
        files.setdefault(path, write_obj(piece))
        lines.append(_mesh_element("collision", path))
    lines.append("  </link>\n")
    return "".join(lines)


def _joint_text(
    joint: Joint,
    values: Mapping[str, float],
    masses: Mapping[str, MassProperties],
    classes: Mapping[str, str],
    limits: dict[str, ActuatorLimits],
) -> str:
    """URDF text of one joint, with bounded actuator limits for a movable one."""
    label = f"joint {joint.joint_id!r}"
    lines = [
        f'  <joint name={quoteattr(joint.joint_id)} type="{joint.joint_type.value}">\n',
        f"    <parent link={quoteattr(joint.parent)}/>\n",
        f"    <child link={quoteattr(joint.child)}/>\n",
        "    "
        + _origin(
            resolve_vec3(joint.origin_xyz, values, f"{label}.origin_xyz").tolist(),
            resolve_vec3(joint.origin_rpy, values, f"{label}.origin_rpy").tolist(),
        )
        + "\n",
    ]
    if joint.joint_type is JointType.FIXED:
        lines.append("  </joint>\n")
        return "".join(lines)

    kind = joint.joint_type.value
    axis = joint_axis(joint, values)
    bounds = joint_limits(joint, values)
    if bounds is None:
        raise UrdfError(f"{label}: a movable joint needs lower and upper limits")
    if joint.child not in masses:
        raise UrdfError(f"{label} moves a part without mass properties")
    sized = actuator_limits(
        classes.get(joint.joint_id, _DEFAULT_JOINT_CLASS[kind]),
        masses[joint.child],
        _lever_arm(masses[joint.child], axis),
    )
    effort = sized.effort if joint.effort is None else joint.effort
    velocity = sized.velocity if joint.velocity is None else joint.velocity
    check_actuator_limits(kind, effort, velocity)
    damping = DEFAULT_DAMPING[kind] if joint.damping is None else joint.damping
    stiffness = 0.0 if joint.stiffness is None else joint.stiffness
    declared = joint.effort is not None or joint.velocity is not None
    limits[joint.joint_id] = ActuatorLimits(
        effort, velocity, damping, stiffness, "declared" if declared else "derived"
    )
    lines.append(f'    <axis xyz="{_vec(axis.tolist())}"/>\n')
    lines.append(
        "    <limit "
        f'lower="{_num(bounds[0])}" upper="{_num(bounds[1])}" '
        f'effort="{_num(effort)}" velocity="{_num(velocity)}"/>\n'
    )
    lines.append(f'    <dynamics damping="{_num(damping)}" friction="0"/>\n')
    lines.append("  </joint>\n")
    return "".join(lines)


def export_urdf(
    ast: ProgramAST,
    values: Mapping[str, float],
    geometry: Mapping[str, PartGeometry],
    masses: Mapping[str, MassProperties],
    *,
    joint_classes: Mapping[str, str] | None = None,
    robot_name: str = "asset",
) -> UrdfPackage:
    """Write a program as URDF text and OBJ meshes.

    The collision of a link is one ``<collision>`` per convex piece, stored
    under its content hash. The inertia of a link is its full tensor about its
    centre of mass. A movable joint states finite, non-zero limits: the ones
    it declares, if any, else limits sized from the mass of the part it moves.

    Args:
        ast: The program.
        values: Resolved parameter values.
        geometry: Tessellated geometry by ``part_id``.
        masses: Mass properties by ``part_id``.
        joint_classes: Joint class by joint id; unlisted joints take the
            default class of their type.
        robot_name: Name of the ``<robot>`` element.

    Raises:
        UrdfError: A part has no geometry or no mass properties, a movable
            joint has no limits, a declared limit is not finite, positive and
            bounded, or a joint class is unknown.
    """
    if not _NAME_RE.match(robot_name):
        raise UrdfError(f"robot name {robot_name!r} is not a valid URDF name")
    files: dict[str, str] = {}
    limits: dict[str, ActuatorLimits] = {}
    classes = joint_classes or {}
    body: list[str] = []
    for part in ast.parts:
        if part.part_id not in geometry or part.part_id not in masses:
            raise UrdfError(f"part {part.part_id!r} needs geometry and mass properties")
        body.append(
            _link_text(
                part.part_id, geometry[part.part_id], masses[part.part_id], files
            )
        )
    for joint in ast.joints:
        body.append(_joint_text(joint, values, masses, classes, limits))
    urdf = (
        '<?xml version="1.0"?>\n'
        f"<robot name={quoteattr(robot_name)}>\n" + "".join(body) + "</robot>\n"
    )
    return UrdfPackage(robot_name, urdf, files, limits)


# ---------------------------------------------------------------------------
# Import
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Shape:
    """One ``<visual>`` or ``<collision>`` element of a link.

    Attributes:
        kind: ``box``, ``cylinder``, ``sphere`` or ``mesh``.
        origin_xyz: Position of the shape in the link frame, in metres.
        origin_rpy: Orientation of the shape in the link frame, in radians.
        size: Full extents of a box, with the mesh scale applied.
        radius: Radius of a cylinder or sphere, with the scale applied.
        length: Height of a cylinder, with the scale applied.
        mesh: File the shape refers to, as written in the URDF.
        scale: Mesh scale attribute.
    """

    kind: str
    origin_xyz: tuple[float, float, float]
    origin_rpy: tuple[float, float, float]
    size: tuple[float, float, float] = (0.0, 0.0, 0.0)
    radius: float | None = None
    length: float | None = None
    mesh: str | None = None
    scale: tuple[float, float, float] = (1.0, 1.0, 1.0)


@dataclass(frozen=True)
class LinkModel:
    """One ``<link>`` of a URDF.

    Attributes:
        name: Link name.
        mass: Mass in kg; ``None`` when the link declares no inertia.
        center_of_mass: Centre of mass in the link frame, in metres.
        inertia: The six independent components of the tensor about the
            centre of mass, in kg·m², named as in URDF.
        visuals: Visual shapes.
        collisions: Collision shapes.
    """

    name: str
    mass: float | None
    center_of_mass: tuple[float, float, float]
    inertia: dict[str, float]
    visuals: tuple[Shape, ...]
    collisions: tuple[Shape, ...]


@dataclass(frozen=True)
class JointModel:
    """One ``<joint>`` of a URDF.

    Attributes:
        name: Joint name.
        joint_type: ``fixed``, ``revolute`` or ``prismatic``.
        parent: Name of the parent link.
        child: Name of the child link.
        origin_xyz: Position of the child frame in the parent frame, in metres.
        origin_rpy: Orientation of the child frame in the parent frame.
        axis: Joint axis in the child frame.
        lower: Lower limit, or ``None`` for a fixed joint.
        upper: Upper limit, or ``None``.
        effort: Maximum effort, or ``None``.
        velocity: Maximum speed, or ``None``.
        damping: Joint damping.
        friction: Joint friction.
        mimic: Name of the joint this one follows, or ``None``.
        mimic_multiplier: ``q = multiplier * q_driver + offset``.
        mimic_offset: See ``mimic_multiplier``.
    """

    name: str
    joint_type: str
    parent: str
    child: str
    origin_xyz: tuple[float, float, float]
    origin_rpy: tuple[float, float, float]
    axis: tuple[float, float, float]
    lower: float | None
    upper: float | None
    effort: float | None
    velocity: float | None
    damping: float
    friction: float
    mimic: str | None = None
    mimic_multiplier: float = 1.0
    mimic_offset: float = 0.0


@dataclass(frozen=True)
class UrdfModel:
    """A URDF read and statically checked.

    Attributes:
        name: Robot name.
        links: Links in file order.
        joints: Joints in file order.
    """

    name: str
    links: tuple[LinkModel, ...]
    joints: tuple[JointModel, ...]

    @property
    def root_link(self) -> str:
        """Name of the one link that is nobody's child."""
        children = {joint.child for joint in self.joints}
        return next(link.name for link in self.links if link.name not in children)


def _floats(text: str | None, count: int, where: str) -> tuple[float, ...]:
    """Read ``count`` finite numbers from an attribute."""
    parts = (text or "").split()
    if len(parts) != count:
        raise UrdfError(f"{where}: expected {count} number(s), got {text!r}")
    try:
        values = tuple(float(part) for part in parts)
    except ValueError as exc:
        raise UrdfError(f"{where}: {exc}") from exc
    if not all(math.isfinite(value) for value in values):
        raise UrdfError(f"{where}: numbers must be finite, got {text!r}")
    return values


def _origin_of(
    element: ET.Element, where: str
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Read the ``<origin>`` child of ``element``, defaulting to the identity."""
    origin = element.find("origin")
    if origin is None:
        return (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
    xyz = (
        _floats(origin.get("xyz"), 3, f"{where} origin xyz")
        if origin.get("xyz")
        else (0.0, 0.0, 0.0)
    )
    rpy = (
        _floats(origin.get("rpy"), 3, f"{where} origin rpy")
        if origin.get("rpy")
        else (0.0, 0.0, 0.0)
    )
    return xyz, rpy


def _shape(element: ET.Element, where: str) -> Shape:
    """Read one ``<visual>`` or ``<collision>``."""
    xyz, rpy = _origin_of(element, where)
    geometry = element.find("geometry")
    if geometry is None or len(geometry) == 0:
        raise UrdfError(f"{where}: missing <geometry>")
    solid = geometry[0]
    # a missing scale attribute means "1 1 1" in URDF
    scale = (
        _floats(solid.get("scale"), 3, f"{where} scale")
        if solid.get("scale")
        else (1.0, 1.0, 1.0)
    )
    if any(value <= 0.0 for value in scale):
        raise UrdfError(f"{where}: scale must be positive, got {scale}")
    if solid.tag == "box":
        size = _floats(solid.get("size"), 3, f"{where} box size")
        if any(value <= 0.0 for value in size):
            raise UrdfError(f"{where}: box size must be positive, got {size}")
        return Shape(
            "box",
            _triple(xyz),
            _triple(rpy),
            size=_triple([value * factor for value, factor in zip(size, scale)]),
        )
    if solid.tag == "cylinder":
        radius = _floats(solid.get("radius"), 1, f"{where} cylinder radius")[0]
        length = _floats(solid.get("length"), 1, f"{where} cylinder length")[0]
        if radius <= 0.0 or length <= 0.0:
            raise UrdfError(f"{where}: a cylinder needs a positive radius and length")
        if abs(scale[0] - scale[1]) > 1e-9 * scale[0]:
            raise UrdfError(
                f"{where}: a cylinder needs the same scale in x and y, got {scale}"
            )
        return Shape(
            "cylinder",
            _triple(xyz),
            _triple(rpy),
            radius=radius * scale[0],
            length=length * scale[2],
        )
    if solid.tag == "sphere":
        radius = _floats(solid.get("radius"), 1, f"{where} sphere radius")[0]
        if radius <= 0.0 or len(set(scale)) != 1:
            raise UrdfError(
                f"{where}: a sphere needs a positive radius and a uniform scale"
            )
        return Shape("sphere", _triple(xyz), _triple(rpy), radius=radius * scale[0])
    if solid.tag == "mesh":
        if not solid.get("filename"):
            raise UrdfError(f"{where}: <mesh> without a filename")
        return Shape(
            "mesh",
            _triple(xyz),
            _triple(rpy),
            mesh=solid.get("filename"),
            scale=_triple(scale),
        )
    raise UrdfError(f"{where}: unsupported geometry <{solid.tag}>")


def _triple(values: Sequence[float]) -> tuple[float, float, float]:
    return (values[0], values[1], values[2])


def _link_model(element: ET.Element) -> LinkModel:
    """Read and check one ``<link>``."""
    name = element.get("name")
    if name is None or not _NAME_RE.match(name) or len(name) > 64:
        raise UrdfError(f"link name {name!r} is not a valid URDF name")
    mass: float | None = None
    centre: tuple[float, float, float] = (0.0, 0.0, 0.0)
    inertia: dict[str, float] = {}
    inertial = element.find("inertial")
    if inertial is not None:
        mass_element = inertial.find("mass")
        mass = _floats(
            mass_element.get("value") if mass_element is not None else None,
            1,
            f"link {name!r} mass",
        )[0]
        if mass <= 0.0:
            raise UrdfError(f"link {name!r}: mass must be positive, got {mass!r}")
        centre = _triple(_origin_of(inertial, f"link {name!r} inertial")[0])
        tensor = inertial.find("inertia")
        if tensor is None:
            raise UrdfError(f"link {name!r}: <inertial> without <inertia>")
        inertia = {
            key: _floats(tensor.get(key), 1, f"link {name!r} inertia {key}")[0]
            for key in ("ixx", "ixy", "ixz", "iyy", "iyz", "izz")
        }
        report = check_inertia(_tensor(inertia))
        if not report.ok:
            raise UrdfError(f"link {name!r}: " + "; ".join(report.issues))
    return LinkModel(
        name=name,
        mass=mass,
        center_of_mass=centre,
        inertia=inertia,
        visuals=tuple(
            _shape(item, f"link {name!r} visual") for item in element.findall("visual")
        ),
        collisions=tuple(
            _shape(item, f"link {name!r} collision")
            for item in element.findall("collision")
        ),
    )


def _tensor(inertia: Mapping[str, float]) -> FloatArray:
    """The 3x3 tensor of the six URDF components."""
    return np.array(
        [
            [inertia["ixx"], inertia["ixy"], inertia["ixz"]],
            [inertia["ixy"], inertia["iyy"], inertia["iyz"]],
            [inertia["ixz"], inertia["iyz"], inertia["izz"]],
        ],
        dtype=np.float64,
    )


def _joint_model(element: ET.Element) -> JointModel:
    """Read and check one ``<joint>``."""
    name = element.get("name")
    joint_type = element.get("type")
    if name is None or not _NAME_RE.match(name) or len(name) > 64:
        raise UrdfError(f"joint name {name!r} is not a valid URDF name")
    if joint_type not in ("fixed", "revolute", "prismatic"):
        raise UrdfError(f"joint {name!r}: joint type {joint_type!r} is not supported")
    parent, child = element.find("parent"), element.find("child")
    if (
        parent is None
        or child is None
        or not parent.get("link")
        or not child.get("link")
    ):
        raise UrdfError(f"joint {name!r}: missing parent or child link")
    xyz, rpy = _origin_of(element, f"joint {name!r}")
    dynamics = element.find("dynamics")
    damping = (
        _floats(dynamics.get("damping"), 1, f"joint {name!r} damping")[0]
        if dynamics is not None and dynamics.get("damping")
        else 0.0
    )
    friction = (
        _floats(dynamics.get("friction"), 1, f"joint {name!r} friction")[0]
        if dynamics is not None and dynamics.get("friction")
        else 0.0
    )
    model = JointModel(
        name=name,
        joint_type=joint_type,
        parent=parent.get("link", ""),
        child=child.get("link", ""),
        origin_xyz=_triple(xyz),
        origin_rpy=_triple(rpy),
        axis=(0.0, 0.0, 1.0),
        lower=None,
        upper=None,
        effort=None,
        velocity=None,
        damping=damping,
        friction=friction,
    )
    if joint_type == "fixed":
        if element.find("mimic") is not None:
            raise UrdfError(f"joint {name!r}: a fixed joint cannot mimic another joint")
        return model
    axis_element = element.find("axis")
    limit = element.find("limit")
    if axis_element is None or limit is None:
        raise UrdfError(
            f"joint {name!r}: a movable joint needs an <axis> and a <limit>"
        )
    axis = np.asarray(_floats(axis_element.get("xyz"), 3, f"joint {name!r} axis"))
    if abs(float(np.linalg.norm(axis)) - 1.0) > 1e-6:
        raise UrdfError(
            f"joint {name!r}: axis must be a unit vector, got {axis.tolist()}"
        )
    lower = _floats(limit.get("lower"), 1, f"joint {name!r} lower")[0]
    upper = _floats(limit.get("upper"), 1, f"joint {name!r} upper")[0]
    if lower > upper:
        raise UrdfError(
            f"joint {name!r}: lower limit {lower:g} is above upper limit {upper:g}"
        )
    effort = _floats(limit.get("effort"), 1, f"joint {name!r} effort")[0]
    velocity = _floats(limit.get("velocity"), 1, f"joint {name!r} velocity")[0]
    check_actuator_limits(joint_type, effort, velocity)
    driver, multiplier, offset = _mimic_of(element, name)
    return replace(
        model,
        axis=_triple(axis.tolist()),
        lower=lower,
        upper=upper,
        effort=effort,
        velocity=velocity,
        mimic=driver,
        mimic_multiplier=multiplier,
        mimic_offset=offset,
    )


def _mimic_of(element: ET.Element, name: str) -> tuple[str | None, float, float]:
    """The ``<mimic>`` child of a movable joint: driver, multiplier and offset."""
    mimic = element.find("mimic")
    if mimic is None:
        return None, 1.0, 0.0
    where = f"joint {name!r} mimic"
    driver = mimic.get("joint")
    if not driver:
        raise UrdfError(f"{where}: needs the name of the joint it follows")
    multiplier = (
        _floats(mimic.get("multiplier"), 1, f"{where} multiplier")[0]
        if mimic.get("multiplier")
        else 1.0
    )
    offset = (
        _floats(mimic.get("offset"), 1, f"{where} offset")[0]
        if mimic.get("offset")
        else 0.0
    )
    return driver, multiplier, offset


def _check_mimics(model: UrdfModel) -> None:
    """Check that every mimicking joint follows another movable joint, without cycles."""
    joints = {joint.name: joint for joint in model.joints}
    for joint in model.joints:
        if joint.mimic is None:
            continue
        label = f"joint {joint.name!r} mimics {joint.mimic!r}"
        driver = joints.get(joint.mimic)
        if driver is None:
            raise UrdfError(f"{label}: no such joint")
        if driver.joint_type == "fixed":
            raise UrdfError(f"{label}: a fixed joint drives nothing")
        if driver is joint:
            raise UrdfError(f"joint {joint.name!r} mimics itself")
        walked = {joint.name}
        current = driver
        while current.mimic is not None:
            if current.mimic in walked:
                raise UrdfError(f"mimic cycle through joint {current.mimic!r}")
            walked.add(current.mimic)
            current = joints[current.mimic]


def _check_tree(model: UrdfModel) -> None:
    """Check that the joints form a single-root tree over existing links."""
    _check_unique([link.name for link in model.links], "link")
    _check_unique([joint.name for joint in model.joints], "joint")
    known = {link.name for link in model.links}
    parents: dict[str, str] = {}
    for joint in model.joints:
        for role, link in (("parent", joint.parent), ("child", joint.child)):
            if link not in known:
                raise UrdfError(
                    f"joint {joint.name!r} refers to unknown {role} link {link!r}"
                )
        if joint.parent == joint.child:
            raise UrdfError(f"joint {joint.name!r} connects a link to itself")
        if joint.child in parents:
            raise UrdfError(f"link {joint.child!r} is the child of more than one joint")
        parents[joint.child] = joint.parent
    if len(model.links) - len(parents) != 1:
        raise UrdfError(
            f"the kinematic tree must have exactly one root, found {len(model.links) - len(parents)}"
        )
    for start in model.links:
        walked: set[str] = set()
        current: str | None = start.name
        while current is not None:
            if current in walked:
                raise UrdfError(f"link {start.name!r} is part of a joint cycle")
            walked.add(current)
            current = parents.get(current)


def _check_unique(names: Sequence[str], kind: str) -> None:
    if len(set(names)) != len(names):
        raise UrdfError(f"duplicate {kind} names")


def read_urdf(text: str) -> UrdfModel:
    """Read a URDF text and check it statically.

    Everything a first admission gate can see without a physics engine is
    enforced here: well-formed XML, unique valid names, joints that refer to
    existing links, a single-root tree without cycles, finite numbers, a
    physically possible inertia, a unit joint axis, finite, non-zero, bounded
    actuator limits on every movable joint, and ``<mimic>`` relations that
    follow another movable joint without cycling.

    Args:
        text: The URDF file.

    Raises:
        UrdfError: The file is malformed or breaks one of the checks.
    """
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        raise UrdfError(f"URDF is not well-formed XML: {exc}") from exc
    if root.tag != "robot":
        raise UrdfError(f"root element must be <robot>, got <{root.tag}>")
    model = UrdfModel(
        root.get("name", ""),
        tuple(_link_model(element) for element in root.findall("link")),
        tuple(_joint_model(element) for element in root.findall("joint")),
    )
    if not model.links:
        raise UrdfError("URDF has no <link>")
    _check_tree(model)
    _check_mimics(model)
    return model


MeshLoader = Callable[[str, tuple[float, float, float]], Sequence[Mesh]]


@dataclass(frozen=True)
class ImportedProgram:
    """A program rebuilt from a URDF.

    Attributes:
        program: The program; primitive shapes became AST primitives and mesh
            shapes became references to the meshes ``meshes`` holds.
        meshes: Meshes by ``mesh_ref``.
        masses: Mass properties by link name, for the links that declare an
            inertia.
        limits: Actuator limits by joint name.
    """

    program: ProgramAST
    meshes: dict[str, Mesh]
    masses: dict[str, MassProperties]
    limits: dict[str, ActuatorLimits]


def _shape_geometry(
    shape: Shape, meshes: dict[str, Mesh], loader: MeshLoader | None, convex: bool
) -> Geometry:
    """Turn one shape into an AST geometry, placed by its origin.

    Args:
        shape: The shape.
        meshes: Collects the meshes of mesh shapes by ``mesh_ref``.
        loader: Returns the pieces of a mesh file.
        convex: Whether the shape is collision geometry, whose pieces must be
            convex.
    """
    origin = (shape.origin_xyz, shape.origin_rpy)

    def placed(inner: Geometry) -> Transform:
        return Transform(
            geometry=inner,
            translate=_exprs(origin[0]),
            rotation=RpyRotation(rpy=_exprs(origin[1])),
        )

    if shape.kind == "box":
        return placed(Box(size=_exprs(shape.size)))
    if shape.kind == "cylinder":
        assert shape.radius is not None and shape.length is not None
        return placed(
            Cylinder(radius=Expr(shape.radius), height=Expr(shape.length), segments=32)
        )
    if shape.kind == "sphere":
        assert shape.radius is not None
        return placed(Sphere(radius=Expr(shape.radius), segments=32))
    assert shape.mesh is not None
    if loader is None:
        raise UrdfError(
            f"a shape refers to the mesh {shape.mesh!r} and no mesh loader was given"
        )
    pieces = list(loader(shape.mesh, shape.scale))
    if not pieces:
        raise UrdfError(f"mesh {shape.mesh!r}: nothing was loaded")
    for piece in pieces:
        if convex and not check_convex(piece).is_convex:
            raise UrdfError(f"mesh {shape.mesh!r}: a collision piece is not convex")
        meshes[f"sha256:{piece.content_hash}"] = piece
    refs = tuple(
        ConvexPart(mesh_ref=f"sha256:{piece.content_hash}") for piece in pieces
    )
    return placed(refs[0] if len(refs) == 1 else UnionParts(children=refs))


def to_program(
    model: UrdfModel, mesh_loader: MeshLoader | None = None
) -> ImportedProgram:
    """Rebuild a program from a URDF model.

    Boxes, cylinders and spheres become the AST primitives of the same name,
    placed by their origin. Mesh shapes need ``mesh_loader``, which returns
    the pieces of a mesh file; they become :class:`ConvexPart` references,
    grouped in a union when there are several.

    Args:
        model: A model read by :func:`read_urdf`.
        mesh_loader: Returns the pieces of a mesh file, given its name as
            written in the URDF and its scale.

    Raises:
        UrdfError: A mesh shape has no loader, a collision piece is not
            convex, a joint mimics another one, or the model does not form a
            valid program.
    """
    following = [joint.name for joint in model.joints if joint.mimic is not None]
    if following:
        raise UrdfError(
            f"joint {following[0]!r} mimics another joint and the program has no such "
            "constraint; keep the URDF as it is"
        )
    meshes: dict[str, Mesh] = {}
    masses: dict[str, MassProperties] = {}
    limits: dict[str, ActuatorLimits] = {}
    parts: list[Part] = []
    for link in model.links:
        try:
            parts.append(
                Part(
                    part_id=link.name,
                    visual=tuple(
                        _shape_geometry(shape, meshes, mesh_loader, False)
                        for shape in link.visuals
                    ),
                    collision=tuple(
                        _shape_geometry(shape, meshes, mesh_loader, True)
                        for shape in link.collisions
                    ),
                )
            )
        except WorldAuthoringError as exc:
            raise UrdfError(f"link {link.name!r}: {exc}") from exc
        if link.mass is not None:
            masses[link.name] = MassProperties(
                mass=link.mass,
                center_of_mass=link.center_of_mass,
                inertia=tuple(_triple(row) for row in _tensor(link.inertia).tolist()),
                volume=math.nan,
                method="urdf",
            )
    joints: list[Joint] = []
    for joint in model.joints:
        movable = joint.joint_type != "fixed"
        if movable:
            assert joint.effort is not None and joint.velocity is not None
            limits[joint.name] = ActuatorLimits(
                joint.effort, joint.velocity, joint.damping, 0.0, "declared"
            )
        joints.append(
            Joint(
                joint_id=joint.name,
                parent=joint.parent,
                child=joint.child,
                joint_type=JointType(joint.joint_type),
                origin_xyz=_exprs(joint.origin_xyz),
                origin_rpy=_exprs(joint.origin_rpy),
                axis=(
                    _exprs(joint.axis) if movable else (Expr(0.0), Expr(0.0), Expr(1.0))
                ),
                lower=Expr(joint.lower) if joint.lower is not None else None,
                upper=Expr(joint.upper) if joint.upper is not None else None,
                effort=joint.effort,
                velocity=joint.velocity,
                damping=joint.damping if movable else None,
            )
        )
    try:
        program = ProgramAST(params={}, parts=tuple(parts), joints=tuple(joints))
    except ValueError as exc:  # pydantic wraps the package's own errors
        raise UrdfError(f"the URDF does not form a valid program: {exc}") from exc
    return ImportedProgram(program, meshes, masses, limits)
