"""Tests for ``world_authoring/urdf_io.py``: OBJ files, paths, actuator limits and the round trip."""

from __future__ import annotations

import math
import os
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from cloud_robotics_sim.world_authoring import urdf_io as u
from cloud_robotics_sim.world_authoring.ast import (
    Box,
    ConvexPart,
    Cylinder,
    ProgramAST,
    Sphere,
    Transform,
    UnionParts,
)
from cloud_robotics_sim.world_authoring.errors import WorldAuthoringError
from cloud_robotics_sim.world_authoring.geometry import (
    Mesh,
    PartGeometry,
    build_part_geometry,
    forward_kinematics,
)
from cloud_robotics_sim.world_authoring.physics_props import (
    MassProperties,
    part_mass_properties,
)

from . import programs
from .meshes import box, l_prism


def _link_directory(target: Path, link: Path) -> bool:
    """Link a directory from somewhere else; ``False`` when the system refuses both kinds."""
    try:
        link.symlink_to(target, target_is_directory=True)
    except OSError:
        if os.name != "nt":
            return False
        # a junction needs no privilege on Windows
        linked = subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(link), str(target)], capture_output=True
        )
        return linked.returncode == 0
    return True


def _diag(ixx: float, iyy: float, izz: float) -> tuple[tuple[float, float, float], ...]:
    """A diagonal inertia tensor in the layout ``MassProperties`` takes."""
    return ((ixx, 0.0, 0.0), (0.0, iyy, 0.0), (0.0, 0.0, izz))


def _solid(
    mass: float, centre: tuple[float, float, float] = (0.0, 0.0, 0.0)
) -> MassProperties:
    """The mass properties of a solid block of the given mass."""
    return MassProperties(
        mass, centre, _diag(mass, 2.0 * mass, 3.0 * mass), 1.0, "exact"
    )


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------


class TestPaths:
    """Package-relative paths and references."""

    def test_segments_are_joined(self) -> None:
        assert u.safe_relative_path("visual", "body_0.obj") == "visual/body_0.obj"
        assert u.safe_relative_path("model.urdf") == "model.urdf"

    @pytest.mark.parametrize(
        "part",
        ["", "/etc", "../x", "a/b", "a\\b", "C:evil", ".hidden", ".", "..", "sp ace"],
    )
    def test_a_segment_cannot_escape(self, part: str) -> None:
        with pytest.raises(u.UrdfError, match="not a package path segment"):
            u.safe_relative_path("visual", part)

    def test_references_inside_the_package(self, tmp_path: Path) -> None:
        assert (
            u.resolve_in_package(tmp_path, "meshes/a.obj")
            == tmp_path / "meshes" / "a.obj"
        )
        assert (
            u.resolve_in_package(tmp_path, "package://robot/meshes/a.obj")
            == tmp_path / "meshes" / "a.obj"
        )
        assert (
            u.resolve_in_package(tmp_path, "./meshes/a.obj")
            == tmp_path / "meshes" / "a.obj"
        )

    @pytest.mark.parametrize(
        "reference",
        [
            "/etc/passwd",
            "C:\\Windows\\system32",
            "\\\\server\\share\\x",
            "meshes/../../outside.obj",
            "meshes\\x.obj",
            "meshes/../x.obj",
            "",
            "package://",
            "http://example.com/x.obj",
        ],
    )
    def test_references_outside_the_package_are_refused(
        self, tmp_path: Path, reference: str
    ) -> None:
        with pytest.raises(u.UrdfError):
            u.resolve_in_package(tmp_path, reference)

    def test_a_link_out_of_the_package_is_refused(self, tmp_path: Path) -> None:
        outside = tmp_path / "outside"
        package = tmp_path / "package"
        outside.mkdir()
        package.mkdir()
        if not _link_directory(outside, package / "escape"):
            pytest.skip(
                "this account may create neither a symbolic link nor a junction"
            )
        with pytest.raises(u.UrdfError, match="leaves the package"):
            u.resolve_in_package(package, "escape/secret.obj")


# ---------------------------------------------------------------------------
# OBJ
# ---------------------------------------------------------------------------


class TestObj:
    """Reading and writing OBJ text."""

    def test_round_trip(self) -> None:
        mesh = l_prism()
        assert u.read_obj(u.write_obj(mesh)).same_as(mesh)
        moved = box((0.1, 0.2, 0.3), center=(0.05, -0.02, 0.4))
        assert u.read_obj(u.write_obj(moved)).same_as(moved)

    def test_text_shape(self) -> None:
        text = u.write_obj(box((1.0, 1.0, 1.0)))
        assert text.startswith("#")
        assert text.count("\nv ") == 8 and text.count("\nf ") == 12
        assert "\nf 1 3 2\n" in text  # one-based indices

    def test_polygons_and_indexed_faces(self) -> None:
        text = (
            "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\n"
            "f 1/1/1 2/2/2 3/3/3 4/4/4\n"
            "f -3 -4 -2\n"
        )
        mesh = u.read_obj(text)
        assert mesh.faces.tolist() == [[0, 1, 2], [0, 2, 3], [1, 0, 2]]

    @pytest.mark.parametrize(
        "text", ["", "# only a comment\n", "v 0 0 0\nv 1 0 0\nf 1 2 9\n", "v a b c\n"]
    )
    def test_invalid_text(self, text: str) -> None:
        with pytest.raises(u.UrdfError, match="invalid OBJ"):
            u.read_obj(text)


# ---------------------------------------------------------------------------
# Actuator limits
# ---------------------------------------------------------------------------


class TestActuatorLimits:
    """Effort and speed ceilings, and limits sized from the moving part."""

    @pytest.mark.parametrize(
        ("kind", "effort", "velocity"),
        [
            ("revolute", 0.0, 1.0),
            ("revolute", 5.0, 0.0),
            ("prismatic", math.nan, 1.0),
            ("prismatic", 5.0, math.inf),
            ("revolute", -1.0, 1.0),
            ("revolute", 5.0, 20.0),
            ("prismatic", 1000.0, 1.0),
            ("floating", 5.0, 1.0),
        ],
    )
    def test_limits_that_are_refused(
        self, kind: str, effort: float, velocity: float
    ) -> None:
        with pytest.raises(u.UrdfError):
            u.check_actuator_limits(kind, effort, velocity)

    def test_an_unset_effort_is_unbounded_and_refused(self) -> None:
        with pytest.raises(u.UrdfError, match="unbounded in URDF"):
            u.check_actuator_limits("revolute", 0.0, 1.0)

    def test_limits_at_the_ceilings_pass(self) -> None:
        u.check_actuator_limits(
            "revolute", u.EFFORT_CEILING["revolute"], u.VELOCITY_CEILING["revolute"]
        )
        u.check_actuator_limits("prismatic", 1e-6, 1e-6)

    def test_a_door_is_sized_by_what_it_holds(self) -> None:
        """The torque holds the door against gravity, with a margin, at its lever arm."""
        heavy = _solid(10.0, (0.3, 0.0, 0.0))
        limits = u.actuator_limits("heavy_door", heavy)
        assert limits.effort == pytest.approx(1.5 * 10.0 * 9.81 * 0.3)
        assert (limits.velocity, limits.source) == (2.0, "derived")
        # the budget of the class is a hard cap for a lighter class
        assert u.actuator_limits("door", heavy).effort == 20.0
        assert u.actuator_limits("knob", heavy).effort == 2.0

    def test_a_light_part_gets_a_floor(self) -> None:
        light = _solid(1e-6)
        assert u.actuator_limits("knob", light).effort == pytest.approx(0.02)
        assert u.actuator_limits("drawer", light).effort == pytest.approx(0.8)

    def test_a_lever_arm_can_be_given(self) -> None:
        assert u.actuator_limits(
            "door", _solid(2.0), lever_arm=0.5
        ).effort == pytest.approx(1.5 * 2.0 * 9.81 * 0.5)

    def test_a_drawer_is_sized_by_friction_and_acceleration(self) -> None:
        limits = u.actuator_limits("drawer", _solid(5.0))
        assert limits.effort == pytest.approx(5.0 * (0.3 * 9.81 + 1.0))
        assert limits.velocity == 0.6
        assert u.actuator_limits("slider", _solid(5.0)).velocity == 1.0

    def test_unknown_class(self) -> None:
        with pytest.raises(u.UrdfError, match="unknown joint class"):
            u.actuator_limits("escalator", _solid(1.0))

    def test_every_class_stays_inside_the_ceilings(self) -> None:
        for name, budget in u.JOINT_CLASSES.items():
            assert 0.0 < budget.effort_max <= u.EFFORT_CEILING[budget.kind], name
            assert 0.0 < budget.velocity <= u.VELOCITY_CEILING[budget.kind], name


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------


def _prepared(
    program: dict[str, Any],
) -> tuple[
    ProgramAST, dict[str, float], dict[str, PartGeometry], dict[str, MassProperties]
]:
    """Program with its parameter values, geometry and mass properties."""
    ast = ProgramAST.model_validate(program)
    values = ast.resolve_parameters()
    geometry = build_part_geometry(ast, values)
    masses = {
        part.part_id: part_mass_properties(
            geometry[part.part_id], density_kg_m3=part.density_kg_m3 or 700.0
        )
        for part in ast.parts
    }
    return ast, values, geometry, masses


def _drop_actuators(program: dict[str, Any]) -> None:
    for joint in program["joints"]:
        for name in ("effort", "velocity"):
            joint.pop(name, None)


class TestExport:
    """Writing a program as a URDF package."""

    def test_package_contents(self) -> None:
        ast, values, geometry, masses = _prepared(programs.cabinet_program())
        package = u.export_urdf(
            ast,
            values,
            geometry,
            masses,
            joint_classes={"hinge": "door"},
            robot_name="cabinet",
        )
        assert package.robot_name == "cabinet"
        visuals = {
            f"visual/{part_id}_{index}.obj"
            for part_id, part in geometry.items()
            for index in range(len(part.visual))
        }
        collisions = {
            f"collision/{piece.content_hash}.obj"
            for part in geometry.values()
            for piece in part.collision
        }
        assert set(package.files) == visuals | collisions
        assert len(visuals) == 3 and len(collisions) == 2
        # a collision file is stored under the content hash of its piece
        door_piece = geometry["door"].collision[0]
        assert package.files[f"collision/{door_piece.content_hash}.obj"] == u.write_obj(
            door_piece
        )
        assert u.read_obj(package.files["visual/door_0.obj"]).same_as(
            geometry["door"].visual[0]
        )

    def test_urdf_text(self) -> None:
        ast, values, geometry, masses = _prepared(programs.cabinet_program())
        package = u.export_urdf(
            ast, values, geometry, masses, joint_classes={"hinge": "door"}
        )
        assert package.urdf.startswith('<?xml version="1.0"?>\n<robot name="asset">\n')
        assert package.urdf.endswith("</robot>\n")
        body = masses["body"]
        assert f'<mass value="{body.mass!r}"/>' in package.urdf
        for name, value in body.urdf_inertia().items():
            assert f'{name}="{value!r}"' in package.urdf
        # the limits are the declared ones; the damping is the default of the type
        assert (
            '<limit lower="0.0" upper="1.7453292519943295" effort="5.0" velocity="2.0"/>'
            in package.urdf
        )
        assert '<dynamics damping="0.05" friction="0"/>' in package.urdf
        assert '<axis xyz="0.0 0.0 -1.0"/>' in package.urdf
        assert '<origin xyz="-0.3 -0.2 0.0" rpy="0.0 0.0 0.0"/>' in package.urdf
        assert package.limits["hinge"].source == "declared"

    def test_limits_are_derived_when_none_are_declared(self) -> None:
        program = programs.cabinet_program()
        _drop_actuators(program)
        ast, values, geometry, masses = _prepared(program)
        package = u.export_urdf(
            ast, values, geometry, masses, joint_classes={"hinge": "door"}
        )
        door = masses["door"]
        lever = math.hypot(door.center_of_mass[0], door.center_of_mass[1])
        expected = min(20.0, 1.5 * door.mass * 9.81 * lever)
        assert package.limits["hinge"] == u.ActuatorLimits(
            expected, 3.0, 0.05, 0.0, "derived"
        )
        assert f'effort="{expected!r}" velocity="3.0"' in package.urdf

    def test_one_declared_value_leaves_the_other_derived(self) -> None:
        program = programs.edited(
            programs.cabinet_program(), lambda p: p["joints"][0].pop("effort")
        )
        ast, values, geometry, masses = _prepared(program)
        door = masses["door"]
        lever = math.hypot(door.center_of_mass[0], door.center_of_mass[1])
        package = u.export_urdf(
            ast, values, geometry, masses, joint_classes={"hinge": "door"}
        )
        assert package.limits["hinge"] == u.ActuatorLimits(
            pytest.approx(min(20.0, 1.5 * door.mass * 9.81 * lever)),
            2.0,
            0.05,
            0.0,
            "declared",
        )

    def test_a_declared_damping_wins_over_the_default(self) -> None:
        program = programs.edited(
            programs.cabinet_program(), lambda p: p["joints"][0].update(damping=0.7)
        )
        ast, values, geometry, masses = _prepared(program)
        package = u.export_urdf(ast, values, geometry, masses)
        assert '<dynamics damping="0.7" friction="0"/>' in package.urdf

    def test_identical_pieces_share_one_file(self) -> None:
        ast, values, geometry, masses = _prepared(programs.cabinet_program())
        twin = PartGeometry(geometry["door"].visual, (geometry["body"].collision[0],))
        geometry["door"] = twin
        package = u.export_urdf(ast, values, geometry, masses)
        assert len(package.files) == 4
        assert package.urdf.count("<collision>") == 2

    def test_write_to_and_read_back(self, tmp_path: Path) -> None:
        ast, values, geometry, masses = _prepared(programs.cabinet_program())
        package = u.export_urdf(
            ast, values, geometry, masses, joint_classes={"hinge": "door"}
        )
        written = package.write_to(tmp_path)
        assert sorted(
            path.relative_to(tmp_path).as_posix() for path in written
        ) == sorted([*package.files, "model.urdf"])
        assert (tmp_path / "model.urdf").read_text(encoding="utf-8") == package.urdf
        assert (tmp_path / "visual" / "door_0.obj").read_bytes() == package.files[
            "visual/door_0.obj"
        ].encode("utf-8")
        model = u.read_urdf((tmp_path / "model.urdf").read_text(encoding="utf-8"))
        assert model.root_link == "body"
        # writing again overwrites in place
        assert len(package.write_to(tmp_path)) == len(written)

    @pytest.mark.parametrize(
        "mutate, message",
        [
            (
                lambda p: (p["joints"][0].pop("lower"), p["joints"][0].pop("upper")),
                "needs lower and upper limits",
            ),
            (lambda p: p["joints"][0].update(effort=500.0), "exceeds the ceiling"),
            (lambda p: p["joints"][0].update(effort=101.0), "exceeds the ceiling"),
        ],
    )
    def test_refusals(self, mutate: Any, message: str) -> None:
        ast, values, geometry, masses = _prepared(
            programs.edited(programs.cabinet_program(), mutate)
        )
        with pytest.raises(u.UrdfError, match=message):
            u.export_urdf(ast, values, geometry, masses)

    def test_the_export_checks_the_limits_itself(self) -> None:
        """A limit that slipped past the contract is still refused here."""
        ast, values, geometry, masses = _prepared(programs.cabinet_program())
        unbounded = ast.model_copy(
            update={"joints": (ast.joints[0].model_copy(update={"velocity": 0.0}),)}
        )
        with pytest.raises(u.UrdfError, match="finite and positive"):
            u.export_urdf(unbounded, values, geometry, masses)

    def test_an_unknown_joint_class_is_refused(self) -> None:
        ast, values, geometry, masses = _prepared(programs.cabinet_program())
        with pytest.raises(u.UrdfError, match="unknown joint class"):
            u.export_urdf(
                ast, values, geometry, masses, joint_classes={"hinge": "revolving"}
            )

    def test_a_part_needs_geometry_and_mass(self) -> None:
        ast, values, geometry, masses = _prepared(programs.cabinet_program())
        with pytest.raises(u.UrdfError, match="needs geometry and mass properties"):
            u.export_urdf(ast, values, {"body": geometry["body"]}, masses)
        with pytest.raises(u.UrdfError, match="no geometry"):
            u.export_urdf(
                ast, values, {**geometry, "body": PartGeometry((), ())}, masses
            )

    def test_a_joint_may_not_move_a_part_without_mass(self) -> None:
        ast, values, geometry, masses = _prepared(programs.cabinet_program())
        del masses["door"]
        with pytest.raises(
            u.UrdfError, match="needs geometry and mass properties|without mass"
        ):
            u.export_urdf(ast, values, geometry, masses)

    def test_the_robot_name_must_be_plain(self) -> None:
        ast, values, geometry, masses = _prepared(programs.cabinet_program())
        with pytest.raises(u.UrdfError, match="not a valid URDF name"):
            u.export_urdf(ast, values, geometry, masses, robot_name='a"b')


# ---------------------------------------------------------------------------
# Round trip
# ---------------------------------------------------------------------------


def _loader_for(root: Path) -> u.MeshLoader:
    """Read the OBJ files of a package written under ``root``."""
    return lambda filename, scale: [
        u.read_obj(u.resolve_in_package(root, filename).read_text(encoding="utf-8"))
    ]


def test_cabinet_round_trip(tmp_path: Path) -> None:
    """What comes back moves and weighs like what went in."""
    ast, values, geometry, masses = _prepared(programs.cabinet_program())
    package = u.export_urdf(
        ast, values, geometry, masses, joint_classes={"hinge": "door"}
    )
    package.write_to(tmp_path)
    imported = u.to_program(
        u.read_urdf(package.urdf), mesh_loader=_loader_for(tmp_path)
    )

    for position in (0.0, 0.4, 1.2):
        before = forward_kinematics(ast, values, {"hinge": position})
        after = forward_kinematics(imported.program, {}, {"hinge": position})
        for part_id in ("body", "door"):
            assert np.array_equal(before[part_id], after[part_id]), (part_id, position)
    for part_id, mass in masses.items():
        again = imported.masses[part_id]
        assert again.mass == mass.mass
        assert again.center_of_mass == mass.center_of_mass
        assert np.array_equal(again.inertia_matrix(), mass.inertia_matrix())
    rebuilt = build_part_geometry(
        imported.program, {}, mesh_resolver=imported.meshes.__getitem__
    )
    for part_id in ("body", "door"):
        assert rebuilt[part_id].collision[0].same_as(geometry[part_id].collision[0])
        assert rebuilt[part_id].visual[0].same_as(geometry[part_id].visual[0])
    assert imported.limits["hinge"].effort == package.limits["hinge"].effort


# ---------------------------------------------------------------------------
# Import
# ---------------------------------------------------------------------------


LINK = """
<link name="{name}">
  <inertial>
    <origin xyz="0.1 0 0" rpy="0 0 0"/>
    <mass value="2.0"/>
    <inertia ixx="0.1" ixy="0.002" ixz="0" iyy="0.12" iyz="0.01" izz="0.08"/>
  </inertial>
  <visual><origin xyz="0.1 0 0" rpy="0 0 {angle}"/><geometry><cylinder radius="0.03" length="0.2"/></geometry></visual>
  <collision><origin xyz="0 0 0.05"/><geometry><box size="0.4 0.3 0.1"/></geometry></collision>
  <collision><geometry><sphere radius="0.05"/></geometry></collision>
</link>
"""
JOINT = """
<joint name="slide" type="prismatic">
  <parent link="base"/><child link="door"/>
  <origin xyz="0 0 0.05" rpy="0 0 0"/>
  <axis xyz="1 0 0"/>
  <limit lower="0" upper="0.3" effort="40" velocity="0.5"/>
  <dynamics damping="2" friction="0.1"/>
</joint>
"""
INERTIA = '<inertia ixx="0.1" ixy="0.002" ixz="0" iyy="0.12" iyz="0.01" izz="0.08"/>'


def _urdf(links: str, joints: str = "", name: str = "p") -> str:
    return f'<robot name="{name}">{links}{joints}</robot>'


def _base_and_door(**replacements: str) -> str:
    """A two-link asset; each replacement is applied to the whole file."""
    text = _urdf(
        LINK.format(name="base", angle="0")
        + LINK.format(name="door", angle="1.5707963267948966"),
        JOINT,
    )
    for old, new in replacements.items():
        text = text.replace(old, new)
    return text


class TestReadUrdf:
    """The static checks of the URDF reader."""

    def test_model(self) -> None:
        model = u.read_urdf(_base_and_door())
        assert model.name == "p" and model.root_link == "base"
        base = model.links[0]
        assert (base.mass, base.center_of_mass) == (2.0, (0.1, 0.0, 0.0))
        assert base.inertia["ixy"] == 0.002 and base.inertia["izz"] == 0.08
        visual, first, second = base.visuals[0], base.collisions[0], base.collisions[1]
        assert (visual.kind, visual.radius, visual.length) == ("cylinder", 0.03, 0.2)
        assert visual.origin_rpy == (0.0, 0.0, 0.0)
        assert (first.kind, first.size, first.origin_xyz) == (
            "box",
            (0.4, 0.3, 0.1),
            (0.0, 0.0, 0.05),
        )
        assert (second.kind, second.radius) == ("sphere", 0.05)
        joint = model.joints[0]
        assert joint.joint_type == "prismatic" and (joint.parent, joint.child) == (
            "base",
            "door",
        )
        assert joint.axis == (1.0, 0.0, 0.0) and (joint.lower, joint.upper) == (
            0.0,
            0.3,
        )
        assert (joint.effort, joint.velocity, joint.damping, joint.friction) == (
            40.0,
            0.5,
            2.0,
            0.1,
        )

    def test_scale_is_applied_to_primitives(self) -> None:
        text = _base_and_door(
            **{
                '<box size="0.4 0.3 0.1"/>': '<box size="0.4 0.3 0.1" scale="2 1 0.5"/>',
                '<cylinder radius="0.03" length="0.2"/>': (
                    '<cylinder radius="0.03" length="0.2" scale="2 2 10"/>'
                ),
            }
        )
        model = u.read_urdf(text)
        assert model.links[0].collisions[0].size == pytest.approx((0.8, 0.3, 0.05))
        assert (model.links[0].visuals[0].radius, model.links[0].visuals[0].length) == (
            pytest.approx(0.06),
            pytest.approx(2.0),
        )

    def test_a_link_without_inertia(self) -> None:
        model = u.read_urdf(
            _urdf(
                LINK.format(name="base", angle="0") + '<link name="tool"/>',
                '<joint name="m" type="fixed"><parent link="base"/><child link="tool"/></joint>',
            )
        )
        assert model.links[1].mass is None and model.links[1].inertia == {}
        assert model.joints[0].effort is None and model.joints[0].lower is None

    @pytest.mark.parametrize(
        "text, message",
        [
            ("<robot></robot>", "no <link>"),
            ("<model><link name='a'/></model>", "root element"),
            ("<robot><link name='a'></robot>", "not well-formed"),
            ("<robot><link name='a b'/></robot>", "not a valid URDF name"),
            ("<robot><link name='a'/><link name='a'/></robot>", "duplicate link names"),
            (
                "<robot><link name='a'/><link name='b'/></robot>"
                "<joint name='j' type='fixed'><parent link='a'/><child link='b'/></joint>",
                "not well-formed",
            ),
            (
                _urdf(
                    '<link name="a"/><link name="b"/>',
                    '<joint name="j" type="fixed"><parent link="a"/><child link="b"/></joint>'
                    '<joint name="j" type="fixed"><parent link="b"/><child link="a"/></joint>',
                ),
                "duplicate joint names",
            ),
        ],
    )
    def test_structure_errors(self, text: str, message: str) -> None:
        with pytest.raises(u.UrdfError, match=message):
            u.read_urdf(text)

    def test_tree_errors(self) -> None:
        with pytest.raises(u.UrdfError, match="exactly one root, found 2"):
            u.read_urdf(_urdf('<link name="a"/><link name="b"/>'))
        unknown = _urdf(
            '<link name="a"/>',
            '<joint name="j" type="fixed"><parent link="a"/><child link="ghost"/></joint>',
        )
        with pytest.raises(u.UrdfError, match="unknown child link"):
            u.read_urdf(unknown)
        with pytest.raises(u.UrdfError, match="unknown parent link"):
            u.read_urdf(
                _urdf(
                    '<link name="a"/>',
                    '<joint name="j" type="fixed"><parent link="ghost"/><child link="a"/></joint>',
                )
            )
        itself = _urdf(
            '<link name="a"/>',
            '<joint name="j" type="fixed"><parent link="a"/><child link="a"/></joint>',
        )
        with pytest.raises(u.UrdfError, match="to itself"):
            u.read_urdf(itself)
        two_parents = _urdf(
            '<link name="a"/><link name="b"/><link name="c"/>',
            '<joint name="j" type="fixed"><parent link="a"/><child link="c"/></joint>'
            '<joint name="k" type="fixed"><parent link="b"/><child link="c"/></joint>',
        )
        with pytest.raises(u.UrdfError, match="more than one joint"):
            u.read_urdf(two_parents)

    def test_a_detached_link_is_a_second_root(self) -> None:
        text = _urdf(
            '<link name="a"/><link name="b"/><link name="c"/>',
            '<joint name="j" type="fixed"><parent link="a"/><child link="b"/></joint>',
        )
        with pytest.raises(u.UrdfError, match="exactly one root, found 2"):
            u.read_urdf(text)

    @pytest.mark.parametrize(
        "old, new, message",
        [
            ('type="prismatic"', 'type="continuous"', "not supported"),
            ('<axis xyz="1 0 0"/>', "", "needs an <axis> and a <limit>"),
            (
                '<limit lower="0" upper="0.3" effort="40" velocity="0.5"/>',
                "",
                "needs an <axis>",
            ),
            ('<axis xyz="1 0 0"/>', '<axis xyz="1 1 0"/>', "unit vector"),
            ('lower="0" upper="0.3"', 'lower="0.4" upper="0.3"', "above upper"),
            ('effort="40"', 'effort="0"', "finite and positive"),
            ('effort="40" velocity="0.5"', 'velocity="0.5"', "expected 1 number"),
            ('effort="40"', 'effort="900"', "exceeds the ceiling"),
            ('effort="40"', 'effort="nan"', "finite"),
            ('<mass value="2.0"/>', '<mass value="0"/>', "mass must be positive"),
            ('ixx="0.1"', 'ixx="0"', "positive definite"),
            (INERTIA, '<inertia ixx="0.1" iyy="0.1" izz="0"/>', "expected 1 number"),
            (
                INERTIA,
                '<inertia ixx="1" ixy="0" ixz="0" iyy="1" iyz="0" izz="3"/>',
                "triangle inequality",
            ),
            ('<box size="0.4 0.3 0.1"/>', '<box size="0.4 0 -1"/>', "positive"),
            ('<box size="0.4 0.3 0.1"/>', '<box size="0.4"/>', "expected 3 number"),
            (
                '<box size="0.4 0.3 0.1"/>',
                '<box size="0.4 0.3 0.1" scale="1 0 1"/>',
                "scale must be positive",
            ),
            (
                '<sphere radius="0.05"/>',
                '<capsule radius="0.05"/>',
                "unsupported geometry",
            ),
            ('<sphere radius="0.05"/>', '<sphere radius="0"/>', "positive radius"),
            (
                '<sphere radius="0.05"/>',
                '<sphere radius="0.05" scale="1 2 1"/>',
                "uniform scale",
            ),
            (
                '<cylinder radius="0.03" length="0.2"/>',
                '<cylinder radius="0.03" length="0.2" scale="1 2 1"/>',
                "same scale",
            ),
            ('<cylinder radius="0.03" length="0.2"/>', "<mesh/>", "without a filename"),
            ('xyz="0.1 0 0"', 'xyz="0.1 inf 0"', "finite"),
            ('<mass value="2.0"/>', "<mass/>", "expected 1 number"),
        ],
    )
    def test_value_errors(self, old: str, new: str, message: str) -> None:
        with pytest.raises(u.UrdfError, match=message):
            u.read_urdf(_base_and_door(**{old: new}))

    def test_a_range_that_leaves_out_the_rest_pose_is_left_to_the_program(self) -> None:
        """The reader takes the range; the program refuses a rest pose outside it."""
        model = u.read_urdf(_base_and_door(**{'lower="0"': 'lower="0.1"'}))
        assert model.joints[0].lower == 0.1
        with pytest.raises(u.UrdfError, match="rest position"):
            u.to_program(model)


FOLLOWER_JOINT = """
<joint name="flap" type="revolute">
  <parent link="door"/><child link="lid"/>
  <origin xyz="0 0 0.2" rpy="0 0 0"/>
  <axis xyz="0 1 0"/>
  <limit lower="0" upper="1.0" effort="5" velocity="2"/>
  {mimic}
</joint>
"""


def _with_follower(
    mimic: str = '<mimic joint="slide" multiplier="2" offset="0.1"/>', extra: str = ""
) -> str:
    """The two-link asset with a third link whose joint carries ``mimic``."""
    body = (
        LINK.format(name="lid", angle="0") + FOLLOWER_JOINT.format(mimic=mimic) + extra
    )
    return _base_and_door().replace("</robot>", body + "</robot>")


class TestMimic:
    """``<mimic>`` relations, which Genesis turns into equality constraints."""

    def test_the_relation_is_read(self) -> None:
        flap = u.read_urdf(_with_follower()).joints[1]
        assert (flap.mimic, flap.mimic_multiplier, flap.mimic_offset) == (
            "slide",
            2.0,
            0.1,
        )

    def test_multiplier_and_offset_default(self) -> None:
        flap = u.read_urdf(_with_follower('<mimic joint="slide"/>')).joints[1]
        assert (flap.mimic, flap.mimic_multiplier, flap.mimic_offset) == (
            "slide",
            1.0,
            0.0,
        )
        assert u.read_urdf(_base_and_door()).joints[0].mimic is None

    @pytest.mark.parametrize(
        "mimic, message",
        [
            ('<mimic joint="ghost"/>', "no such joint"),
            ('<mimic joint="flap"/>', "mimics itself"),
            ("<mimic/>", "needs the name of the joint"),
            ('<mimic joint="slide" multiplier="nan"/>', "finite"),
            ('<mimic joint="slide" offset="inf"/>', "finite"),
        ],
    )
    def test_relations_that_are_refused(self, mimic: str, message: str) -> None:
        with pytest.raises(u.UrdfError, match=message):
            u.read_urdf(_with_follower(mimic))

    def test_a_fixed_joint_drives_nothing(self) -> None:
        extra = (
            '<link name="tool"/><link name="lid"/>'
            '<joint name="mount" type="fixed"><parent link="base"/><child link="tool"/></joint>'
            '<joint name="flap" type="revolute"><parent link="tool"/><child link="lid"/>'
            '<axis xyz="0 1 0"/><limit lower="0" upper="1.0" effort="5" velocity="2"/>'
            '<mimic joint="mount"/></joint>'
        )
        with pytest.raises(u.UrdfError, match="a fixed joint drives nothing"):
            u.read_urdf(_base_and_door().replace("</robot>", extra + "</robot>"))

    def test_a_cycle_is_refused(self) -> None:
        text = _with_follower().replace(
            '<dynamics damping="2" friction="0.1"/>',
            '<dynamics damping="2" friction="0.1"/>\n  <mimic joint="flap"/>',
        )
        with pytest.raises(u.UrdfError, match="mimic cycle"):
            u.read_urdf(text)

    def test_a_chain_is_fine(self) -> None:
        text = _with_follower(
            '<mimic joint="slide" multiplier="0.5"/>',
            extra=(
                '<link name="tip"/>'
                '<joint name="tip_joint" type="prismatic"><parent link="lid"/><child link="tip"/>'
                '<axis xyz="0 0 1"/><limit lower="-0.1" upper="0.1" effort="5" velocity="1"/>'
                '<mimic joint="flap"/></joint>'
            ),
        )
        joints = u.read_urdf(text).joints
        assert [joint.mimic for joint in joints] == [None, "slide", "flap"]

    def test_a_fixed_joint_cannot_mimic(self) -> None:
        text = _urdf(
            '<link name="a"/><link name="b"/>',
            '<joint name="m" type="fixed"><parent link="a"/><child link="b"/>'
            '<mimic joint="m"/></joint>',
        )
        with pytest.raises(u.UrdfError, match="a fixed joint cannot mimic"):
            u.read_urdf(text)

    def test_the_program_has_no_such_constraint(self) -> None:
        with pytest.raises(u.UrdfError, match="mimics another joint"):
            u.to_program(u.read_urdf(_with_follower()))


class TestToProgram:
    """Rebuilding a program from a URDF model."""

    def test_primitives(self) -> None:
        imported = u.to_program(u.read_urdf(_base_and_door()))
        program = imported.program
        base, door = program.parts
        assert (base.part_id, door.part_id) == ("base", "door")
        visual = base.visual[0]
        assert isinstance(visual, Transform) and isinstance(visual.geometry, Cylinder)
        assert isinstance(base.collision[0].geometry, Box)
        assert isinstance(base.collision[1].geometry, Sphere)
        joint = program.joints[0]
        assert joint.joint_type.value == "prismatic" and joint.axis == (
            "1.0",
            "0.0",
            "0.0",
        )
        assert (
            joint.lower,
            joint.upper,
            joint.effort,
            joint.velocity,
            joint.damping,
        ) == (
            "0.0",
            "0.3",
            40.0,
            0.5,
            2.0,
        )
        assert imported.limits == {
            "slide": u.ActuatorLimits(40.0, 0.5, 2.0, 0.0, "declared")
        }
        assert set(imported.masses) == {"base", "door"} and imported.meshes == {}
        assert imported.masses["base"].inertia_matrix()[0, 1] == 0.002
        geometry = build_part_geometry(program, {})
        assert geometry["base"].collision[0].bounds()[1].tolist() == pytest.approx(
            [0.2, 0.15, 0.1]
        )
        # the door's cylinder is turned by a quarter turn about z around the link origin,
        # then its own offset applies: (x, y) -> (0.1 - y, x - 0.1)
        turned = geometry["door"].visual[0].vertices
        untilled = geometry["base"].visual[0].vertices
        assert np.allclose(turned[:, 0], 0.1 - untilled[:, 1], atol=1e-12)
        assert np.allclose(turned[:, 1], untilled[:, 0] - 0.1, atol=1e-12)

    def test_mesh_shapes_need_a_loader(self) -> None:
        text = _urdf(
            '<link name="a"><collision><geometry><mesh filename="meshes/part.obj" scale="1 1 1"/>'
            "</geometry></collision></link>"
        )
        model = u.read_urdf(text)
        with pytest.raises(u.UrdfError, match="no mesh loader"):
            u.to_program(model)
        piece = box((1.0, 1.0, 1.0))
        calls: list[tuple[str, tuple[float, float, float]]] = []

        def loader(filename: str, scale: tuple[float, float, float]) -> list[Mesh]:
            calls.append((filename, scale))
            return [piece]

        imported = u.to_program(model, mesh_loader=loader)
        assert calls == [("meshes/part.obj", (1.0, 1.0, 1.0))]
        reference = f"sha256:{piece.content_hash}"
        assert imported.meshes == {reference: piece}
        placed = imported.program.parts[0].collision[0]
        assert isinstance(placed, Transform) and isinstance(placed.geometry, ConvexPart)
        assert placed.geometry.mesh_ref == reference

    def test_a_mesh_scale_is_passed_on(self) -> None:
        text = _urdf(
            '<link name="a"><visual><geometry><mesh filename="m.obj" scale="0.5 0.5 0.5"/>'
            "</geometry></visual></link>"
        )
        seen: list[tuple[float, float, float]] = []
        u.to_program(
            u.read_urdf(text),
            mesh_loader=lambda name, scale: (seen.append(scale), [box((1, 1, 1))])[1],
        )
        assert seen == [(0.5, 0.5, 0.5)]

    def test_several_pieces_form_a_union(self) -> None:
        text = _urdf(
            '<link name="a"><visual><geometry><mesh filename="m.obj"/></geometry></visual></link>'
        )
        pieces = [box((1, 1, 1)), box((1, 1, 1), center=(2.0, 0.0, 0.0))]
        imported = u.to_program(u.read_urdf(text), mesh_loader=lambda *_: pieces)
        union = imported.program.parts[0].visual[0].geometry
        assert isinstance(union, UnionParts)
        assert [child.mesh_ref for child in union.children] == [
            f"sha256:{piece.content_hash}" for piece in pieces
        ]
        assert len(imported.meshes) == 2

    def test_collision_pieces_must_be_convex(self) -> None:
        text = _urdf(
            '<link name="a"><collision><geometry><mesh filename="m.obj"/></geometry></collision></link>'
        )
        with pytest.raises(u.UrdfError, match="link 'a'.*not convex"):
            u.to_program(u.read_urdf(text), mesh_loader=lambda *_: [l_prism()])
        with pytest.raises(u.UrdfError, match="nothing was loaded"):
            u.to_program(u.read_urdf(text), mesh_loader=lambda *_: [])
        # a concave visual is allowed
        imported = u.to_program(
            u.read_urdf(text.replace("collision", "visual")),
            mesh_loader=lambda *_: [l_prism()],
        )
        assert len(imported.meshes) == 1

    def test_a_fixed_joint_takes_no_limits(self) -> None:
        text = _urdf(
            '<link name="a"/><link name="b"/>',
            '<joint name="m" type="fixed"><parent link="a"/><child link="b"/></joint>',
        )
        imported = u.to_program(u.read_urdf(text))
        joint = imported.program.joints[0]
        assert (
            joint.joint_type.value == "fixed"
            and joint.lower is None
            and joint.effort is None
        )
        assert imported.limits == {}


def test_errors_share_the_package_base() -> None:
    """The URDF error is a package error."""
    assert issubclass(u.UrdfError, WorldAuthoringError)
