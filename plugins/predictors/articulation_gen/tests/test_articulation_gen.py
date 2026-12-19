"""articulation_gen 离线测试（numpy + scipy 凸包 + 核心 world_authoring；无网络、无 GPU、无 genesis）。

构造合成家具顶点云（基座柜体 + 抽屉 + 柜门），覆盖：
- 基座识别（最大体积）
- 抽屉 → prismatic（轴向 = 外露面法向 +y，行程 = 深度×0.95）
- 柜门 → revolute（竖直铰链、限位 = 碰撞扫描自由角）
- 置信度/复核队列（嵌套部件 → review）
- URDF 导出与结构校验
- 交付用 URDF 包：凸包碰撞、真实质量属性、有界驱动上限、mimic
- batch_annotate 落盘
"""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from cloud_robotics_sim.world_authoring import (
    JOINT_CLASSES,
    UrdfError,
    check_convex,
    check_mesh,
    read_obj,
    read_urdf,
    to_program,
)
from plugins.predictors.articulation_gen import (
    ArticulatedPart,
    ArticulationResult,
    ExportError,
    JointSpec,
    JointType,
    batch_annotate,
    estimate_joints,
    export_package,
    result_to_urdf,
    validate_urdf,
)
from plugins.predictors.articulation_gen.core.segment import (
    DEFAULT_CLASSES,
    Detection,
    YoloPartDetector,
)


def box_vertices(
    cx: float, cy: float, cz: float, sx: float, sy: float, sz: float, n: int = 6
) -> np.ndarray:
    """以 (cx,cy,cz) 为中心、边长 (sx,sy,sz) 的盒顶点云（含面上采样点）。"""
    rng = np.random.default_rng(0)
    corners = np.array(
        [[x, y, z] for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (-0.5, 0.5)]
    ) * [sx, sy, sz]
    faces = corners + np.array([cx, cy, cz])
    jitter = faces + rng.normal(0, 0.001, faces.shape)
    return np.vstack([jitter, faces])


@pytest.fixture()
def cabinet_parts() -> list[ArticulatedPart]:
    """柜体 + 两个抽屉 + 一个柜门（前面朝 +y）。"""
    base = ArticulatedPart(
        "cabinet_body", box_vertices(0, 0, 0.5, 0.8, 0.5, 1.0), kind="base"
    )
    drawer1 = ArticulatedPart(
        "drawer_top",
        box_vertices(0.0, 0.26, 0.78, 0.36, 0.06, 0.18),
        kind="drawer",
    )
    drawer2 = ArticulatedPart(
        "drawer_mid",
        box_vertices(0.0, 0.26, 0.56, 0.36, 0.06, 0.18),
        kind="drawer",
    )
    # 柜门：宽 0.30 高 0.40（高过宽），x ∈ [-0.15, 0.15]，贴在 +y 面外
    door = ArticulatedPart(
        "door_left", box_vertices(0.0, 0.27, 0.22, 0.30, 0.04, 0.40), kind="door"
    )
    return [base, drawer1, drawer2, door]


class TestEstimate:
    """几何关节估计（合成柜体：2 抽屉 + 1 柜门）。"""

    def test_base_is_largest(self, cabinet_parts):
        result = estimate_joints(cabinet_parts)
        assert result.base == "cabinet_body"

    def test_drawers_are_prismatic(self, cabinet_parts):
        result = estimate_joints(cabinet_parts)
        drawers = [j for j in result.joints if j.child.startswith("drawer")]
        assert len(drawers) == 2
        for j in drawers:
            assert j.joint_type is JointType.PRISMATIC
            # 轴向为外露面法向（+y 或 -y，取决于碰撞扫描方向选择）
            assert abs(abs(j.axis[1]) - 1.0) < 1e-3
            # 行程 = 深度(0.06) × 0.95（含顶点抖动容差）
            assert 0.02 <= j.upper <= 0.06 * 0.95 * 1.1
            assert j.lower == 0.0

    def test_door_is_revolute_with_vertical_axis(self, cabinet_parts):
        result = estimate_joints(cabinet_parts)
        door = next(j for j in result.joints if j.child == "door_left")
        assert door.joint_type is JointType.REVOLUTE
        assert abs(abs(door.axis[2]) - 1.0) < 1e-3  # 竖直铰链
        # 限位 = 碰撞扫描自由角：柜门应至少能开到 10°
        assert door.upper >= np.deg2rad(10)
        assert door.upper <= np.deg2rad(110) + 1e-9
        # 铰链在门的竖直棱上（x = ±0.15）
        assert abs(abs(door.origin[0]) - 0.15) < 0.02

    def test_no_review_for_clean_cabinet(self, cabinet_parts):
        result = estimate_joints(cabinet_parts)
        assert result.review == []
        assert result.acceptance_rate == 1.0

    def test_kind_guessing_without_hints(self, cabinet_parts):
        for p in cabinet_parts:
            p.kind = None
        result = estimate_joints(cabinet_parts)
        types = {j.child: j.joint_type for j in result.joints}
        assert types["drawer_top"] is JointType.PRISMATIC
        assert types["door_left"] is JointType.REVOLUTE

    def test_nested_part_goes_to_review(self):
        base = ArticulatedPart(
            "body", box_vertices(0, 0, 0.5, 0.8, 0.5, 1.0), kind="base"
        )
        # 完全嵌套在基座内部、与基座同心的"部件"——找不到朝外的面
        inner = ArticulatedPart(
            "weird", box_vertices(0, 0, 0.5, 0.2, 0.2, 0.2), kind="drawer"
        )
        result = estimate_joints([base, inner])
        assert result.joints == []
        assert len(result.review) == 1
        assert result.review[0].part == "weird"

    def test_low_confidence_goes_to_review(self, cabinet_parts):
        # 阈值提到 1.1（不可能达到）→ 全部进复核队列
        result = estimate_joints(cabinet_parts, confidence_threshold=1.1)
        assert len(result.joints) == 0
        assert len(result.review) == 3

    def test_requires_two_parts(self):
        with pytest.raises(ValueError):
            estimate_joints([ArticulatedPart("only", box_vertices(0, 0, 0, 1, 1, 1))])


class TestUrdfExport:
    """URDF 导出与结构校验。"""

    def test_export_and_validate(self, cabinet_parts):
        result = estimate_joints(cabinet_parts)
        urdf = result_to_urdf(result, cabinet_parts, object_name="cabinet")
        root = validate_urdf(urdf)  # 结构合法
        assert root.get("name") == "cabinet"
        links = {el.get("name") for el in root.findall("link")}
        assert links == {"cabinet_body", "drawer_top", "drawer_mid", "door_left"}
        joints = root.findall("joint")
        assert len(joints) == 3
        types = {j.get("name"): j.get("type") for j in joints}
        assert types["cabinet_body_to_drawer_top"] == "prismatic"
        assert types["cabinet_body_to_door_left"] == "revolute"
        # revolute 限位单位为弧度
        door = next(j for j in joints if j.get("name") == "cabinet_body_to_door_left")
        limit = door.find("limit")
        assert float(limit.get("upper")) <= np.deg2rad(110) + 1e-9

    def test_export_is_xml_parseable(self, cabinet_parts):
        result = estimate_joints(cabinet_parts)
        urdf = result_to_urdf(result, cabinet_parts)
        ET.fromstring(urdf)  # 不抛异常即可

    def test_legacy_export_keeps_its_placeholder_shape(self, cabinet_parts):
        """旧接口原样保留：包裹盒碰撞与固定的 ``50`` / ``2``，交付请用 export_package。"""
        result = estimate_joints(cabinet_parts)
        root = ET.fromstring(result_to_urdf(result, cabinet_parts))
        collisions = root.findall("link/collision/geometry/box")
        assert len(collisions) == 4
        assert {limit.get("effort") for limit in root.findall("joint/limit")} == {"50"}
        assert {limit.get("velocity") for limit in root.findall("joint/limit")} == {"2"}


def _asset(
    child_points: np.ndarray,
    *,
    joint_type: JointType = JointType.REVOLUTE,
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0),
    axis: tuple[float, float, float] = (0.0, 0.0, 1.0),
    kind: str | None = "door",
    mesh_path: str | None = None,
) -> tuple[ArticulationResult, list[ArticulatedPart]]:
    """A base plate at the origin and one part it moves, with a hand-made joint."""
    base = ArticulatedPart(
        "body", box_vertices(0, 0, -0.05, 1.0, 1.0, 0.1), kind="base"
    )
    child = ArticulatedPart("flap", child_points, kind=kind, mesh_path=mesh_path)
    bounds = (0.0, 0.3) if joint_type is JointType.PRISMATIC else (0.0, 1.0)
    joint = JointSpec(
        name="hinge",
        parent="body",
        child="flap",
        joint_type=joint_type,
        axis=axis,
        origin=origin,
        lower=bounds[0],
        upper=bounds[1],
    )
    return ArticulationResult(base="body", joints=[joint]), [base, child]


class TestExportPackage:
    """交付用 URDF 包：凸包碰撞、真实质量属性、有界驱动上限。"""

    def test_cabinet_package(self, tmp_path, cabinet_parts):
        result = estimate_joints(cabinet_parts)
        package = export_package(result, cabinet_parts, tmp_path, object_name="cabinet")
        text = package.urdf.read_text(encoding="utf-8")
        model = read_urdf(text)  # the static gate of the core accepts it
        assert model.root_link == "cabinet_body"
        assert {link.name for link in model.links} == {
            "cabinet_body",
            "drawer_top",
            "drawer_mid",
            "door_left",
        }
        # every file the package names is inside it, and nothing else was written
        written = {
            path.relative_to(tmp_path).as_posix()
            for path in tmp_path.rglob("*")
            if path.is_file()
        }
        assert written == set(package.files) | {"model.urdf"}
        for link in model.links:
            (collision,) = link.collisions
            assert collision.kind == "mesh" and collision.mesh in package.files
            piece = read_obj((tmp_path / collision.mesh).read_text(encoding="utf-8"))
            assert check_mesh(piece).ok and check_convex(piece).is_convex
        # no box is left as collision geometry
        assert "<box" not in text

    def test_mass_comes_from_the_hull_volume(self, tmp_path, cabinet_parts):
        """Each link weighs its box volume at 1000 kg/m³; the jittered points add a little."""
        result = estimate_joints(cabinet_parts)
        package = export_package(result, cabinet_parts, tmp_path)
        expected = {
            "cabinet_body": 0.8 * 0.5 * 1.0,
            "drawer_top": 0.36 * 0.06 * 0.18,
            "drawer_mid": 0.36 * 0.06 * 0.18,
            "door_left": 0.30 * 0.04 * 0.40,
        }
        for name, volume in expected.items():
            assert package.masses[name].mass == pytest.approx(1000.0 * volume, rel=0.05)
            assert package.masses[name].notes["density"]["source"] == "assumed"
        # the centre of mass sits where the part is, in world coordinates
        joint = next(j for j in result.joints if j.child == "door_left")
        centre = np.asarray(package.masses["door_left"].center_of_mass) + np.asarray(
            joint.origin
        )
        assert centre == pytest.approx((0.0, 0.27, 0.22), abs=1e-2)

    def test_drives_are_bounded_by_the_class_of_the_part(self, tmp_path, cabinet_parts):
        """A drawer gets the drawer budget, a door the door budget; none gets the old 50."""
        result = estimate_joints(cabinet_parts)
        package = export_package(result, cabinet_parts, tmp_path)
        kinds = {part.name: part.kind for part in cabinet_parts}
        for joint in result.joints:
            budget = JOINT_CLASSES[kinds[joint.child]]
            limits = package.limits[joint.name]
            assert package.joint_classes[joint.name] == kinds[joint.child]
            assert 0.0 < limits.effort <= budget.effort_max
            assert limits.velocity == budget.velocity
            assert limits.source == "derived"
        drawer = package.limits["cabinet_body_to_drawer_top"]
        assert drawer.effort == pytest.approx(
            package.masses["drawer_top"].mass * (0.3 * 9.81 + 1.0)
        )
        assert max(limits.effort for limits in package.limits.values()) < 50.0
        root = ET.fromstring(package.urdf.read_text(encoding="utf-8"))
        damping = {
            joint.get("name"): joint.find("dynamics").get("damping")
            for joint in root.findall("joint")
        }
        assert damping == {
            "cabinet_body_to_drawer_top": "0.5",
            "cabinet_body_to_drawer_mid": "0.5",
            "cabinet_body_to_door_left": "0.05",
        }

    def test_density_scales_mass_and_force(self, tmp_path, cabinet_parts):
        result = estimate_joints(cabinet_parts)
        light = export_package(
            result, cabinet_parts, tmp_path / "light", density_kg_m3=500.0
        )
        heavy = export_package(result, cabinet_parts, tmp_path / "heavy")
        for name, mass in light.masses.items():
            assert mass.mass == pytest.approx(0.5 * heavy.masses[name].mass)
            assert mass.notes["density"]["source"] == "density_prior"
        name = "cabinet_body_to_drawer_top"
        assert light.limits[name].effort == pytest.approx(
            0.5 * heavy.limits[name].effort
        )

    def test_a_class_can_be_chosen_and_an_unknown_one_is_refused(
        self, tmp_path, cabinet_parts
    ):
        result = estimate_joints(cabinet_parts)
        door = "cabinet_body_to_door_left"
        package = export_package(
            result, cabinet_parts, tmp_path, joint_classes={door: "heavy_door"}
        )
        assert package.limits[door].velocity == JOINT_CLASSES["heavy_door"].velocity
        root = tmp_path / "refused"
        with pytest.raises(ExportError, match="unknown joint class"):
            export_package(
                result, cabinet_parts, root, joint_classes={door: "revolving"}
            )
        assert not root.exists()  # nothing is written for a refused package

    def test_off_centre_mass_and_full_inertia(self, tmp_path):
        """An L-shaped part gets its own centre of mass and inertia, not those of its box."""
        corner = box_vertices(0.0, 0.0, 0.05, 0.4, 0.1, 0.1)
        upright = box_vertices(0.15, 0.0, 0.15, 0.1, 0.1, 0.2)
        result, parts = _asset(np.vstack((corner, upright)), origin=(-0.2, 0.0, 0.0))
        package = export_package(result, parts, tmp_path)
        mass = package.masses["flap"]
        cloud = parts[1].vertices - np.asarray([-0.2, 0.0, 0.0])
        box_centre = (cloud.min(axis=0) + cloud.max(axis=0)) / 2.0
        assert np.linalg.norm(np.asarray(mass.center_of_mass) - box_centre) > 1e-3
        inertia = mass.urdf_inertia()
        assert max(abs(inertia[key]) for key in ("ixy", "ixz", "iyz")) > 1e-6
        root = ET.fromstring(package.urdf.read_text(encoding="utf-8"))
        link = next(link for link in root.findall("link") if link.get("name") == "flap")
        written = link.find("inertial/inertia").attrib
        assert {key: float(value) for key, value in written.items()} == pytest.approx(
            inertia
        )
        assert [float(v) for v in link.find("inertial/origin").get("xyz").split()] == (
            pytest.approx(list(mass.center_of_mass))
        )

    def test_a_flat_part_gets_a_thickness(self, tmp_path):
        """Points on one surface span no volume; the part becomes a thin slab."""
        rectangle = np.array(
            [[x, y, 0.3] for x in (0.0, 0.3, 0.3, 0.0, 0.15) for y in (0.0, 0.2)]
        )
        result, parts = _asset(
            rectangle, joint_type=JointType.PRISMATIC, axis=(0.0, 0.0, 1.0), kind=None
        )
        package = export_package(result, parts, tmp_path)
        assert package.flat_parts == ("flap",)
        model = read_urdf(package.urdf.read_text(encoding="utf-8"))
        piece = read_obj((tmp_path / model.links[1].collisions[0].mesh).read_text())
        low, high = piece.bounds()
        assert high[2] - low[2] == pytest.approx(0.01, abs=1e-9)
        assert package.masses["flap"].mass == pytest.approx(0.3 * 0.2 * 0.01 * 1000.0)

    def test_a_class_must_fit_the_joint_type(self, tmp_path):
        """A hint that names a class of another joint type is ignored; a chosen one is refused."""
        points = box_vertices(0.15, 0.1, 0.2, 0.3, 0.2, 0.4)
        hinted, parts = _asset(points, joint_type=JointType.PRISMATIC, kind="lid")
        package = export_package(hinted, parts, tmp_path)
        assert package.joint_classes == {"hinge": "drawer"}
        with pytest.raises(ExportError, match="is for revolute joints"):
            export_package(
                hinted, parts, tmp_path / "refused", joint_classes={"hinge": "lid"}
            )

    def test_a_visual_mesh_is_copied_into_the_package(self, tmp_path):
        mesh = tmp_path / "source" / "flap.obj"
        mesh.parent.mkdir()
        mesh.write_text(
            "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\nf 1 3 2\nf 1 2 4\nf 2 3 4\nf 1 4 3\n"
        )
        result, parts = _asset(
            box_vertices(0.15, 0.1, 0.2, 0.3, 0.2, 0.4),
            origin=(0.0, 0.1, 0.0),
            mesh_path=str(mesh),
        )
        package = export_package(result, parts, tmp_path / "package")
        copied = tmp_path / "package" / "visual" / "flap.obj"
        assert copied.read_bytes() == mesh.read_bytes()
        assert "visual/flap.obj" in package.files
        model = read_urdf(package.urdf.read_text(encoding="utf-8"))
        flap = model.links[1]
        # the mesh file is in world rest pose; its origin brings it into the link frame
        assert flap.visuals[0].mesh == "visual/flap.obj"
        assert flap.visuals[0].origin_xyz == pytest.approx((0.0, -0.1, 0.0))
        assert flap.collisions[0].mesh.startswith("collision/")

    def test_a_missing_mesh_file_writes_nothing(self, tmp_path):
        result, parts = _asset(
            box_vertices(0.15, 0.1, 0.2, 0.3, 0.2, 0.4),
            mesh_path=str(tmp_path / "nowhere" / "flap.obj"),
        )
        with pytest.raises(ExportError, match="does not exist"):
            export_package(result, parts, tmp_path / "package")
        assert not (tmp_path / "package").exists()

    def test_mimic_joints(self, tmp_path, cabinet_parts):
        result = estimate_joints(cabinet_parts)
        drawers = sorted(
            joint.name
            for joint in result.joints
            if joint.joint_type is JointType.PRISMATIC
        )
        package = export_package(
            result, cabinet_parts, tmp_path, mimics={drawers[1]: drawers[0]}
        )
        model = read_urdf(package.urdf.read_text(encoding="utf-8"))
        follower = next(joint for joint in model.joints if joint.name == drawers[1])
        assert (follower.mimic, follower.mimic_multiplier, follower.mimic_offset) == (
            drawers[0],
            1.0,
            0.0,
        )
        assert (
            f'<mimic joint="{drawers[0]}" multiplier="1" offset="0"/>'
            in package.urdf.read_text(encoding="utf-8")
        )
        # the relation is a constraint the program cannot hold, so the program refuses it
        with pytest.raises(UrdfError, match="mimics another joint"):
            to_program(model)
        with pytest.raises(ExportError, match="is not estimated"):
            export_package(
                result,
                cabinet_parts,
                tmp_path / "unknown",
                mimics={"ghost": drawers[0]},
            )
        with pytest.raises(ExportError, match="mimic cycle"):
            export_package(
                result,
                cabinet_parts,
                tmp_path / "cycle",
                mimics={drawers[0]: drawers[1], drawers[1]: drawers[0]},
            )

    def test_a_nested_joint_is_placed_relative_to_its_parent(self, tmp_path):
        base = ArticulatedPart(
            "body", box_vertices(0, 0, -0.05, 1.0, 1.0, 0.1), kind="base"
        )
        arm = ArticulatedPart(
            "arm", box_vertices(1.0, 0.0, 0.1, 0.4, 0.1, 0.1), kind="drawer"
        )
        tip = ArticulatedPart(
            "tip", box_vertices(1.0, 0.0, 0.5, 0.1, 0.1, 0.4), kind="door"
        )
        slide = JointSpec(
            "slide",
            "body",
            "arm",
            JointType.PRISMATIC,
            (1.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            0.0,
            0.3,
        )
        hinge = JointSpec(
            "hinge",
            "arm",
            "tip",
            JointType.REVOLUTE,
            (0.0, 0.0, 1.0),
            (1.0, 0.0, 0.3),
            0.0,
            1.0,
        )
        result = ArticulationResult(
            base="body", joints=[hinge, slide]
        )  # child first on purpose
        package = export_package(result, [base, arm, tip], tmp_path)
        model = read_urdf(package.urdf.read_text(encoding="utf-8"))
        by_name = {joint.name: joint for joint in model.joints}
        assert by_name["slide"].origin_xyz == pytest.approx((1.0, 0.0, 0.0))
        assert by_name["hinge"].origin_xyz == pytest.approx((0.0, 0.0, 0.3))
        assert by_name["hinge"].parent == "arm"

    def test_broken_inputs_are_refused(self, tmp_path):
        points = box_vertices(0.15, 0.1, 0.2, 0.3, 0.2, 0.4)
        result, parts = _asset(points)
        with pytest.raises(KeyError, match="base part"):
            export_package(result, [], tmp_path)
        with pytest.raises(KeyError, match="child 'flap'"):
            export_package(result, parts[:1], tmp_path)
        with pytest.raises(ExportError, match="not a valid URDF name"):
            export_package(result, parts, tmp_path, object_name='a"b')
        with pytest.raises(ExportError, match="finite and positive"):
            export_package(result, parts, tmp_path, density_kg_m3=-1.0)
        line = np.array([[x, 0.0, 0.0] for x in np.linspace(0.0, 0.3, 6)])
        flat_line, line_parts = _asset(line, joint_type=JointType.PRISMATIC)
        with pytest.raises(ExportError, match="do not span a solid"):
            export_package(flat_line, line_parts, tmp_path)
        loop = JointSpec(
            "loop",
            "flap",
            "body",
            JointType.REVOLUTE,
            (0.0, 0.0, 1.0),
            (0.0, 0.0, 0.0),
            0.0,
            1.0,
        )
        with pytest.raises(ExportError, match="may not move the base"):
            export_package(
                ArticulationResult(base="body", joints=[loop]), parts, tmp_path
            )
        orphan = JointSpec(
            "orphan",
            "ghost",
            "flap",
            JointType.REVOLUTE,
            (0.0, 0.0, 1.0),
            (0.0, 0.0, 0.0),
            0.0,
            1.0,
        )
        with pytest.raises(ExportError, match="frame is unknown"):
            export_package(
                ArticulationResult(base="body", joints=[orphan]), parts, tmp_path
            )
        assert list(tmp_path.iterdir()) == []

    def test_record_is_plain_data(self, tmp_path):
        result, parts = _asset(box_vertices(0.15, 0.1, 0.2, 0.3, 0.2, 0.4))
        package = export_package(result, parts, tmp_path)
        record = json.loads(json.dumps(package.record()))
        assert record["joint_classes"] == {"hinge": "door"}
        assert record["limits"]["hinge"]["source"] == "derived"
        assert record["masses"]["flap"]["density"]["source"] == "assumed"
        assert record["flat_parts"] == [] and "model.urdf" not in record["files"]


class TestBatch:
    """批量标注落盘（results.json + review.jsonl）。"""

    def test_batch_annotate_writes_review_queue(self, cabinet_parts, tmp_path: Path):
        summary = batch_annotate(
            [("cabinet_a", cabinet_parts)], tmp_path, confidence_threshold=1.1
        )
        assert summary["assets"] == 1
        assert summary["joints_auto_accepted"] == 0
        assert summary["items_need_review"] == 3
        assert summary["auto_acceptance_rate"] == 0.0
        results = json.loads((tmp_path / "results.json").read_text(encoding="utf-8"))
        assert "cabinet_a" in results
        review_lines = (
            (tmp_path / "review.jsonl").read_text(encoding="utf-8").strip().splitlines()
        )
        assert len(review_lines) == 3
        first = json.loads(review_lines[0])
        assert first["asset"] == "cabinet_a"
        assert "part" in first and "reason" in first

    def test_batch_with_verifier_moves_failures_to_review(
        self, cabinet_parts, tmp_path: Path
    ):
        """闭环验证接入：验证器判否的关节应降级进 review.jsonl，
        且 reason 带仿真读数；验证器异常不中断批次。
        """

        class FakeVerifier:
            def __init__(self, fail_names=(), raise_exc=False):
                self._fail = set(fail_names)
                self._raise = raise_exc

            def verify(self, result, parts, object_name="obj"):
                if self._raise:
                    raise RuntimeError("sim backend down")
                from plugins.predictors.articulation_gen.core.verify import (
                    JointCheck,
                    VerificationReport,
                )

                return VerificationReport(
                    checks=[
                        JointCheck(
                            joint=j.name,
                            child=j.child,
                            target=j.upper,
                            achieved=j.upper * 0.5 if j.name in self._fail else j.upper,
                            tracking_error=(
                                0.0 if j.name not in self._fail else j.upper * 0.5
                            ),
                            passed=j.name not in self._fail,
                            reason=(
                                "开合到位"
                                if j.name not in self._fail
                                else "关节未到达限位"
                            ),
                        )
                        for j in result.joints
                    ]
                )

        # 柜体 fixture 有 3 个关节；让 door 判否
        door_name = "cabinet_body_to_door_left"
        summary = batch_annotate(
            [("cab_a", cabinet_parts)],
            tmp_path,
            verifier=FakeVerifier(fail_names={door_name}),
        )
        assert summary["joints_auto_accepted"] == 2
        assert summary["items_need_review"] == 1
        assert summary["sim_rejected"] == 1
        review = json.loads(
            (tmp_path / "review.jsonl")
            .read_text(encoding="utf-8")
            .strip()
            .splitlines()[0]
        )
        assert review["asset"] == "cab_a"
        assert "未到达限位" in review["reason"]
        assert "实际到达" in review["reason"]

        # 验证器抛异常 → 全部进复核队列（reason 含异常信息），批次不中断，
        # 且不计入 sim_rejected（仿真未实际运行）
        summary = batch_annotate(
            [("cab_b", cabinet_parts)],
            tmp_path / "b",
            verifier=FakeVerifier(raise_exc=True),
        )
        assert summary["joints_auto_accepted"] == 0
        assert summary["items_need_review"] == 3
        assert summary["sim_rejected"] == 0
        b_review = json.loads(
            (tmp_path / "b" / "review.jsonl")
            .read_text(encoding="utf-8")
            .strip()
            .splitlines()[0]
        )
        assert "仿真验证异常" in b_review["reason"]


class TestLabeledMeshPath:
    """路径 1：命名节点 GLB → 部件 → 关节（trimesh 往返）。"""

    def test_glb_roundtrip(self, tmp_path: Path):
        trimesh = pytest.importorskip("trimesh")
        scene = trimesh.Scene()
        base = trimesh.creation.box(extents=(0.8, 0.5, 1.0))
        base.apply_translation((0, 0, 0.5))
        drawer = trimesh.creation.box(extents=(0.36, 0.4, 0.18))
        drawer.apply_translation((0, 0.1, 0.78))
        scene.add_geometry(base, geom_name="cabinet_body", node_name="cabinet_body")
        scene.add_geometry(drawer, geom_name="drawer_top", node_name="drawer_top")
        path = tmp_path / "cabinet.glb"
        scene.export(str(path))

        from plugins.predictors.articulation_gen import annotate_labeled_mesh

        result, parts = annotate_labeled_mesh(path)
        assert {p.name for p in parts} == {"cabinet_body", "drawer_top"}
        assert result.base == "cabinet_body"
        (drawer_joint,) = result.joints
        assert drawer_joint.joint_type is JointType.PRISMATIC
        # 真实深抽屉：行程 = 深度 0.4 × 0.95
        assert abs(drawer_joint.upper - 0.38) < 1e-6
        assert result.review == []


class TestSegmentGuards:
    """可选依赖 guard 与数据模型默认值。"""

    def test_detector_requires_ultralytics(self):
        pytest.importorskip("sys")
        try:
            import ultralytics  # noqa: F401
        except ImportError:
            with pytest.raises(ImportError, match="ultralytics"):
                YoloPartDetector("nope.pt")

    def test_detection_dataclass_defaults(self):
        d = Detection(box=(0, 0, 10, 10), label="drawer", score=0.9)
        assert d.mask is None

    def test_default_classes_cover_joint_parts(self):
        assert "drawer" in DEFAULT_CLASSES and "door" in DEFAULT_CLASSES
