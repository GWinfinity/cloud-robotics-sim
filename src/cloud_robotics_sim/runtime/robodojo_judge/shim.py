"""Shims backing the vendored RoboDojo reward manager (func_parser/layout/robot).

The vendored :class:`~.vendor_reward_manager.RewardManager` and
:class:`~.vendor_func_parser.Func_Parser` expect the RoboDojo runtime object
graph (``env.scene_manager.layout_manager`` / ``env.robot_manager``). This
module re-implements exactly the surface the vendored code touches, backed by
a pluggable pose provider so the same shims serve:

* compile time (``tools/robodojo_checks.py``) — poses come from the frozen
  layout in ``instance.json``; used to execute upstream ``run_reward()``
  verbatim and serialize the resulting check/query lists;
* runtime (:class:`~cloud_robotics_sim.runtime.efe.EfeRobodojoTask`) — poses
  come from the Genesis whole-world entity's links.

Semantics replicate ``env/scene_manager/layout_manager.py`` and
``env/robot_manager/robot_manager.py`` (RoboDojo @ cb2a37d, MIT) for the
rigid/geometry subset; articulation-only branches (``base_link`` functional
points, joint state capture) raise :class:`RobodojoJudgeError` — Phase 2a
bridges the 40 rigid+geometry tasks only.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from . import vendor_t3d as t3d
from .vendor_transformer import pose_to_matrix


class RobodojoJudgeError(RuntimeError):
    """The judge cannot evaluate this task/spec (unsupported content)."""


#: Pose provider: instance name -> (pos xyz, quat wxyz) in the world frame.
PoseFn = Callable[[str], tuple[np.ndarray, np.ndarray]]
#: Endpose provider: arm name -> pose7 (x,y,z,qw,qx,qy,qz) in the world frame.
EndposeFn = Callable[[str], np.ndarray]
#: Gripper provider: arm name -> gripper joint positions (joint7, joint8).
GripperFn = Callable[[str], np.ndarray]


class ShimRobot:
    """One dual-X5 arm as the vendored func_parser sees it.

    Mirrors the attributes ``robot_manager.py``/``func_parser.py`` read:
    ``type == "target"``, ``arm_name`` (``left_arm``/``right_arm`` — the
    ``_set_robot_obs_name`` dual-target naming), ``ee_link_name`` (``link6``
    per ``Assets/Robots/x5/robot_config.yml``) and ``gripper_scale``
    (``[-0.01, 0.044]`` from the same config).
    """

    def __init__(
        self,
        arm_name: str,
        ee_link_name: str,
        gripper_scale: list[float],
        type: str = "target",
    ):
        self.type = type
        self.arm_name = arm_name
        self.gripper_name = arm_name.replace("_arm", "_ee")
        self.ee_link_name = ee_link_name
        self.gripper_scale = list(gripper_scale)


class ShimRobotManager:
    """``robot_manager.py`` surface used by the vendored func_parser."""

    def __init__(
        self,
        robots: list[ShimRobot],
        endpose_fn: EndposeFn,
        gripper_fn: GripperFn,
    ):
        self.robot_list = list(robots)
        self._endpose_fn = endpose_fn
        self._gripper_fn = gripper_fn

    def get_real_endpose(
        self,
        robot: ShimRobot,
        env_idx_list: list[int] | None = None,
        is_relative: bool = True,
    ) -> dict[int, np.ndarray]:
        """World-frame ee pose7 per env (env origin is the world origin)."""
        idxs = env_idx_list if env_idx_list is not None else [0]
        pose = np.asarray(self._endpose_fn(robot.arm_name), dtype=float).reshape(7)
        return {i: pose.copy() for i in idxs}

    def get_end_effector_real_val(
        self,
        robot: ShimRobot,
        env_idx_list: list[int] | None = None,
    ) -> dict[int, np.ndarray]:
        """Gripper joint positions (joint7/joint8) per env."""
        idxs = env_idx_list if env_idx_list is not None else [0]
        val = np.asarray(self._gripper_fn(robot.arm_name), dtype=float).reshape(-1)
        return {i: val.copy() for i in idxs}

    def get_robot_by_arm_name(self, arm_name: str) -> ShimRobot:
        for robot in self.robot_list:
            if robot.arm_name == arm_name:
                return robot
        raise RobodojoJudgeError(f"no robot with arm_name {arm_name!r}")


class _SceneObjectStub:
    """Non-None placeholder for ``layout_manager.get_scene_object``.

    ``Func_Parser.update_object_state`` only checks the instance exists and
    reads joint state for articulations; rigid/geometry instances never touch
    the returned object beyond the None check.
    """

    def get_all_joints_info(self) -> dict:
        raise RobodojoJudgeError("articulation joint state is Phase 2b scope")


class _FluidStub:
    """Fluid scene object: particle positions + spawn pose.

    Mirrors ``fluid.py``'s surface the vendored ``is_A_fluid_in_B`` reads:
    ``get_particle_positions()[0]`` (positions in the fluid's LOCAL frame,
    which the check transforms by ``init_ori``/``init_pos``) plus the
    ``init_pos``/``init_ori`` attributes. The particle provider supplies all
    three — the static nop env serves the frozen volume sample at the layout
    pose; the runtime serves live world positions with an identity pose.
    """

    def __init__(self, particle_fn, inst_name: str):
        self._particle_fn = particle_fn
        self._inst_name = inst_name
        positions, init_pos, init_ori = particle_fn(inst_name)
        self._positions = np.asarray(positions, dtype=float).reshape(-1, 3)
        self.init_pos = np.asarray(init_pos, dtype=float).reshape(3)
        self.init_ori = np.asarray(init_ori, dtype=float).reshape(4)

    def get_particle_positions(self):
        return (self._positions,)


class _GarmentStub:
    """Garment scene object: live cloth vertices in the source mesh order.

    Mirrors ``garment.py``'s ``sample_mesh_vertices`` the vendored
    ``is_garment_*`` predicates read: ``(transformed_mesh_points,
    mesh_points, pos_world, ori_world)`` where the transformed points are
    world-frame and indexed like the source mesh (the keypoint ``id`` lists
    in the asset metadata index into them). The provider supplies all four —
    the static nop env serves the frozen rest mesh at the layout pose; the
    runtime serves live particle positions mapped back to the source order.
    """

    def __init__(self, mesh_fn, inst_name: str):
        self._mesh_fn = mesh_fn
        self._inst_name = inst_name

    def sample_mesh_vertices(self):
        transformed, local, pos, ori = self._mesh_fn(self._inst_name)
        return (
            np.asarray(transformed, dtype=float).reshape(-1, 3),
            np.asarray(local, dtype=float).reshape(-1, 3),
            np.asarray(pos, dtype=float).reshape(3),
            np.asarray(ori, dtype=float).reshape(4),
        )


class _ArticulationStub:
    """Articulation scene object: live joint state + link poses.

    Mirrors ``articulation.py``'s ``get_joint_info``/``get_all_joints_info``/
    ``get_link_pose``: joint positions come from the live world qpos (via
    ``joint_pos_fn``), limits from the exported USD joint table, link poses
    from the world entity's nested bodies (``links`` maps USD part names to
    MJCF body names).
    """

    def __init__(self, entry: dict, joint_pos_fn, link_pose_fn):
        self._joints = entry.get("joints") or {}
        self._links = entry.get("links") or {}
        self._joint_pos_fn = joint_pos_fn
        self._link_pose_fn = link_pose_fn

    def get_joint_info(self, joint_name: str = "button_joint") -> dict:
        joint = self._joints.get(joint_name)
        if joint is None:
            raise RobodojoJudgeError(f"joint {joint_name!r} not in judge spec")
        names = list(self._joints)
        return {
            "index": names.index(joint_name),
            "position": float(self._joint_pos_fn(joint["qpos_index"])),
            "lower": joint["lower"],
            "upper": joint["upper"],
        }

    def get_all_joints_info(self) -> dict:
        return {name: self.get_joint_info(name) for name in self._joints}

    def get_link_pose(self, link_name: str) -> np.ndarray:
        body = self._links.get(link_name)
        if body is None:
            raise RobodojoJudgeError(f"link {link_name!r} not in judge spec")
        pos, quat = self._link_pose_fn(body)
        return np.concatenate(
            [
                np.asarray(pos, dtype=float).reshape(3),
                np.asarray(quat, dtype=float).reshape(4),
            ]
        )


def articulation_link_poses(
    root_pose: tuple[np.ndarray, np.ndarray],
    root_part: str,
    joints: dict[str, dict],
    positions: dict[str, float] | None = None,
    root_body: str | None = None,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Static FK over one articulation's exported joint table.

    Reproduces MJCF joint semantics offline (slide = translate along the
    child-frame axis, hinge = rotate about it) so the generator's frozen-nop
    assert and the offline nop gate can evaluate base_link functional points
    without an engine. ``joints`` is the spec table (insertion order =
    parent-before-child); ``positions`` maps joint name -> qpos (defaults to
    each joint's exported ``rest``). Returns MJCF body name -> (pos, quat);
    ``root_body`` (when given) maps the root part's body name to root_pose.
    """
    from .vendor_t3d import quaternions as _quat
    from .vendor_transformer import pose_to_matrix

    positions = positions or {}
    matrices: dict[str, np.ndarray] = {
        root_part: pose_to_matrix([*root_pose[0], *root_pose[1]])
    }
    bodies: dict[str, str] = {}
    if root_body is not None:
        bodies[root_part] = root_body
    for name, joint in joints.items():
        parent = joint["parent"]
        if parent not in matrices:
            raise RobodojoJudgeError(
                f"articulation FK: parent {parent!r} of joint {name!r} not resolved"
            )
        q = float(positions.get(name, joint.get("rest", 0.0)))
        body_matrix = pose_to_matrix([*joint["body_pos"], *joint["body_quat"]])
        axis = np.asarray(joint["axis"], dtype=float)
        motion = np.eye(4)
        if joint["type"] == "prismatic":
            motion[:3, 3] = axis * q
        else:
            motion[:3, :3] = _quat.quat2mat(
                np.concatenate([[np.cos(q / 2)], axis * np.sin(q / 2)])
            )
        matrices[joint["part"]] = matrices[parent] @ body_matrix @ motion
        bodies[joint["part"]] = joint["body"]
    poses: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for part, matrix in matrices.items():
        body = bodies.get(part)
        if body is None:
            continue
        poses[body] = (matrix[:3, 3].copy(), _quat.mat2quat(matrix[:3, :3]))
    return poses


class ShimLayoutManager:
    """``layout_manager.py`` surface used by the vendored func_parser.

    ``objects`` maps each task-relevant label to::

        {
            "inst_name": str,          # instance name (== label for our port)
            "type": "rigid" | "geometry",
            "metadata": dict,          # the asset's mirrored metadata.json
            "record": dict,            # the layout record (inst_name/label/...)
        }

    ``pose_fn`` resolves an instance name to its current world-frame pose.
    """

    def __init__(
        self,
        objects: dict[str, dict],
        pose_fn: PoseFn,
        joint_pos_fn: Callable[[int], float] | None = None,
        link_pose_fn: Callable[[str], tuple[np.ndarray, np.ndarray]] | None = None,
        particle_fn: Callable[[str], tuple] | None = None,
        garment_mesh_fn: Callable[[str], tuple] | None = None,
    ):
        self._objects = dict(objects)
        self._pose_fn = pose_fn
        self._joint_pos_fn = joint_pos_fn
        self._link_pose_fn = link_pose_fn
        self._particle_fn = particle_fn
        self._garment_mesh_fn = garment_mesh_fn
        self.instance_type_by_env: list[dict[str, str]] = [
            {o["inst_name"]: o["type"] for o in self._objects.values()}
        ]

    # -- instance lookup -------------------------------------------------
    def get_instance_name(
        self, env_idx: int = 0, label: str | None = None
    ) -> str | None:
        entry = self._objects.get(label) if label is not None else None
        return entry["inst_name"] if entry else None

    def get_labels_by_prefix(self, env_idx: int = 0, prefix: str = "") -> list[str]:
        # Upstream iterates Rigid/Geometry/Articulation/Garment/Fluid layout
        # records in order; our objects table preserves the layout order.
        return [label for label in self._objects if label.startswith(prefix)]

    def get_layout_records(self, env_idx: int, object_type: str) -> list[dict]:
        want = object_type.lower()
        return [o["record"] for o in self._objects.values() if o["type"] == want]

    def get_scene_object(self, env_idx: int = 0, inst_name: str | None = None) -> Any:
        for entry in self._objects.values():
            if entry["inst_name"] == inst_name:
                if entry["type"] == "articulation":
                    if self._joint_pos_fn is None or self._link_pose_fn is None:
                        raise RobodojoJudgeError(
                            f"articulation {inst_name!r} needs joint/link providers"
                        )
                    return _ArticulationStub(
                        entry, self._joint_pos_fn, self._link_pose_fn
                    )
                if entry["type"] == "fluid":
                    if self._particle_fn is None or inst_name is None:
                        raise RobodojoJudgeError(
                            f"fluid {inst_name!r} needs a particle provider"
                        )
                    return _FluidStub(self._particle_fn, inst_name)
                if entry["type"] == "garment":
                    if self._garment_mesh_fn is None or inst_name is None:
                        raise RobodojoJudgeError(
                            f"garment {inst_name!r} needs a mesh provider"
                        )
                    return _GarmentStub(self._garment_mesh_fn, inst_name)
                return _SceneObjectStub()
        return None

    # -- state -----------------------------------------------------------
    def get_instance_pose(
        self,
        env_idx: int = 0,
        label: str | None = None,
        inst_name: str | None = None,
        relative: bool = True,
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        if inst_name is None:
            inst_name = self.get_instance_name(env_idx=env_idx, label=label)
        if inst_name is None:
            return (None, None)
        pos, rot = self._pose_fn(inst_name)
        return (
            np.asarray(pos, dtype=float).reshape(3),
            np.asarray(rot, dtype=float).reshape(4),
        )

    def get_instance_metadata(
        self,
        env_idx: int = 0,
        inst_name: str | None = None,
        label: str | None = None,
    ) -> dict | None:
        if inst_name is None:
            inst_name = self.get_instance_name(env_idx=env_idx, label=label)
        for entry in self._objects.values():
            if entry["inst_name"] == inst_name:
                metadata: dict = entry["metadata"]
                return metadata
        return None

    def get_instance_bbox_vertices(
        self, inst_name: str, env_idx: int = 0
    ) -> np.ndarray | None:
        metadata = self.get_instance_metadata(env_idx=env_idx, inst_name=inst_name)
        if metadata is not None:
            vertices = (
                metadata.get("geometry", {}).get("oriented_bbox", {}).get("vertices")
            )
            if vertices is not None:
                result: np.ndarray = np.asarray(vertices, dtype=float).reshape(-1, 3)
                return result
        return None

    # -- functional/support points (rigid path of layout_manager) --------
    @staticmethod
    def _to_matrix(pos: np.ndarray, rot: np.ndarray) -> np.ndarray:
        # layout_manager.to_transformation_matrix (wxyz).
        matrix: np.ndarray = pose_to_matrix(
            [
                *np.asarray(pos, dtype=float).reshape(3),
                *np.asarray(rot, dtype=float).reshape(4),
            ]
        )
        return matrix

    def get_functional_points(
        self,
        tag: str,
        type: str,
        config: dict | None = None,
        ret: str = "list",
        obj_name: str | None = None,
        env_idx: int | None = None,
    ) -> list:
        data = (config or {}).get(f"{type}", {})
        result = []
        for key, item in data.get("functional", {}).items():
            if key != tag:
                continue
            base_link = item.get("base_link", None)
            pose_list = item.get("frame", None)
            if base_link is not None:
                # layout_manager.get_functional_points base_link path: the
                # actor matrix comes from the live link pose (env origin = 0).
                inst = self.get_scene_object(env_idx=env_idx or 0, inst_name=obj_name)
                if inst is None:
                    raise RobodojoJudgeError(
                        f"functional point {tag!r}: instance {obj_name!r} not found"
                    )
                link_pose = np.asarray(
                    inst.get_link_pose(base_link), dtype=float
                ).reshape(-1)
                actor_matrix = pose_to_matrix(link_pose)
            else:
                pos, rot = self.get_instance_pose(
                    inst_name=obj_name, env_idx=env_idx or 0
                )
                if pos is None or rot is None:
                    raise RobodojoJudgeError(
                        f"functional point {tag!r}: instance {obj_name!r} has no pose"
                    )
                actor_matrix = self._to_matrix(pos, rot)
            if pose_list is not None:
                for pose in pose_list:
                    world_matrix = actor_matrix @ pose_to_matrix(pose)
                    if ret == "matrix":
                        result.append(world_matrix)
                    elif ret == "list":
                        result.append(
                            list(world_matrix[:3, 3].tolist())
                            + list(
                                t3d.quaternions.mat2quat(world_matrix[:3, :3]).tolist()
                            )
                        )
        return result

    def get_support_points(
        self,
        tag: str,
        type: str,
        config: dict | None = None,
        ret: str = "list",
        obj_name: str | None = None,
        env_idx: int | None = None,
        default_pos: Any = None,
        default_ori: Any = None,
        usd_path: Any = None,
    ) -> tuple[list, list] | None:
        data = (config or {}).get(f"{type}", {})
        result_list: list = []
        radius: list = []
        for key, item in data.get("support", {}).items():
            if key != tag:
                continue
            if item.get("base_link") is not None:
                raise RobodojoJudgeError(
                    f"support point {tag!r} uses base_link (articulation) — Phase 2b scope"
                )
            center = item.get("center", [])
            radius = item.get("radius", [])
            if len(center) != len(radius):
                return None
            if default_pos is None or default_ori is None:
                default_pos, default_ori = self.get_instance_pose(
                    inst_name=obj_name, env_idx=env_idx or 0
                )
            if default_pos is None or default_ori is None:
                raise RobodojoJudgeError(
                    f"support point {tag!r}: instance {obj_name!r} has no pose"
                )
            ref_matrix = self._to_matrix(default_pos, default_ori)
            for c in center:
                world_matrix = ref_matrix @ pose_to_matrix(c)
                if ret == "matrix":
                    result_list.append(world_matrix)
                elif ret == "list":
                    result_list.append(
                        list(world_matrix[:3, 3].tolist())
                        + list(t3d.quaternions.mat2quat(world_matrix[:3, :3]).tolist())
                    )
        return (result_list, radius)


class ShimSceneManager:
    """Just the ``layout_manager`` attribute the func_parser reads."""

    def __init__(self, layout_manager: ShimLayoutManager):
        self.layout_manager = layout_manager
        self.env_origins = np.zeros((1, 3))


class ShimEnv:
    """The ``env`` object ``RewardManager.initialize`` expects."""

    def __init__(
        self, layout_manager: ShimLayoutManager, robot_manager: ShimRobotManager
    ):
        self.success = [True]
        self.scene_manager = ShimSceneManager(layout_manager)
        self.robot_manager = robot_manager


#: Interact tasks (make_kong / play_tic_tac_toe / imitate_sorting_sequence)
#: reference a third ``support_arm0`` (the demonstration arm). Our port bakes
#: no support arm, so the judge shims a virtual one pinned at its origin:
#: ``is_robot_(not_)back_to_origin("support_arm0")`` then evaluates exactly as
#: "the support arm never moved", which is true in this port.
SUPPORT_ARM_NAME = "support_arm0"
SUPPORT_ARM_ORIGIN_POSE = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])


def virtual_support_arm() -> ShimRobot:
    """The origin-pinned virtual demonstration arm (type ``support``)."""
    return ShimRobot(SUPPORT_ARM_NAME, "support_link6", [-0.01, 0.044], type="support")
