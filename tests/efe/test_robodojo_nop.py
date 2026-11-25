"""Offline nop gate for the compiled RoboDojo EFE suite.

The frozen start state must NOT already satisfy the task: every compiled
config's world package consistency (meta, frozen qpos/qvel shapes, DOF name
table) is checked and the ``robodojo_verdict`` success must read False under
the nop policy (no verdict info), with no engine and no asset-heavy work.

Skipped when the compiled configs or the RoboDojo asset mirror are absent.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

REPO_ROOT = Path(__file__).resolve().parents[2]
MIRROR = REPO_ROOT / "assets/robodojo"
SUITE_YAML = REPO_ROOT / "data" / "suites" / "efe_robodojo.yaml"

pytestmark = [
    pytest.mark.skipif(not MIRROR.is_dir(), reason="asset mirror not present"),
    pytest.mark.skipif(not SUITE_YAML.is_file(), reason="compiled configs not present"),
]
SUITE = "robodojo"


def _suite_configs() -> list[Path]:
    suite_yaml = REPO_ROOT / "data" / "suites" / f"efe_{SUITE}.yaml"
    if not suite_yaml.is_file():
        return []
    import yaml

    data = yaml.safe_load(suite_yaml.read_text(encoding="utf-8"))
    return [(suite_yaml.parent / rel).resolve() for rel in data["tasks"]]


class _StubWorld:
    def __init__(self, qpos: np.ndarray) -> None:
        self._qpos = qpos

    def get_qpos(self) -> np.ndarray:
        return self._qpos


class _StubScene:
    def __init__(self, world: _StubWorld) -> None:
        self.entities = {"world": world}


def _load(config_path: Path):
    import yaml

    data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    task_cfg = data.get("task") or {}
    success = data.get("success")
    assert isinstance(success, dict), f"{config_path.name}: missing success block"
    assert success.get("type") == "robodojo_verdict", (
        f"{config_path.name}: success type must be robodojo_verdict, "
        f"got {success.get('type')!r}"
    )
    world_cfg = task_cfg.get("world") or {}
    meta_rel = world_cfg.get("meta_path")
    qpos_rel = world_cfg.get("qpos_path")
    qvel_rel = world_cfg.get("qvel_path")
    assert (
        meta_rel and qpos_rel and qvel_rel
    ), f"{config_path.name}: missing world block"
    meta = json.loads((REPO_ROOT / meta_rel).read_text(encoding="utf-8"))
    qpos = np.load(REPO_ROOT / qpos_rel)
    qvel = np.load(REPO_ROOT / qvel_rel)
    assert qvel.shape == qpos.shape
    assert int(meta["nq_world"]) == int(
        qpos.shape[0]
    ), f"{config_path.name}: meta nq_world={meta['nq_world']} != {qpos.shape[0]}"
    assert len(meta.get("qpos_names") or []) == int(qpos.shape[0])
    assert meta.get("labels"), f"{config_path.name}: labels missing"
    assert int(meta.get("step_lim") or 0) > 0, f"{config_path.name}: step_lim missing"
    return success, _StubScene(_StubWorld(qpos)), {}


def test_compiled_robodojo_nop_fails() -> None:
    """Every compiled RoboDojo task: verdict absent at the frozen start."""
    from cloud_robotics_sim.core.success import create_success_condition

    configs = _suite_configs()
    assert configs, f"{SUITE}: no compiled configs"
    failures = []
    for path in configs:
        success, scene, info = _load(path)
        condition = create_success_condition(success)
        assert condition is not None, f"{path.name}: no success condition"
        if condition.evaluate(scene, None, info) is not False:
            failures.append(path.name)
    assert not failures, (
        f"{len(failures)} RoboDojo task(s) already satisfy the verdict at the "
        f"frozen start (nop would score): {failures}"
    )


def _frozen_particles(shim_objects: dict, pose_fn):
    """Frozen fluid particle provider for the nop judge evaluation.

    Serves the fluid asset's bbox vertices (from the spec's metadata) at the
    frozen layout pose — any in-bottle sample keeps ``is_A_fluid_in_B``
    False at the start state (the residual leg fails), so nop stays safe.
    """

    def _particles(inst_name: str):
        entry = shim_objects.get(inst_name)
        if entry is None or entry["type"] != "fluid":
            raise KeyError(f"unknown fluid instance {inst_name!r}")
        vertices = (
            entry.get("metadata", {})
            .get("geometry", {})
            .get("oriented_bbox", {})
            .get("vertices")
        )
        if not vertices:
            raise KeyError(f"fluid {inst_name!r} metadata has no bbox vertices")
        pos, quat = pose_fn(inst_name)
        return (
            np.asarray(vertices, dtype=float).reshape(-1, 3),
            np.asarray(pos, dtype=float),
            np.asarray(quat, dtype=float),
        )

    return _particles


def _frozen_garment_mesh(config_path: Path, shim_objects: dict, pose_fn):
    """Frozen garment mesh provider: exported OBJ verts at the layout pose."""
    import yaml

    data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    world_cfg = (data.get("task") or {}).get("world") or {}
    meta = json.loads((REPO_ROOT / world_cfg["meta_path"]).read_text(encoding="utf-8"))
    obj_by_label = {str(g["inst_name"]): g["obj"] for g in (meta.get("garments") or [])}
    cache: dict[str, np.ndarray] = {}

    def _load_verts(path_rel: str) -> np.ndarray:
        verts = []
        with open(REPO_ROOT / path_rel, encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("v "):
                    verts.append([float(x) for x in line.split()[1:4]])
        return np.asarray(verts, dtype=float).reshape(-1, 3)

    def _mesh(inst_name: str):
        entry = shim_objects.get(inst_name)
        if entry is None or entry["type"] != "garment":
            raise KeyError(f"unknown garment instance {inst_name!r}")
        obj_rel = obj_by_label.get(inst_name)
        if obj_rel is None:
            raise KeyError(f"garment {inst_name!r} missing from world meta garments")
        if obj_rel not in cache:
            cache[obj_rel] = _load_verts(obj_rel)
        verts = cache[obj_rel]
        pos, quat = pose_fn(inst_name)
        w, x, y, z = (float(v) for v in quat)
        rot = np.array(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
            ]
        )
        transformed = verts @ rot.T + np.asarray(pos, dtype=float)
        return (
            transformed,
            verts,
            np.asarray(pos, dtype=float),
            np.asarray(quat, dtype=float),
        )

    return _mesh


def _frozen_pose_provider(config_path: Path, spec: dict):
    """Label -> (pos, quat wxyz) at the frozen start, from pack files only.

    Free bodies (``obj_<label>``) read their ``<label>.pos.*``/``<label>.quat.*``
    slice of the frozen qpos vector; welded bodies (``static_<label>``,
    anchored articulation roots) read their ``pos``/``quat`` attributes from
    the world MJCF. Articulation link poses come from offline FK at the
    exported joint rest values.
    """
    import xml.etree.ElementTree as ET

    import yaml

    data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    world_cfg = (data.get("task") or {}).get("world") or {}
    meta = json.loads((REPO_ROOT / world_cfg["meta_path"]).read_text(encoding="utf-8"))
    qpos = np.load(REPO_ROOT / world_cfg["qpos_path"])
    names = meta["qpos_names"]
    tree = ET.parse(REPO_ROOT / world_cfg["mjcf_path"])

    static_poses: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for body in tree.getroot().iter("body"):
        name = body.get("name") or ""
        pos = [float(v) for v in (body.get("pos") or "0 0 0").split()]
        quat = [float(v) for v in (body.get("quat") or "1 0 0 0").split()]
        static_poses[name] = (np.asarray(pos), np.asarray(quat))

    # Fluids are separate deformable scene entities (never MJCF bodies); their
    # frozen spawn pose lives in the meta's fluids block.
    fluid_poses: dict[str, tuple[np.ndarray, np.ndarray]] = {
        str(f["inst_name"]): (
            np.asarray(f["default_pos"], dtype=float),
            np.asarray(f["default_ori"], dtype=float),
        )
        for f in (meta.get("fluids") or [])
    }
    # Garments are separate PBD cloth entities; same frozen-pose source.
    fluid_poses.update(
        {
            str(g["inst_name"]): (
                np.asarray(g["default_pos"], dtype=float),
                np.asarray(g["default_ori"], dtype=float),
            )
            for g in (meta.get("garments") or [])
        }
    )

    def _free_pose(label: str, body: str) -> tuple[np.ndarray, np.ndarray]:
        if label in fluid_poses:
            return fluid_poses[label]
        try:
            pos = [qpos[names.index(f"{label}.pos.{a}")] for a in "xyz"]
            quat = [qpos[names.index(f"{label}.quat.{a}")] for a in "wxyz"]
            return np.asarray(pos, dtype=float), np.asarray(quat, dtype=float)
        except ValueError:
            if body in static_poses:
                return static_poses[body]
            raise AssertionError(
                f"{config_path.name}: {label} 既非自由体也非静态体"
            ) from None

    def pose_fn(inst_name: str) -> tuple[np.ndarray, np.ndarray]:
        body = (spec.get("objects") or {})[inst_name]["body"]
        return _free_pose(inst_name, body)

    def joint_pos_fn(qpos_index: int) -> float:
        return float(qpos[int(qpos_index)])

    # Articulation child links: world poses via offline FK at rest qpos (the
    # MJCF XML stores nested bodies in the parent frame, not world).
    from cloud_robotics_sim.runtime.robodojo_judge.shim import (
        articulation_link_poses,
    )

    fk_poses: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for label, entry in (spec.get("objects") or {}).items():
        if entry.get("type") != "articulation":
            continue
        fk_poses.update(
            articulation_link_poses(
                pose_fn(label),
                entry["root_part"],
                entry["joints"],
                root_body=entry["body"],
            )
        )

    def link_pose_fn(body: str) -> tuple[np.ndarray, np.ndarray]:
        if body in fk_poses:
            return fk_poses[body]
        return static_poses[body]

    return pose_fn, qpos, joint_pos_fn, link_pose_fn


def test_frozen_state_judge_verdict_false() -> None:
    """Phase 2a: the real check plan must NOT hold at the frozen start.

    Builds each task's serialized judge over the frozen pack state (offline —
    no engine) and evaluates one action boundary: the verdict must be False,
    i.e. a nop policy cannot score. Robot endposes are constant here (the
    frozen state IS the episode origin, so back-to-origin predicates hold
    exactly as they do at upstream episode start).
    """
    import yaml

    from cloud_robotics_sim.runtime.robodojo_judge import (
        SUPPORT_ARM_NAME,
        SUPPORT_ARM_ORIGIN_POSE,
        RobodojoJudge,
        ShimLayoutManager,
        ShimRobot,
        ShimRobotManager,
        virtual_support_arm,
    )

    configs = _suite_configs()
    assert configs, f"{SUITE}: no compiled configs"
    failures = []
    for path in configs:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        spec = ((data.get("task") or {}).get("robodojo") or {}).get("judge")
        assert spec, f"{path.name}: robodojo.judge block missing"
        pose_fn, qpos, joint_pos_fn, link_pose_fn = _frozen_pose_provider(path, spec)
        shim_objects = {
            label: {
                "inst_name": entry["inst_name"],
                "type": entry["type"],
                "metadata": entry.get("metadata") or {},
                "record": {"inst_name": entry["inst_name"], "label": label},
                **(
                    {"joints": entry["joints"], "links": entry["links"]}
                    if entry["type"] == "articulation"
                    else {}
                ),
            }
            for label, entry in (spec.get("objects") or {}).items()
        }
        arms = (spec.get("robot") or {}).get("arms") or []
        robots = [
            ShimRobot(a["arm_name"], a["ee_link"], a["gripper_scale"]) for a in arms
        ]
        robots.append(virtual_support_arm())
        gripper_idx = {a["arm_name"]: a["gripper_qpos_indices"] for a in arms}
        manager = ShimRobotManager(
            robots,
            lambda arm: (
                SUPPORT_ARM_ORIGIN_POSE.copy()
                if arm == SUPPORT_ARM_NAME
                else np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
            ),
            lambda arm: (
                np.zeros(2)
                if arm == SUPPORT_ARM_NAME
                else qpos[np.asarray(gripper_idx[arm], dtype=int)]
            ),
        )
        judge = RobodojoJudge(
            spec,
            ShimLayoutManager(
                shim_objects,
                pose_fn,
                joint_pos_fn=joint_pos_fn,
                link_pose_fn=link_pose_fn,
                particle_fn=_frozen_particles(shim_objects, pose_fn),
                garment_mesh_fn=_frozen_garment_mesh(path, shim_objects, pose_fn),
            ),
            manager,
        )
        judge.start_episode()
        if judge.step() is not False:
            failures.append(path.name)
    assert not failures, (
        f"{len(failures)} RoboDojo task(s) satisfy the bridged judge at the "
        f"frozen start (nop would score): {failures}"
    )
