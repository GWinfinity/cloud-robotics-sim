#!/usr/bin/env python3
"""RoboDojo Phase 2a judge-spec generator (verdict bridge, compile time).

Executes each bridged task's upstream ``run_reward()`` **verbatim**
(``task/RoboDojo/tasks/<task>.py``, RoboDojo-Benchmark/RoboDojo @ cb2a37d,
MIT) against the frozen layout of its ``instance.json``, using the vendored
reward manager (``runtime/robodojo_judge``) behind import shims, then
serializes the registered check/query lists plus the per-label static data
the runtime judge needs (asset metadata with ``model_name``/``model_id``
injected exactly like upstream ``layout_manager.load_saved_layout``, body
names, gripper DOF indices, X5 ee/gripper constants from
``Assets/Robots/x5/robot_config.yml``).

Output: ``data/efe/compile/robodojo.checks.json`` (generated; the resolver
inlines each spec into the task config's ``robodojo.judge`` block, so the
runtime never needs the upstream repo).

The five instance-dependent tasks (arrange_largest_number[/_random],
solve_equation, imitate_sorting_sequence, play_xylophone, ...) resolve their
dynamic labels here because the frozen layout fixes every category index.
``imitate_sorting_sequence`` additionally needs the demonstration trajectory
pkl (it defines ``target_label``); mirror it first with::

    curl -L -o assets/robodojo/traj/Traj/RoboDojo/imitate_sorting_sequence/0/0.pkl \\
      https://hf-mirror.com/datasets/RoboDojo-Benchmark/RoboDojo/resolve/\\
35efbc7dedfdbeeb6e95fb749bd885d73d483e41/Assets/Traj/RoboDojo/\\
imitate_sorting_sequence/0/0.pkl

Usage: ``uv run python tools/robodojo_checks.py [--task NAME ...] [--check]``
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import pickle
import sys
import types
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cloud_robotics_sim.runtime.robodojo_judge import (  # noqa: E402
    SPEC_VERSION,
    RobodojoJudgeError,
    ShimLayoutManager,
    ShimRobot,
    ShimRobotManager,
    serialize_check_item,
)
from cloud_robotics_sim.runtime.robodojo_judge import (  # noqa: E402
    vendor_reward_manager as _vrm,
)
from cloud_robotics_sim.runtime.robodojo_judge import (  # noqa: E402
    vendor_transformer as _vt,
)

UPSTREAM_TASKS = ROOT / "data/efe/upstream/tasks/robodojo"
UPSTREAM_REPO = ROOT / ".efe_stage/robodojo-git"
OBJECTS = ROOT / "assets/robodojo/objects"
WORLDS = ROOT / "assets/robodojo/worlds"
TRAJ_ROOT = ROOT / "assets/robodojo/traj"
OUT_PATH = ROOT / "data/efe/compile/robodojo.checks.json"

#: X5 constants from Assets/Robots/x5/robot_config.yml (HF dataset pin
#: 35efbc7d): ee link ``link6``, gripper joints joint7/joint8 with mimic
#: 1:1, opening scale [-0.01, 0.044].
X5_EE_LINK = "link6"
X5_GRIPPER_JOINTS = ("joint7", "joint8")
X5_GRIPPER_SCALE = [-0.01, 0.044]
ARM_SIDES = ("left", "right")


class RobodojoChecksError(RuntimeError):
    """A task's judge spec cannot be generated (loud, per-task)."""


# ---------------------------------------------------------------------------
# upstream import shims
# ---------------------------------------------------------------------------


class _TaskEnvStub:
    """Stand-in for ``env.environment.task_env.TaskEnv`` (no Isaac stack).

    ``Common.__init__`` chains ``super().__init__(config, app)`` into this;
    only ``num_envs``/``eval_seed``/``get_env_seed``/``_set_env_seed`` are
    ever read by ``run_reward`` implementations. Seeds mirror upstream
    ``base_env``/``seeding.seed_everywhere`` for the RNGs registration-time
    code touches (``random``/``np.random``; torch is never used there).
    """

    def __init__(self, config: Any = None, app: Any = None, **kwargs: Any):
        self.num_envs = 1
        self.eval_seed = 0

    def get_env_seed(self, env_id: int) -> int:
        return 0

    def _set_env_seed(self, env_id: int) -> None:
        import random

        import numpy as np

        seed = self.get_env_seed(env_id)
        random.seed(seed)
        np.random.seed(seed)


def _module(name: str, **attrs: Any) -> types.ModuleType:
    mod = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(mod, key, value)
    return mod


class _UpstreamImports:
    """Map the upstream task files' imports onto vendored/stub modules."""

    def __enter__(self) -> "_UpstreamImports":
        env_pkg = _module("env")
        env_pkg.__path__ = []  # type: ignore[attr-defined]
        environment_pkg = _module("env.environment")
        environment_pkg.__path__ = []  # type: ignore[attr-defined]
        reward_pkg = _module("env.reward_manager")
        reward_pkg.__path__ = []  # type: ignore[attr-defined]
        utils_pkg = _module("utils")
        utils_pkg.__path__ = []  # type: ignore[attr-defined]

        task_env = _module("env.environment.task_env", TaskEnv=_TaskEnvStub)
        reward_mod = _module(
            "env.reward_manager.reward_manager", RewardManager=_vrm.RewardManager
        )
        global_configs = _module(
            "env.global_configs",
            ASSETS_PATH=str(TRAJ_ROOT),
            BENCHMARK="RoboDojo",
            ROOT_DIR=str(UPSTREAM_REPO),
        )
        transformer_mod = _module("utils.transformer")
        for name in dir(_vt):
            if not name.startswith("__"):
                setattr(transformer_mod, name, getattr(_vt, name))
        load_file = _module("utils.load_file", load_pkl=_load_pkl)

        self._mods = {
            "env": env_pkg,
            "env.environment": environment_pkg,
            "env.environment.task_env": task_env,
            "env.reward_manager": reward_pkg,
            "env.reward_manager.reward_manager": reward_mod,
            "env.global_configs": global_configs,
            "utils": utils_pkg,
            "utils.transformer": transformer_mod,
            "utils.load_file": load_file,
        }
        self._saved = {name: sys.modules.get(name) for name in self._mods}
        sys.modules.update(self._mods)
        return self

    def __exit__(self, *exc: Any) -> None:
        for name, old in self._saved.items():
            if old is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = old


def _load_pkl(file_path: str) -> Any:
    """``utils.load_file.load_pkl`` verbatim semantics."""
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"File {file_path} does not exist.")
    with path.open("rb") as f:
        return pickle.load(f)


# ---------------------------------------------------------------------------
# frozen layout -> static shim data
# ---------------------------------------------------------------------------


def _load_instance(task_name: str) -> dict:
    path = UPSTREAM_TASKS / f"{task_name}-standard" / "environment/sim/instance.json"
    if not path.is_file():
        raise RobodojoChecksError(f"instance.json 缺失：{path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _asset_metadata(kind: str, cat: str, idx: int) -> dict:
    path = OBJECTS / kind / cat / f"{idx:05d}" / "metadata.json"
    if not path.is_file():
        raise RobodojoChecksError(
            f"资产 metadata 缺失：{kind}/{cat}/{idx:05d}（先跑 tools/fetch_robodojo_assets.py）"
        )
    return json.loads(path.read_text(encoding="utf-8"))


def _slim_metadata(metadata: dict, cat: str, idx: int) -> dict:
    """Keep only the sections the vendored func_parser/shim ever read.

    ``model_name``/``model_id`` are injected exactly like upstream
    ``load_saved_layout``; bbox vertices feed ``get_instance_bbox_vertices``;
    ``{active,passive}.{functional,support}`` feed the functional/support
    point lookups. Everything else (physics/description/visual) is dead
    weight in a serialized spec.
    """
    slim: dict[str, Any] = {"model_name": cat, "model_id": idx}
    vertices = metadata.get("geometry", {}).get("oriented_bbox", {}).get("vertices")
    if vertices is not None:
        slim["geometry"] = {"oriented_bbox": {"vertices": vertices}}
    for section in ("active", "passive"):
        kept = {
            key: metadata[section][key]
            for key in ("functional", "support")
            if metadata.get(section, {}).get(key)
        }
        if kept:
            slim[section] = kept
    return slim


def _objects_table(layout: dict, articulations_meta: dict | None = None) -> dict[str, dict]:
    """Label -> {inst_name/type/body/metadata/record} for Rigid + Geometry.

    Mirrors upstream ``load_saved_layout``: asset metadata.json overlaid with
    ``model_name``/``model_id`` from the layout entry; clutter entries carry
    no label and are skipped (task-irrelevant, unaddressable by predicates).
    Dynamic entries (conveyor) are kinematic props — included so predicates
    could address them, though ``init_state`` never tracks them upstream.
    Articulation entries merge the world pack's joint/link tables (exported
    from the asset USD by ``tools/robodojo_worlds.py``).
    """
    articulations_meta = articulations_meta or {}
    objects: dict[str, dict] = {}
    for section, type_name, body_prefix in (
        ("Rigid", "rigid", "obj_"),
        ("Geometry", "geometry", "static_"),
        ("Dynamic", "dynamic", "static_"),
        ("Articulation", "articulation", "obj_"),
        ("Fluid", "fluid", ""),
        ("Garment", "garment", ""),
    ):
        for cat, entries in (layout.get(section) or {}).items():
            for obj in entries:
                if obj.get("type") == "cluttered":
                    continue
                label = obj.get("label") or cat
                if label in objects:
                    raise RobodojoChecksError(f"标签重复：{label}")
                idx = int(obj.get("category_idx", 0))
                metadata = _slim_metadata(_asset_metadata(section, cat, idx), cat, idx)
                entry = {
                    "inst_name": label,
                    "type": type_name,
                    "body": f"{body_prefix}{label}",
                    "metadata": metadata,
                    "record": {"inst_name": label, "label": label},
                    "pose": [
                        [float(v) for v in obj["default_pos"]],
                        [float(v) for v in obj["default_ori"]],
                    ],
                }
                if type_name == "articulation":
                    art = articulations_meta.get(label)
                    if art is None:
                        raise RobodojoChecksError(
                            f"{label}: 世界包 meta 缺 articulations 块"
                            "（先重跑 tools/robodojo_worlds.py）"
                        )
                    entry["body"] = art["root_body"]
                    entry["root_part"] = art["root_part"]
                    entry["joints"] = art["joints"]
                    entry["links"] = art["links"]
                objects[label] = entry
    return objects


def _world_meta(config_name: str) -> dict:
    meta_path = WORLDS / f"{config_name}.meta.json"
    if not meta_path.is_file():
        raise RobodojoChecksError(
            f"世界包缺失：{meta_path.name}（先跑 tools/robodojo_worlds.py --all）"
        )
    return json.loads(meta_path.read_text(encoding="utf-8"))


def _robot_section(config_name: str) -> dict:
    """Gripper DOF indices from the exported world's qpos_names + X5 consts.

    Interact tasks (imitate/make_kong/tic_tac_toe) additionally carry the
    baked Franka support arm (meta ``support_arm``): its ee link and finger
    DOF indices let the judge read the real demonstration arm instead of the
    virtual origin-pinned one.
    """
    meta = _world_meta(config_name)
    qpos_names = meta.get("qpos_names") or []
    arms = []
    for side in ARM_SIDES:
        gripper_idx = []
        for joint in X5_GRIPPER_JOINTS:
            name = f"{side}/{joint}"
            if name not in qpos_names:
                raise RobodojoChecksError(f"{config_name} 世界 qpos 缺 {name}")
            gripper_idx.append(qpos_names.index(name))
        arms.append(
            {
                "arm_name": f"{side}_arm",
                "ee_link": f"{side}_{X5_EE_LINK}",
                "gripper_qpos_indices": gripper_idx,
                "gripper_scale": list(X5_GRIPPER_SCALE),
            }
        )
    section: dict[str, Any] = {"arms": arms}
    support = meta.get("support_arm")
    if support:
        finger_idx = []
        for joint in support["gripper_joints"]:
            name = f"support/{joint}"
            if name not in qpos_names:
                raise RobodojoChecksError(f"{config_name} 世界 qpos 缺 {name}")
            finger_idx.append(qpos_names.index(name))
        arm_joint_idx = [
            qpos_names.index(f"support/panda_joint{i}") for i in range(1, 8)
        ]
        section["support_arm"] = {
            "arm_name": support["arm_name"],
            "ee_link": support["ee_link"],
            "gripper_qpos_indices": finger_idx,
            "gripper_scale": support["gripper_scale"],
            # All 9 DOFs (7 arm + 2 finger) in pkl joint order, for the
            # runtime demonstration replay's position control.
            "qpos_indices": arm_joint_idx + finger_idx,
        }
    return section


def _articulation_sections(config_name: str) -> dict[str, dict]:
    """Per-label joint tables with world-qpos indices (from the pack meta)."""
    meta = _world_meta(config_name)
    qpos_names = meta.get("qpos_names") or []
    out: dict[str, dict] = {}
    for label, art in (meta.get("articulations") or {}).items():
        joints = {}
        for name, joint in (art.get("joints") or {}).items():
            qpos_name = joint["qpos_name"]
            if qpos_name not in qpos_names:
                raise RobodojoChecksError(f"{config_name} 世界 qpos 缺 {qpos_name}")
            joints[name] = {
                "qpos_index": qpos_names.index(qpos_name),
                "type": joint["type"],
                "lower": joint["lower"],
                "upper": joint["upper"],
                "rest": joint["rest"],
                "parent": joint["parent"],
                "part": joint["part"],
                "body": joint["body"],
                "body_pos": joint["body_pos"],
                "body_quat": joint["body_quat"],
                "axis": joint["axis"],
            }
        out[label] = {
            "root_body": art["root_body"],
            "root_part": art["root_part"],
            "anchored": art["anchored"],
            "joints": joints,
            "links": art["links"],
        }
    return out


# ---------------------------------------------------------------------------
# run_reward execution
# ---------------------------------------------------------------------------


def _load_task_class(upstream_task: str):
    path = UPSTREAM_REPO / "task/RoboDojo/tasks" / f"{upstream_task}.py"
    if not path.is_file():
        raise RobodojoChecksError(f"上游任务文件缺失：{path}")
    spec = importlib.util.spec_from_file_location(f"robodojo_upstream.{upstream_task}", path)
    if spec is None or spec.loader is None:
        raise RobodojoChecksError(f"无法加载上游任务：{path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    candidates = [
        obj
        for obj in vars(module).values()
        if isinstance(obj, type) and issubclass(obj, _TaskEnvStub) and obj is not _TaskEnvStub
    ]
    if len(candidates) != 1:
        raise RobodojoChecksError(
            f"{upstream_task}: 期望 1 个 TaskEnv 子类，实得 {len(candidates)}"
        )
    return candidates[0]


def _assert_frozen_nop(config_name: str, spec: dict, objects: dict[str, dict]) -> None:
    """The frozen start state must NOT satisfy the freshly built judge.

    Round-trips the serialized spec through a fresh static shim (also
    validating the serialization) and evaluates one action boundary: a True
    verdict here means a nop policy would score — a generation-time defect
    (wrong frozen state or mis-transcribed checks), so fail loudly.
    """
    from cloud_robotics_sim.runtime.robodojo_judge import RobodojoJudge

    env = _static_env(objects, config_name)
    judge = RobodojoJudge(
        spec, env.scene_manager.layout_manager, env.robot_manager
    )
    judge.start_episode()
    if judge.step():
        raise RobodojoChecksError(
            f"{config_name}: 冻结初始态即通过判据（nop 会得分）——检查转写/冻结状态"
        )


def _generate_spec(config_name: str, upstream_task: str) -> dict:
    instance = _load_instance(config_name)
    layout = instance["layout"]
    objects = _objects_table(layout, _articulation_sections(config_name))

    with _UpstreamImports():
        task_cls = _load_task_class(upstream_task)
        inst = task_cls(config=None, app=None)
        rm = inst.reward_manager
        static_env = _static_env(objects, config_name)
        rm.initialize(static_env)
        rm.reset()
        inst.run_reward()

    for name, lst in (
        ("final_check_list", rm.final_check_list),
    ):
        if lst and lst[0]:
            raise RobodojoChecksError(
                f"{config_name}: run_reward 注册了 {name}——序列化暂不支持"
            )
    # score/final_score/trigger_score 是过程分（get_score），与 verdict 无关，
    # 不序列化（上游 get_reward 不读它们）。

    stages = [
        [serialize_check_item(item) for item in stage] for stage in rm.check_list[0]
    ]
    queries = [
        {
            "checks": [serialize_check_item(item) for item in checks],
            "aim": int(aim),
        }
        for checks, aim, _count in rm.query_list[0]
    ]
    trigger_checks = [
        {
            "condition": [serialize_check_item(item) for item in condition],
            "checks": [serialize_check_item(item) for item in checks],
            "mode": str(mode),
        }
        for condition, checks, mode, _pre in rm.trigger_check_list[0]
    ]
    trigger_queries = [
        {
            "condition": [serialize_check_item(item) for item in condition],
            "checks": [serialize_check_item(item) for item in checks],
            "mode": str(mode),
            "aim": int(aim),
        }
        for condition, checks, mode, _pre, aim, _count in rm.trigger_query_list[0]
    ]
    spec = {
        "version": SPEC_VERSION,
        "task": upstream_task,
        "source": "RoboDojo-Benchmark/RoboDojo @ cb2a37d task/RoboDojo/tasks/"
        f"{upstream_task}.py run_reward()（逐字执行转写）",
        "layout_sha256": instance.get("layout_sha256"),
        "stages": stages,
        "queries": queries,
        "trigger_checks": trigger_checks,
        "trigger_queries": trigger_queries,
        "objects": {
            label: {
                "inst_name": entry["inst_name"],
                "type": entry["type"],
                "body": entry["body"],
                "metadata": entry["metadata"],
                **(
                    {
                        "root_part": entry["root_part"],
                        "joints": entry["joints"],
                        "links": entry["links"],
                    }
                    if entry["type"] == "articulation"
                    else {}
                ),
            }
            for label, entry in objects.items()
        },
        "robot": _robot_section(config_name),
    }
    support = _support_section(upstream_task, inst)
    if support is not None:
        spec["support"] = support
    _assert_frozen_nop(config_name, spec, objects)
    return spec


def _support_section(upstream_task: str, inst: Any) -> dict | None:
    """Demonstration-replay block for the interact tasks.

    imitate/make_kong replay a FIXED recorded trajectory (the pkl the
    verbatim ``run_reward`` execution itself loaded — make_kong's push_idx
    comes from the seeded RNG in ``process_execution_order``); the runtime
    advances ``rate`` pkl entries per policy step (upstream
    ``collect_interval`` = 1/(0.004*25) = 10). play_tic_tac_toe's support arm
    is a REACTIVE opponent (it answers the policy's moves) — not an
    open-loop replay; left for the interact pipeline follow-up.
    """
    if upstream_task == "imitate_sorting_sequence":
        return {
            "traj": "Traj/RoboDojo/imitate_sorting_sequence/0/0.pkl",
            "rate": 10,
        }
    if upstream_task == "make_kong":
        push_idx = int(inst.push_idx[0])
        return {"traj": f"Traj/RoboDojo/make_kong/{push_idx}.pkl", "rate": 10}
    if upstream_task == "play_tic_tac_toe":
        return {"reactive": True, "rate": 10}
    return None


def _static_particles(objects: dict[str, dict]):
    """Frozen particle provider for the nop assert.

    Serves the fluid asset's bbox vertices as the local particle sample at
    the layout pose — enough for ``is_A_fluid_in_B`` to judge "still in the
    bottle" at the frozen state (the check is a residual/percentage test;
    any in-bottle sample fails it, keeping nop safe).
    """
    import numpy as np

    def _particles(inst_name: str):
        entry = objects.get(inst_name)
        if entry is None or entry["type"] != "fluid":
            raise RobodojoJudgeError(f"unknown fluid instance {inst_name!r}")
        vertices = (
            entry.get("metadata", {})
            .get("geometry", {})
            .get("oriented_bbox", {})
            .get("vertices")
        )
        if not vertices:
            raise RobodojoJudgeError(
                f"fluid {inst_name!r} metadata has no bbox vertices"
            )
        pos, quat = entry["pose"]
        return (
            np.asarray(vertices, dtype=float).reshape(-1, 3),
            np.asarray(pos, dtype=float),
            np.asarray(quat, dtype=float),
        )

    return _particles


def _static_garment_mesh(config_name: str, objects: dict[str, dict]):
    """Frozen garment mesh provider: the exported OBJ verts at the layout pose.

    The nop assert evaluates the garment predicates against the rest mesh
    (fold checks fail on the unfolded shirt, keeping nop safe); vertex order
    is the exported OBJ's, matching the metadata keypoint ids.
    """
    import numpy as np

    meta = _world_meta(config_name)
    obj_by_label = {str(g["inst_name"]): g["obj"] for g in (meta.get("garments") or [])}

    def _load_verts(path_rel: str) -> np.ndarray:
        verts = []
        with open(ROOT / path_rel, encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("v "):
                    verts.append([float(x) for x in line.split()[1:4]])
        return np.asarray(verts, dtype=float).reshape(-1, 3)

    cache: dict[str, np.ndarray] = {}

    def _mesh(inst_name: str):
        entry = objects.get(inst_name)
        if entry is None or entry["type"] != "garment":
            raise RobodojoJudgeError(f"unknown garment instance {inst_name!r}")
        obj_rel = obj_by_label.get(inst_name)
        if obj_rel is None:
            raise RobodojoJudgeError(
                f"garment {inst_name!r} missing from the world meta garments block"
            )
        if obj_rel not in cache:
            cache[obj_rel] = _load_verts(obj_rel)
        verts = cache[obj_rel]
        pos, quat = entry["pose"]
        w, x, y, z = (float(v) for v in quat)
        rot = np.array(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
            ]
        )
        transformed = verts @ rot.T + np.asarray(pos, dtype=float)
        return transformed, verts, np.asarray(pos, dtype=float), np.asarray(quat, dtype=float)

    return _mesh


def _static_env(objects: dict[str, dict], config_name: str = ""):
    from cloud_robotics_sim.runtime.robodojo_judge.shim import (
        ShimEnv,
        articulation_link_poses,
        virtual_support_arm,
    )

    import numpy as np

    def _pose(inst_name: str):
        entry = objects.get(inst_name)
        if entry is None:
            raise RobodojoJudgeError(f"unknown instance {inst_name!r}")
        pos, quat = entry["pose"]
        return np.asarray(pos, dtype=float), np.asarray(quat, dtype=float)

    # Articulation statics: joint positions at their exported rest values and
    # link poses from offline FK (the frozen-nop assert evaluates base_link
    # functional points against these).
    rest_by_qpos_index: dict[int, float] = {}
    fk_poses: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for entry in objects.values():
        if entry["type"] != "articulation":
            continue
        for joint in entry["joints"].values():
            rest_by_qpos_index[int(joint["qpos_index"])] = float(joint["rest"])
        fk_poses.update(
            articulation_link_poses(
                _pose(entry["inst_name"]),
                entry["root_part"],
                entry["joints"],
                root_body=entry["body"],
            )
        )

    layout_manager = ShimLayoutManager(
        objects,
        _pose,
        joint_pos_fn=lambda idx: rest_by_qpos_index[int(idx)],
        link_pose_fn=lambda body: fk_poses[body],
        particle_fn=_static_particles(objects),
        garment_mesh_fn=(
            _static_garment_mesh(config_name, objects) if config_name else None
        ),
    )
    robots = [
        ShimRobot(f"{side}_arm", f"{side}_{X5_EE_LINK}", X5_GRIPPER_SCALE)
        for side in ARM_SIDES
    ]
    # Virtual origin-pinned demonstration arm (interact tasks reference it).
    robots.append(virtual_support_arm())
    robot_manager = ShimRobotManager(
        robots,
        lambda arm: np.zeros(7),  # endpose never evaluated at registration time
        lambda arm: np.full(2, 0.044),  # frozen gripper = upstream init (open)
    )
    return ShimEnv(layout_manager, robot_manager)


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------


def _task_map() -> dict[str, str]:
    """config task name -> upstream task name (compiled suite + pending)."""
    import yaml

    compile_yaml = ROOT / "data/efe/compile/robodojo.yaml"
    data = yaml.safe_load(compile_yaml.read_text(encoding="utf-8"))
    out = {}
    for name, entry in (data.get("tasks") or {}).items():
        robodojo = entry.get("robodojo") or {}
        task = robodojo.get("task")
        if task:
            out[name] = task
    # Pending tasks (e.g. Phase 3 fluid/garment) are absent from the compiled
    # tasks table; read their upstream names from the mirrored instances.
    upstream = ROOT / "data/efe/upstream/tasks/robodojo"
    for path in sorted(upstream.glob("*-standard/environment/sim/instance.json")):
        name = path.parents[2].name.removesuffix("-standard")
        if name in out:
            continue
        task = json.loads(path.read_text(encoding="utf-8")).get("task")
        if task:
            out[name] = task
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", action="append", default=None, help="只生成指定任务")
    parser.add_argument(
        "--check",
        action="store_true",
        help="只校验现有 robodojo.checks.json 与重新生成结果一致",
    )
    args = parser.parse_args()

    tasks = _task_map()
    if args.task:
        unknown = sorted(set(args.task) - set(tasks))
        if unknown:
            raise RobodojoChecksError(f"未知任务：{unknown}")
        tasks = {k: v for k, v in tasks.items() if k in set(args.task)}

    specs: dict[str, Any] = {}
    failures: dict[str, str] = {}
    for config_name, upstream_task in sorted(tasks.items()):
        try:
            specs[config_name] = _generate_spec(config_name, upstream_task)
            n_stages = len(specs[config_name]["stages"])
            n_queries = len(specs[config_name]["queries"])
            print(f"[ok] {config_name}: {n_stages} 阶段 / {n_queries} 查询")
        except Exception as exc:  # noqa: BLE001 -- 逐任务汇总，不半路退出
            failures[config_name] = f"{type(exc).__name__}: {exc}"
            print(f"[FAIL] {config_name}: {failures[config_name]}")

    if args.check:
        existing = json.loads(OUT_PATH.read_text(encoding="utf-8"))
        if existing.get("specs") != specs:
            print("--check 失败：robodojo.checks.json 与重新生成结果不一致")
            return 1
        print("--check 通过")
        return 0 if not failures else 1

    if args.task and OUT_PATH.is_file():
        # --task 增量：合并进既有 specs（全量重跑不带 --task 即可重建）。
        existing = json.loads(OUT_PATH.read_text(encoding="utf-8"))
        merged = dict(existing.get("specs") or {})
        merged.update(specs)
        specs = {k: merged[k] for k in sorted(merged)}

    payload = {
        "suite": "robodojo",
        "generator": "tools/robodojo_checks.py",
        "source": "RoboDojo-Benchmark/RoboDojo @ cb2a37d (MIT)",
        "specs": specs,
        "failures": failures,
    }
    OUT_PATH.write_text(
        json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    print(f"写出 {OUT_PATH}（{len(specs)} 任务，{len(failures)} 失败）")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
