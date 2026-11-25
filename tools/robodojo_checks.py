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


def _objects_table(layout: dict) -> dict[str, dict]:
    """Label -> {inst_name/type/body/metadata/record} for Rigid + Geometry.

    Mirrors upstream ``load_saved_layout``: asset metadata.json overlaid with
    ``model_name``/``model_id`` from the layout entry; clutter entries carry
    no label and are skipped (task-irrelevant, unaddressable by predicates).
    """
    objects: dict[str, dict] = {}
    for section, type_name, body_prefix in (
        ("Rigid", "rigid", "obj_"),
        ("Geometry", "geometry", "static_"),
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
                objects[label] = {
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
    return objects


def _static_pose_fn(objects: dict[str, dict]):
    def _pose(inst_name: str):
        entry = objects.get(inst_name)
        if entry is None:
            raise RobodojoJudgeError(f"unknown instance {inst_name!r}")
        pos, quat = entry["pose"]
        import numpy as np

        return np.asarray(pos, dtype=float), np.asarray(quat, dtype=float)

    return _pose


def _robot_section(config_name: str) -> dict:
    """Gripper DOF indices from the exported world's qpos_names + X5 consts."""
    meta_path = WORLDS / f"{config_name}.meta.json"
    if not meta_path.is_file():
        raise RobodojoChecksError(
            f"世界包缺失：{meta_path.name}（先跑 tools/robodojo_worlds.py --all）"
        )
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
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
    return {"arms": arms}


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

    env = _static_env(objects)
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
    for kind in ("Articulation", "Garment", "Fluid", "Dynamic"):
        if layout.get(kind):
            raise RobodojoChecksError(f"{config_name}: 含 {kind} 布局——非 Phase 2a 范围")
    objects = _objects_table(layout)

    with _UpstreamImports():
        task_cls = _load_task_class(upstream_task)
        inst = task_cls(config=None, app=None)
        rm = inst.reward_manager
        static_env = _static_env(objects)
        rm.initialize(static_env)
        rm.reset()
        inst.run_reward()

    for name, lst in (
        ("final_check_list", rm.final_check_list),
        ("trigger_check_list", rm.trigger_check_list),
        ("trigger_query_list", rm.trigger_query_list),
        ("score_list", rm.score_list),
        ("final_score_list", rm.final_score_list),
    ):
        if lst and lst[0]:
            raise RobodojoChecksError(
                f"{config_name}: run_reward 注册了 {name}——序列化暂不支持"
            )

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
    spec = {
        "version": SPEC_VERSION,
        "task": upstream_task,
        "source": "RoboDojo-Benchmark/RoboDojo @ cb2a37d task/RoboDojo/tasks/"
        f"{upstream_task}.py run_reward()（逐字执行转写）",
        "layout_sha256": instance.get("layout_sha256"),
        "stages": stages,
        "queries": queries,
        "objects": {
            label: {
                "inst_name": entry["inst_name"],
                "type": entry["type"],
                "body": entry["body"],
                "metadata": entry["metadata"],
            }
            for label, entry in objects.items()
        },
        "robot": _robot_section(config_name),
    }
    _assert_frozen_nop(config_name, spec, objects)
    return spec


def _static_env(objects: dict[str, dict]):
    from cloud_robotics_sim.runtime.robodojo_judge.shim import (
        ShimEnv,
        virtual_support_arm,
    )

    layout_manager = ShimLayoutManager(objects, _static_pose_fn(objects))
    import numpy as np

    robots = [
        ShimRobot(f"{side}_arm", f"{side}_{X5_EE_LINK}", X5_GRIPPER_SCALE)
        for side in ARM_SIDES
    ]
    # Virtual origin-pinned demonstration arm (interact tasks reference it).
    robots.append(virtual_support_arm())
    robot_manager = ShimRobotManager(
        robots,
        lambda arm: np.zeros(7),  # endpose never evaluated at registration time
        lambda arm: np.zeros(2),
    )
    return ShimEnv(layout_manager, robot_manager)


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------


def _task_map() -> dict[str, str]:
    """config task name -> upstream task name (from the compiled suite)."""
    import yaml

    compile_yaml = ROOT / "data/efe/compile/robodojo.yaml"
    data = yaml.safe_load(compile_yaml.read_text(encoding="utf-8"))
    out = {}
    for name, entry in (data.get("tasks") or {}).items():
        robodojo = entry.get("robodojo") or {}
        task = robodojo.get("task")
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
