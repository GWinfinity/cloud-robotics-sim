#!/usr/bin/env python3
"""EFE 迁移任务度量衡（census）：已迁移任务的统一台账与 conform 门。

统一度量衡 = 每个迁移任务用同一组单位登记：身份（suite/task）、世界包形态、
机器人接入、判据机制、套件块、仿真晶格、门覆盖。本工具从实际产物
（``data/suites/efe_*.yaml`` + ``configs/tasks/efe/``）生成
``data/efe/census.json``（生成物，入库），不写任何手工数字。

``--check`` 校验（任一失败 exit 1）：

1. 每个配置的 ``success`` 块能被 ``create_success_condition`` 构建
   （含统一的 ``<suite>_verdict`` 模式分发）；
2. 世界包与 task_relevant 资产引用全部存在于磁盘；
3. ``configs/tasks/efe/<suite>/`` 与 ``data/suites/efe_<suite>.yaml``
   双向一致（无孤立配置、无缺失引用）；
4. ``docs/efe/suite-matrix.md`` 的「编译/上游」数字与实测一致；
5. 套件任务数总和 == 磁盘配置数 == census 登记数。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SUITES_OUT = ROOT / "data" / "suites"
CONFIGS_EFE = ROOT / "configs" / "tasks" / "efe"
SUITE_META = ROOT / "data" / "efe" / "suites"
MATRIX = ROOT / "docs" / "efe" / "suite-matrix.md"
OUT = ROOT / "data" / "efe" / "census.json"

WORLD_KEYS = ("mjcf_path", "qpos_path", "qvel_path", "meta_path")
TASK_BASE_KEYS = {
    "name",
    "type",
    "robot",
    "scene",
    "max_episode_steps",
    "world",
    "event",
}


def _load_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def _world_shape(world: dict) -> str:
    if not world:
        return "primitives"
    have = tuple(k for k in WORLD_KEYS if world.get(k))
    return {
        ("mjcf_path", "qpos_path", "qvel_path", "meta_path"): "frozen_full",
        ("mjcf_path", "meta_path"): "frozen_xml",
        ("mjcf_path", "qpos_path", "meta_path"): "frozen_novel",
    }.get(have, "other:" + "+".join(have))


def _display_names() -> dict[str, str]:
    """Suite key -> 显示名（data/efe/suites/<key>.yaml 的 name 字段）。"""
    out = {}
    for f in SUITE_META.glob("*.yaml"):
        name = (_load_yaml(f).get("name") or "").strip()
        if name:
            out[f.stem] = name
    return out


def build_census() -> dict:
    """Scan every compiled suite and return the census mapping."""
    sys.path.insert(0, str(ROOT / "src"))
    from cloud_robotics_sim.core.success import create_success_condition

    suites: dict[str, dict] = {}
    world_refs: set[str] = set()
    errors: list[str] = []
    task_types: dict[str, int] = {}
    mechanisms: dict[str, int] = {}
    shapes: dict[str, int] = {}
    robots: dict[str, int] = {}

    for suite_yaml in sorted(SUITES_OUT.glob("efe_*.yaml")):
        key = suite_yaml.stem.removeprefix("efe_")
        data = _load_yaml(suite_yaml)
        refs = [
            _load_yaml((suite_yaml.parent / rel).resolve())
            for rel in data.get("tasks") or []
        ]
        # 双向一致：磁盘配置 vs 套件引用
        on_disk = (
            {p.stem for p in (CONFIGS_EFE / key).glob("*.yaml")}
            if (CONFIGS_EFE / key).is_dir()
            else set()
        )
        referenced = {Path(rel).stem for rel in data.get("tasks") or []}
        for orphan in sorted(on_disk - referenced):
            errors.append(f"{key}: 孤立配置（未被套件引用）: {orphan}")
        for missing in sorted(referenced - on_disk):
            errors.append(f"{key}: 套件引用但配置缺失: {missing}")

        types: set[str] = set()
        suite_shapes: dict[str, int] = {}
        suite_robots: set[str] = set()
        blocks: set[str] = set()
        n_verdict = n_dsl = 0
        for cfg, rel in zip(refs, data.get("tasks") or []):
            t = cfg.get("task") or {}
            name = t.get("name") or Path(rel).stem
            ttype = t.get("type")
            types.add(ttype)
            task_types[ttype] = task_types.get(ttype, 0) + 1
            robot = t.get("robot")
            if robot:
                suite_robots.add(robot)
                robots[robot] = robots.get(robot, 0) + 1
            # success 可构建性（含 <suite>_verdict 模式）
            success = cfg.get("success")
            try:
                create_success_condition(success)
            except Exception as exc:  # noqa: BLE001 - 汇总所有配置的构建失败
                errors.append(f"{key}/{name}: success 构建失败: {exc}")
            stype = (success or {}).get("type", "")
            mech = "verdict" if str(stype).endswith("_verdict") else "dsl"
            mechanisms[mech] = mechanisms.get(mech, 0) + 1
            n_verdict += mech == "verdict"
            n_dsl += mech == "dsl"
            # 世界包形态 + 引用存在性
            world = t.get("world") or {}
            shape = _world_shape(world)
            suite_shapes[shape] = suite_shapes.get(shape, 0) + 1
            shapes[shape] = shapes.get(shape, 0) + 1
            for k in WORLD_KEYS:
                if world.get(k):
                    world_refs.add(world[k])
            for asset in (cfg.get("assets") or {}).get("task_relevant") or []:
                if asset.get("mjcf_path"):
                    world_refs.add(asset["mjcf_path"])
            blocks |= {k for k in t if k not in TASK_BASE_KEYS}
        for ref in sorted(world_refs):
            if not (ROOT / ref).is_file():
                errors.append(f"引用文件缺失: {ref}")
        tests = sorted(
            p.stem for p in (ROOT / "tests" / "efe").glob(f"test_{key}_*.py")
        )
        suites[key] = {
            "tasks": len(refs),
            "task_types": sorted(types),
            "judge_mechanism": {"verdict": n_verdict, "dsl": n_dsl},
            "world_shapes": suite_shapes,
            "robots": sorted(suite_robots),
            "suite_blocks": sorted(blocks),
            "tests": tests,
        }

    census = {
        "generated_by": "tools/efe_census.py（生成物，勿手改；--check 为门禁）",
        "totals": {
            "suites": len(suites),
            "tasks": sum(s["tasks"] for s in suites.values()),
            "world_refs": len(world_refs),
        },
        "measures": {
            "task_types": dict(sorted(task_types.items())),
            "judge_mechanism": mechanisms,
            "world_shapes": shapes,
            "robots": dict(sorted(robots.items())),
        },
        "suites": suites,
    }
    return {"census": census, "errors": errors}


def _matrix_numbers() -> dict[str, tuple[int, int]]:
    """suite-matrix.md 的「编译/上游」列：显示名 -> (compiled, upstream)。"""
    out: dict[str, tuple[int, int]] = {}
    for line in MATRIX.read_text(encoding="utf-8").splitlines():
        m = re.match(
            r"\|([^|]+)\|[^|]*\|[^|]*\|[^|]*\|[^|]*\|[^|]*\|\s*(\d+)/(\d+)\s*\|", line
        )
        if m:
            out[m.group(1).strip()] = (int(m.group(2)), int(m.group(3)))
    return out


def check(census: dict, errors: list[str]) -> list[str]:
    """Run the conformance gates against a freshly built census."""
    # 4. suite-matrix 数字对账
    names = _display_names()
    matrix = _matrix_numbers()
    for key, s in census["suites"].items():
        display = names.get(key, key)
        upstream = (_load_yaml(SUITE_META / f"{key}.yaml").get("efe") or {}).get(
            "tasks"
        )
        row = matrix.get(display)
        if row is None:
            errors.append(f"suite-matrix 缺行: {display} ({key})")
            continue
        if row[0] != s["tasks"]:
            errors.append(
                f"suite-matrix {display}: 编译数 {row[0]} != 实测 {s['tasks']}"
            )
        if upstream is not None and row[1] != int(upstream):
            errors.append(f"suite-matrix {display}: 上游数 {row[1]} != 登记 {upstream}")
    # 5. 总数一致
    on_disk = len(list(CONFIGS_EFE.glob("*/*.yaml")))
    if census["totals"]["tasks"] != on_disk:
        errors.append(
            f"套件引用任务数 {census['totals']['tasks']} != 磁盘配置数 {on_disk}"
        )
    return errors


def main() -> int:
    """CLI entry point; ``--check`` is the conformance gate."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true", help="校验一致性，不写文件")
    args = ap.parse_args()
    built = build_census()
    census, errors = built["census"], built["errors"]
    if args.check:
        errors = check(census, errors)
        current = OUT.read_text(encoding="utf-8") if OUT.is_file() else ""
        rendered = (
            json.dumps(census, ensure_ascii=False, indent=1, sort_keys=True) + "\n"
        )
        if current != rendered:
            errors.append("census.json 过期——重跑 tools/efe_census.py")
        for e in errors:
            print(f"ERROR {e}")
        print(
            f"census --check | suites={census['totals']['suites']} tasks={census['totals']['tasks']} errors={len(errors)}"
        )
        return 1 if errors else 0
    OUT.write_text(
        json.dumps(census, ensure_ascii=False, indent=1, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    for e in errors:
        print(f"ERROR {e}")
    print(
        f"census -> {OUT} | suites={census['totals']['suites']} tasks={census['totals']['tasks']} refs={census['totals']['world_refs']}"
    )
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
