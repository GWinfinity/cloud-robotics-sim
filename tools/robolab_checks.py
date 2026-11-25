#!/usr/bin/env python3
"""Extract RoboLab success termination terms into serialized judge specs.

Parses the mirrored upstream task classes
(``.efe_stage/robolab-git/robolab/tasks/benchmark/*.py``) and lifts each
``success = DoneTerm(func=<conditional>, params={...})`` declaration into a
JSON spec (``data/efe/compile/robolab.checks.json``) keyed by the task CLASS
name (``instance.json robolab_task``) that the resolver embeds in each
compiled task's ``robolab.judge`` block and the runtime
:class:`~cloud_robotics_sim.runtime.robolab_judge.RobolabJudge` evaluates.

Only literal params are supported (every benchmark task qualifies — the
extractor fails loudly on anything else rather than guessing). Benchmark
files mix ``X_task.py``/``X.py`` naming, so matching is by the class defined
in the file, never by file name.

Usage::

    uv run python tools/robolab_checks.py
"""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
BENCHMARK_DIR = ROOT / ".efe_stage/robolab-git/robolab/tasks/benchmark"
UPSTREAM_TASKS = ROOT / "data/efe/upstream/tasks/robolab"
OUT = ROOT / "data/efe/compile/robolab.checks.json"

#: Conditionals the runtime judge implements (robolab_judge.predicates).
SUPPORTED_FUNCS = {
    "object_grabbed",
    "object_dropped",
    "object_above",
    "object_picked_up",
    "object_in_container",
    "object_on_top",
    "object_on_center",
    "object_left_of",
    "object_right_of",
    "object_in_front_of",
    "object_behind",
    "object_inside",
    "object_outside_of",
    "object_upright",
    "object_outside_of_and_on_surface",
    "stacked",
    "objects_placed_in_container_in_order",
}


class ExtractionError(RuntimeError):
    """A task's success term cannot be serialized faithfully."""


def _func_name(node: ast.expr) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    raise ExtractionError(f"unsupported func expression: {ast.dump(node)}")


def _literal(node: ast.expr, task: str) -> Any:
    try:
        return ast.literal_eval(node)
    except (ValueError, SyntaxError) as exc:
        raise ExtractionError(
            f"{task}: non-literal param {ast.dump(node)[:80]}"
        ) from exc


def _success_spec(node: ast.Assign, task: str) -> dict[str, Any]:
    call = node.value
    if not isinstance(call, ast.Call):
        raise ExtractionError(f"{task}: success is not a DoneTerm call")
    keywords = {kw.arg: kw.value for kw in call.keywords if kw.arg}
    if "func" not in keywords:
        raise ExtractionError(f"{task}: success DoneTerm has no func")
    func = _func_name(keywords["func"])
    params_node = keywords.get("params")
    params: dict[str, Any] = {}
    if params_node is not None:
        if not isinstance(params_node, ast.Dict):
            raise ExtractionError(f"{task}: params is not a dict literal")
        for key, value in zip(params_node.keys, params_node.values):
            if not isinstance(key, ast.Constant):
                raise ExtractionError(f"{task}: non-literal param key")
            params[str(key.value)] = _literal(value, task)
    if func not in SUPPORTED_FUNCS:
        raise ExtractionError(f"{task}: unsupported conditional {func!r}")
    return {"version": 1, "func": func, "params": params}


def extract_file(path: Path) -> dict[str, dict[str, Any]]:
    """Extract ``{task_class_name: spec}`` for every task class in one file.

    The ``success`` term lives on a ``*Terminations`` config class; the task
    class references it via ``terminations = <Name>``. Both indirections are
    resolved so the spec is keyed by the task class (``instance.json
    robolab_task``).
    """
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    termination_specs: dict[str, dict[str, Any]] = {}
    task_terminations: dict[str, str] = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.ClassDef):
            continue
        for stmt in node.body:
            if not isinstance(stmt, ast.Assign):
                continue
            names = [t.id for t in stmt.targets if isinstance(t, ast.Name)]
            if "success" in names:
                termination_specs[node.name] = _success_spec(
                    stmt, f"{path.name}:{node.name}"
                )
            if "terminations" in names and isinstance(stmt.value, ast.Name):
                task_terminations[node.name] = stmt.value.id
    specs: dict[str, dict[str, Any]] = {}
    for task_cls, term_cls in task_terminations.items():
        spec = termination_specs.get(term_cls)
        if spec is not None:
            specs[task_cls] = spec
    return specs


def _efe_class_names() -> set[str]:
    """The task class names mirrored into the EFE suite (the coverage set)."""
    names: set[str] = set()
    for path in UPSTREAM_TASKS.glob("*/environment/sim/instance.json"):
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("robolab_task"):
            names.add(str(data["robolab_task"]))
    return names


def main() -> int:
    """Extract all EFE task success terms into the checks JSON."""
    efe_classes = _efe_class_names()
    specs: dict[str, Any] = {}
    failures: list[str] = []
    for path in sorted(BENCHMARK_DIR.glob("*.py")):
        if path.name.startswith("__"):
            continue
        try:
            file_specs = extract_file(path)
        except ExtractionError as exc:
            # Unsupported content only fails the build when an EFE task
            # needs it; other benchmark tasks are out of scope.
            if any(cls in efe_classes for cls in _class_names(path)):
                failures.append(str(exc))
            continue
        for cls, spec in file_specs.items():
            if cls in efe_classes:
                specs[cls] = spec
    missing = sorted(efe_classes - set(specs))
    for name in missing:
        failures.append(f"{name}: EFE 任务无 success spec（提取失败或任务类缺失）")
    if failures:
        for failure in failures:
            print(f"[FAIL] {failure}", file=sys.stderr)
        return 1
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(
        json.dumps(specs, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        f"[checks] {len(specs)} EFE task success terms -> {OUT.relative_to(ROOT)} "
        f"(覆盖 {len(efe_classes)} 个 EFE 类)"
    )
    return 0


def _class_names(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    return [n.name for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]


if __name__ == "__main__":
    raise SystemExit(main())
