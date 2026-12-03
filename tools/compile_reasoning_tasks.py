"""Compile a reasoning-task suite (schema v2) into runnable v1 task configs.

Usage::

    python tools/compile_reasoning_tasks.py \
        --suite data/suites/reasoning_smoke.yaml \
        --out outputs/reasoning_smoke_v1

Every v2 task listed by the suite is validated (schema, family integrity,
metric-amortization invariant) and compiled via
``ReasoningTaskSpec.to_task_config_dict``; the resulting v1 YAMLs can be
executed with ``core.benchmark.run_benchmark`` like any other suite.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

from cloud_robotics_sim.core.config_loader import ConfigError
from cloud_robotics_sim.core.reasoning_task import (
    check_family_metric_invariant,
    family_tree,
    load_reasoning_task,
)


def compile_suite(suite_path: Path, out_dir: Path) -> list[Path]:
    """Validate + compile every task in a v2 suite; return written files."""
    if not suite_path.is_file():
        raise ConfigError(f"suite not found: {suite_path}")
    data = yaml.safe_load(suite_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("version") != 2:
        raise ConfigError(f"{suite_path}: reasoning suites must declare 'version: 2'")
    raw_tasks = data.get("tasks")
    if not isinstance(raw_tasks, list) or not raw_tasks:
        raise ConfigError(f"{suite_path}: 'tasks' must be a non-empty list")

    specs = {}
    for index, entry in enumerate(raw_tasks):
        if not isinstance(entry, str):
            raise ConfigError(f"{suite_path}: tasks[{index}] must be a path")
        path = Path(entry)
        if not path.is_absolute():
            path = (suite_path.parent / path).resolve()
        spec = load_reasoning_task(path)
        if spec.id in specs:
            raise ConfigError(f"duplicate task id {spec.id!r} in suite")
        specs[spec.id] = spec

    # Family integrity gates: every mutation needs an in-suite seed, and all
    # members of a family must share the seed's success block verbatim.
    family_tree(specs)
    check_family_metric_invariant(specs)

    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for task_id, spec in sorted(specs.items()):
        target = out_dir / f"{task_id}.yaml"
        payload = spec.to_task_config_dict()
        target.write_text(
            yaml.safe_dump(payload, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )
        written.append(target)
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--suite", required=True, type=Path, help="v2 suite YAML")
    parser.add_argument("--out", required=True, type=Path, help="output directory")
    args = parser.parse_args(argv)
    try:
        written = compile_suite(args.suite, args.out)
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"compiled {len(written)} task config(s) into {args.out}")
    for path in written:
        print(f"  {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
