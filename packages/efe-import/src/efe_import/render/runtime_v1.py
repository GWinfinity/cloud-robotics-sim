"""Render the consumer repository's schema-v1 task and suite YAML.

This module is intentionally pure with respect to the consumer checkout: it
receives the KB records and output roots, renders strings, and either writes
or diffs them.  The historical header strings are part of the byte contract
and must not be changed while the golden baseline is in force.
"""

from __future__ import annotations

import difflib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

EFAIL = "EFE 迁移编译物（{suite}）；由 tools/compile_efe_suite.py 生成，--check 门禁。"

TASK_BLOCK_ORDER = (
    "world",
    "appliances",
    "timers",
    "abc",
    "dtb",
    "djx",
    "pg",
    "hb",
    "rw",
    "ra",
    "ese",
    "olympics",
    "dexhand",
    "match",
    "kinder",
    "pandadyn",
    "yamlab",
    "robodojo",
    "robolab",
    "ambench",
    "maniguard",
    "labutopia",
    "embodiedswe",
)


def render_task_yaml(suite: str, name: str, record: dict[str, Any]) -> str:
    """Render one schema v1 task YAML with an EFE provenance header."""
    lines = [
        f"# {EFAIL.format(suite=suite)}",
        f"# family: {record.get('family', '?')} | goal: {record.get('goal', '?')}",
        f"# fidelity: {record.get('efe', {}).get('fidelity', 'spec')}"
        + (f" | notes: {record['efe']['notes']}" if record.get("efe", {}).get("notes") else ""),
        "version: 1",
        "",
        "task:",
        f"  name: {name}",
        f"  type: {record.get('task_type', 'efe_static')}",
        f"  robot: {record['robot']}",
        f"  scene: {record['scene']}",
        f"  max_episode_steps: {record.get('max_episode_steps', 500)}",
    ]
    event = record.get("event")
    if event:
        lines.append("  event:")
        lines.extend("    " + line for line in yaml.safe_dump(event, sort_keys=False).splitlines())
    for block in TASK_BLOCK_ORDER:
        value = record.get(block)
        if value:
            lines.append(f"  {block}:")
            lines.extend("    " + line for line in yaml.safe_dump(value, sort_keys=False).splitlines())
    lines.append("")
    robot_kwargs = record.get("robot_kwargs") or {}
    if robot_kwargs:
        lines.append("robot:")
        lines.extend("  " + line for line in yaml.safe_dump(robot_kwargs, sort_keys=False).splitlines())
        lines.append("")
    init_distribution = record.get("init_distribution") or {}
    if init_distribution:
        lines.append("init_distribution:")
        lines.extend("  " + line for line in yaml.safe_dump(init_distribution, sort_keys=False).splitlines())
        lines.append("")
    assets = record.get("assets_task_relevant") or []
    if assets:
        lines.append("assets:")
        lines.append("  task_relevant:")
        for asset in assets:
            lines.extend("  " + line for line in yaml.safe_dump([asset], sort_keys=False).splitlines())
        lines.append("")
    success = record.get("success")
    if success:
        lines.append("success:")
        lines.extend("  " + line for line in yaml.safe_dump(success, sort_keys=False).splitlines())
        lines.append("")
    lines.append("evaluation:")
    lines.append("  seeds: [0]")
    lines.append("  episodes_per_seed: 1")
    lines.append("")
    lines.append("simulation:")
    lines.append("  headless: true")
    lines.append("  device: cpu")
    for key, value in (record.get("simulation_overrides") or {}).items():
        lines.append(f"  {key}: {value}")
    lines.append("")
    return "\n".join(lines)


def render_suite_yaml(suite: str, task_names: list[str]) -> str:
    """Render the suite aggregate YAML listing every task config."""
    rel = f"../../configs/tasks/efe/{suite}"
    lines = [
        f"# EFE {suite} 套件汇总（编译物）；由 tools/compile_efe_suite.py 生成。",
        "version: 1",
        f"name: efe-{suite}",
        "tasks:",
    ]
    lines.extend(f"  - {rel}/{name}.yaml" for name in task_names)
    lines.append("")
    return "\n".join(lines)


def build_suite_outputs(
    suite: str,
    records: Mapping[str, Mapping[str, Any]],
    *,
    configs_root: Path,
    suites_root: Path,
) -> dict[Path, str]:
    """Render one suite's complete output set without touching the KB loader."""
    names = sorted(records)
    out_dir = configs_root / suite
    outputs: dict[Path, str] = {}
    for name in names:
        outputs[out_dir / f"{name}.yaml"] = render_task_yaml(suite, name, dict(records[name]))
    outputs[suites_root / f"efe_{suite}.yaml"] = render_suite_yaml(suite, names)
    return outputs


def write_outputs(outputs: dict[Path, str]) -> None:
    """Write every rendered file to disk (UTF-8, parents created)."""
    for path, content in outputs.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")


def check_outputs(outputs: dict[Path, str]) -> list[str]:
    """Diff rendered content against what is on disk."""
    errors: list[str] = []
    for path, content in outputs.items():
        if not path.is_file():
            errors.append(f"missing compiled file: {path}")
            continue
        on_disk = path.read_text(encoding="utf-8")
        if on_disk != content:
            diff = "\n".join(difflib.unified_diff(on_disk.splitlines(), content.splitlines(), lineterm="", n=1))
            errors.append(f"compiled file out of sync: {path}\n{diff[:2000]}")
    return errors
