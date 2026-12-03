#!/usr/bin/env python3
"""Extract AM-Bench task specs from the mirrored EFE instruction.md files.

Writes ``data/efe/compile/ambench.specs.md`` — the per-task ``## Scene`` /
``## Success`` / ``## Conventions`` sections verbatim, as the spec source
for the predicate transcription (same discipline as
``data/efe/compile/metaworldplus.specs.md``: never write thresholds from
memory — transcribe from this file).

The EFE task tree is a maintainer-local mirror (``.efe_stage/efe-git``);
this tool is manual/offline (never runs in CI).
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TASKS = ROOT / ".efe_stage" / "efe-git" / "tasks" / "ambench"
OUT = ROOT / "data" / "efe" / "compile" / "ambench.specs.md"

_SECTIONS = ("## Scene", "## Success", "## Conventions", "## Goal", "## Objects")


def _grab(text: str, heading: str, stops: tuple[str, ...]) -> str:
    idx = text.find(heading)
    if idx < 0:
        return ""
    rest = text[idx:]
    cut = len(rest)
    for stop in stops:
        j = rest.find(stop, len(heading))
        if 0 <= j < cut:
            cut = j
    return rest[:cut].strip()


def main() -> int:
    """Extract the per-task Scene/Success sections into the specs file."""
    if not TASKS.is_dir():
        print(f"EFE 镜像缺失：{TASKS}（先镜像上游任务目录）", file=sys.stderr)
        return 1
    stops = tuple(h for h in _SECTIONS)
    parts = [
        "# AM-Bench 判据/场景规格摘编（生成物）",
        "",
        "由 tools/ambench_specs.py 从 .efe_stage/efe-git/tasks/ambench 的 "
        "instruction.md 逐字摘编；判据转写以本文档为唯一事实源。",
        "",
    ]
    for task_dir in sorted(TASKS.iterdir()):
        if not task_dir.is_dir():
            continue
        instruction = task_dir / "instruction.md"
        if not instruction.is_file():
            continue
        text = instruction.read_text(encoding="utf-8")
        instance = task_dir / "environment" / "instance.json"
        if not instance.is_file():
            instance = task_dir / "environment" / "sim" / "instance.json"
        meta = ""
        if instance.is_file():
            import json

            data = json.loads(instance.read_text(encoding="utf-8"))
            meta = (
                f"env_id={data.get('env_id')} seed={data.get('seed')} "
                f"control_hz={data.get('control_hz')} "
                f"episode_length_s={data.get('episode_length_s')}"
            )
        parts.append(f"## {task_dir.name}")
        parts.append("")
        if meta:
            parts.append(f"> {meta}")
            parts.append("")
        title = text.splitlines()[0] if text.splitlines() else ""
        if title:
            parts.append(f"> {title.strip()}")
            parts.append("")
        for heading in _SECTIONS:
            body = _grab(text, heading, stops)
            if body:
                parts.append(body)
                parts.append("")
    OUT.write_text("\n".join(parts), encoding="utf-8")
    print(f"specs -> {OUT} ({len(parts)} blocks)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
