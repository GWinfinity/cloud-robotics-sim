"""World-export adapter contract.

World probes are optional and must be explicitly executed.  Planning is always
safe: it returns the exact command that would run in the pinned probe venv.
"""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from ...suites import SuiteSpec


@dataclass(frozen=True)
class WorldExportRequest:
    suite: str
    spec: SuiteSpec
    repo_root: Path
    tasks: tuple[str, ...] = ()
    python: Path | None = None
    execute: bool = False
    force: bool = False


@dataclass(frozen=True)
class WorldCommand:
    argv: tuple[str, ...]
    cwd: Path
    strategy: str


class WorldExporter:
    """Base class for the four world-construction strategies."""

    strategy = "unknown"

    def plan(self, request: WorldExportRequest) -> list[WorldCommand]:
        script = request.repo_root / "tools" / f"{request.spec.world_exporter}.py"
        if not script.is_file():
            raise FileNotFoundError(f"world exporter script not found: {script}")
        python = request.python or Path(sys.executable)
        base = [str(python), str(script), *self._suite_args(request)]
        tasks = request.tasks or tuple(
            sorted(path.stem for path in (request.repo_root / "configs/tasks/efe" / request.suite).glob("*.yaml"))
        )
        if not tasks:
            return [WorldCommand(tuple([*base, "--all"]), request.repo_root, self.strategy)]
        commands: list[WorldCommand] = []
        for task in tasks:
            commands.append(
                WorldCommand(tuple([*base, *self._task_args(request, task)]), request.repo_root, self.strategy)
            )
        return commands

    def _suite_args(self, request: WorldExportRequest) -> list[str]:
        return []

    def _task_args(self, request: WorldExportRequest, task: str) -> list[str]:
        return ["--task", task]

    def export(self, request: WorldExportRequest) -> list[WorldCommand]:
        commands = self.plan(request)
        for command in commands:
            print(" ".join(command.argv))
            if request.execute:
                subprocess.run(command.argv, cwd=command.cwd, check=True)
        return commands


def run_commands(commands: Sequence[WorldCommand], *, execute: bool = False) -> None:
    for command in commands:
        print(" ".join(command.argv))
        if execute:
            subprocess.run(command.argv, cwd=command.cwd, check=True)
