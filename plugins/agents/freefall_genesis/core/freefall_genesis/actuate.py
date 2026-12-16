"""执行端协议实现。Phase 0 只有 DryRunSink；live sink 在 Phase 1 经
controllers/安全边界接入（动作语义在那时从"打印"变成"下发"）。
"""

from __future__ import annotations

from collections.abc import Callable

from .grammar import Command


class DryRunSink:
    """默认 sink：不驱动任何执行器，命令仅记录（可选回显）。"""

    def __init__(self, echo: Callable[[str], None] | None = None) -> None:
        self.commands: list[Command] = []
        self._echo = echo

    async def emit(self, cmd: Command) -> None:
        self.commands.append(cmd)
        if self._echo is not None:
            self._echo(f"[dry-run] {cmd}")
