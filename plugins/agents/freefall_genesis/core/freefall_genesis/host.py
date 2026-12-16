"""Episode host：任务文本 + provider + 观测/执行端 → 一次评测 episode。

同时提供 ``objects_from_names``：从场景实体名快速构建安全门 manifest
（容器表面按名字提示词粗标，正式任务应显式指定）。
"""

from __future__ import annotations

from pathlib import Path

from .actuate import DryRunSink
from .gate import ObjectInfo, SafetyGate
from .loop import BrainConfig, BrainLoop, CommandSink, FrameSource, RunResult

_RECEPTACLE_HINTS = ("table", "shelf", "cabinet", "sink", "counter", "bed", "desk", "rack", "bin")


def objects_from_names(
    names: list[str],
    receptacles: set[str] | None = None,
    tags: dict[str, frozenset[str]] | None = None,
) -> dict[str, ObjectInfo]:
    """名字列表 → SafetyGate manifest。名字含容器提示词的标 receptacle。"""
    rec = receptacles or set()
    tags = tags or {}
    out: dict[str, ObjectInfo] = {}
    for name in names:
        is_rec = name in rec or any(h in name.lower() for h in _RECEPTACLE_HINTS)
        out[name] = ObjectInfo(name=name, receptacle=is_rec, tags=tags.get(name, frozenset()))
    return out


class EpisodeHost:
    """把 BrainLoop、观测端、执行端和遥测目录固定成一个可复用 harness。"""

    def __init__(
        self,
        frames: FrameSource,
        sink: CommandSink | None = None,
        gate: SafetyGate | None = None,
        config: BrainConfig | None = None,
        runs_dir: str | Path | None = None,
    ) -> None:
        self.frames = frames
        self.sink = sink or DryRunSink()
        self.gate = gate or SafetyGate()
        self.loop = BrainLoop(gate=self.gate, config=config)
        self.runs_dir = runs_dir

    async def episode(self, task: str, provider) -> RunResult:
        return await self.loop.run(task, provider, self.frames, self.sink, runs_dir=self.runs_dir)
