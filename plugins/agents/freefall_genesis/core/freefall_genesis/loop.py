"""Brain 循环：planner 流 → 增量解析 → 安全门 → 执行端，freefall brain/loop 的机器人版。

关键性质（承袭 freefall）：
- 流式：模型写完一行，该行立即评估/执行，不等整段回复。
- dry-run 默认：执行端只记录不驱动；真实执行需显式给 live sink。
- 每个动作写一条遥测事件（观测/推理/调度时延），JSONL 落盘。
- deny 即终止 episode（安全优先）；多轮直到 done 或达到轮/命令上限。
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from .arm import ArmError
from .gate import Assessment, SafetyGate
from .grammar import Command, LineParser
from .vendor.clock import SessionClock
from .vendor.telemetry import Telemetry
from .vendor.types import Frame, Message

MAX_TURNS = 8
MAX_COMMANDS = 60

SYSTEM_PROMPT = """You operate a robot arm inside a physics simulation.

You receive a camera view of the scene and a list of operable objects.
Reply with ONE command per line. Available commands:
  pick <object>            grasp an object
  place <object> <target>  place object onto target (target must be a receptacle)
  move DX DY DZ            move the end effector by a delta in meters
  grip open|close          open or close the gripper
  inspect <object>         request a closer view of an object
  say "..."                tell the operator a short message
  note "..."               write a note for the log
  wait MS                  pause
  done "summary"           finish the episode

Rules:
- Small steps only: move deltas below 0.2 m; a single step above 0.5 m is refused.
- Only objects from the list may be touched; anything else is refused.
- Plain prose between commands is ignored.
"""


class FrameSource(Protocol):
    """观测端协议：返回 vendor Frame（JPEG、已变化门控）。"""

    def newest(self) -> Frame | None: ...

    def latest(self, n: int = 1) -> list[Frame]: ...


class CommandSink(Protocol):
    """执行端协议。dry_run sink 只记录；live sink 驱动仿真/机器人。"""

    async def emit(self, cmd: Command) -> None: ...


@dataclass
class StepRecord:
    command: Command
    assessment: Assessment
    executed: bool
    t: float


@dataclass
class RunResult:
    done: bool
    summary: str = ""
    steps: list[StepRecord] = field(default_factory=list)
    prose: list[str] = field(default_factory=list)
    turns: int = 0
    telemetry_path: str = ""
    error: str = ""


@dataclass
class BrainConfig:
    dry_run: bool = True
    max_turns: int = MAX_TURNS
    max_commands: int = MAX_COMMANDS
    max_frames_per_turn: int = 2


class BrainLoop:
    def __init__(
        self,
        gate: SafetyGate,
        config: BrainConfig | None = None,
        clock: SessionClock | None = None,
        telemetry: Telemetry | None = None,
    ) -> None:
        self.gate = gate
        self.config = config or BrainConfig()
        self.clock = clock or SessionClock()
        self.telemetry = telemetry
        self._pending_inspect: list[Frame] = []

    async def run(
        self,
        task: str,
        provider,
        frames: FrameSource,
        sink: CommandSink,
        runs_dir: str | Path | None = None,
    ) -> RunResult:
        parser = LineParser(objects={name: name for name in self.gate.objects})
        result = RunResult(done=False)
        if self.telemetry is None and runs_dir is not None:
            self.telemetry = Telemetry(runs_dir, self.clock)
        messages: list[Message] = [
            Message("system", SYSTEM_PROMPT),
            Message("user", self._task_message(task, frames)),
        ]
        emitted = 0
        for turn in range(self.config.max_turns):
            result.turns = turn + 1
            got_done = False
            async for delta in provider.stream(messages, images=self._images(frames)):
                for cmd in parser.feed(delta):
                    rec, stop = await self._process(cmd, frames, sink, emitted)
                    result.steps.append(rec)
                    emitted += 1
                    if stop == "done":
                        got_done = True
                        result.done = True
                        result.summary = str(cmd.args[0]) if cmd.args else ""
                    elif stop == "deny":
                        result.error = rec.assessment.reason
                    elif stop == "budget":
                        result.error = "command budget exhausted"
                    if stop:
                        break
                if got_done or result.error:
                    break
            if not got_done and not result.error:
                # 模型收尾常不带换行：流结束时吃掉缓冲区最后一行
                for cmd in parser.flush():
                    rec, stop = await self._process(cmd, frames, sink, emitted)
                    result.steps.append(rec)
                    emitted += 1
                    if stop == "done":
                        got_done = True
                        result.done = True
                        result.summary = str(cmd.args[0]) if cmd.args else ""
                    elif stop == "deny":
                        result.error = rec.assessment.reason
                    elif stop == "budget":
                        result.error = "command budget exhausted"
                    if stop:
                        break
            if self.telemetry is not None:
                self.telemetry.event("turn_end", turn=turn + 1, commands=emitted, done=result.done)
            if got_done or result.error:
                break
            messages.append(Message("assistant", "\n".join(str(s.command) for s in result.steps)))
            messages.append(Message("user", self._continue_message(frames)))
        result.prose = list(parser.prose)
        if self.telemetry is not None:
            self.telemetry.close()
            result.telemetry_path = str(getattr(self.telemetry, "path", "") or "")
        return result

    async def _process(self, cmd: Command, frames: FrameSource, sink: CommandSink, emitted: int):
        """执行单条命令并给出停止原因："" / "done" / "deny" / "budget"。"""
        rec = await self._handle(cmd, frames, sink)
        if cmd.verb == "done" and rec.assessment.verdict == "allow":
            return rec, "done"
        if rec.assessment.verdict == "deny":
            return rec, "deny"
        if emitted >= self.config.max_commands:
            return rec, "budget"
        return rec, ""

    async def _handle(self, cmd: Command, frames: FrameSource, sink: CommandSink) -> StepRecord:
        t0 = self.clock.now()
        if cmd.verb in ("say", "note", "task"):
            rec = StepRecord(cmd, self._pass(cmd), False, self.clock.now())
            self._event(cmd, "info", t0)
            return rec
        if cmd.verb == "wait":
            await asyncio.sleep(float(cmd.args[0]) / 1000.0)
            rec = StepRecord(cmd, self._pass(cmd), False, self.clock.now())
            self._event(cmd, "wait", t0)
            return rec
        if cmd.verb == "inspect":
            rec = StepRecord(cmd, self._pass(cmd), False, self.clock.now())
            crop_fn = getattr(frames, "inspect_object", None)
            crop = crop_fn(str(cmd.args[0])) if callable(crop_fn) else None
            if crop is not None:
                self._pending_inspect.append(crop)
                self._event(cmd, "inspect", t0, crop=True)
            else:
                self._event(cmd, "inspect_unavailable", t0)
            return rec
        if cmd.verb == "done":
            # 控制动词：结束 episode，不下发执行端。
            rec = StepRecord(cmd, self._pass(cmd), False, self.clock.now())
            self._event(cmd, "done", t0)
            return rec
        assessment = await self.gate.assess(cmd, {"frames": frames.newest() is not None})
        executed = False
        if assessment.verdict == "allow":
            try:
                await sink.emit(cmd)
                executed = True
            except ArmError as exc:
                assessment = Assessment("deny", f"sink refused: {exc}", by_rule="sink")
        self._event(cmd, assessment.verdict, t0, reason=assessment.reason, by_rule=assessment.by_rule)
        return StepRecord(cmd, assessment, executed, self.clock.now())

    def _pass(self, cmd: Command):
        from .gate import Assessment

        return Assessment("allow", by_rule="info")

    def _event(self, cmd: Command, outcome: str, t0: float, **fields) -> None:
        if self.telemetry is not None:
            self.telemetry.event(
                "action" if cmd.mutating else "info",
                verb=cmd.verb,
                args=[str(a) for a in cmd.args],
                raw=cmd.raw,
                outcome=outcome,
                dispatch_s=self.clock.now() - t0,
                **fields,
            )

    def _images(self, frames: FrameSource) -> list[Frame]:
        imgs = frames.latest(self.config.max_frames_per_turn)
        if self._pending_inspect:
            imgs = imgs + self._pending_inspect
            self._pending_inspect = []
        return imgs

    def _task_message(self, task: str, frames: FrameSource) -> str:
        manifest = "\n".join(
            f"- {info.name}"
            + (" [receptacle]" if info.receptacle else "")
            + (f" tags={sorted(info.tags)}" if info.tags else "")
            for info in self.gate.objects.values()
        )
        return f"Task: {task}\nOperable objects:\n{manifest}"

    def _continue_message(self, frames: FrameSource) -> str:
        return "Continue. Reply with the next command lines, or done \"summary\" if the task is finished."

    @staticmethod
    def elapsed_since(t: float, clock: SessionClock) -> float:
        return clock.now() - t


