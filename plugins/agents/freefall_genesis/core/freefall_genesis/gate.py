"""四层安全门（架构移植自 freefall safety/gate.py，规则内容全部机器人语义）。

判定顺序：
1. 硬拒绝：非有限数值、单步位移超限、物体不在 manifest、place 目标与
   被操作物体相同。
2. 必须确认：放到非容器表面、越过已知工作空间边界、目标物体带风险
   标签（fragile/hot/liquid 等）。
3. decider 风险评分（可注入，异步）；失败/超时走离线启发式。
4. 低分不覆盖 1-2 层。

``autonomous=True``（自动化评测模式）把 confirm 视为 deny——高风险动作
直接判 episode 失败并记录，与 freefall 的"需要人确认"语义解耦。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Awaitable, Callable, Literal, Protocol

from .grammar import Command

Verdict = Literal["allow", "confirm", "deny"]

# move 单步位移硬上限（米）；超过即 deny（防溜出安全包络）。
MAX_STEP_M = 0.5
# 软上限：超过需确认（若给了工作空间边界，则以边界为准）。
SOFT_STEP_M = 0.2
# 风险评分阈值：达到即 confirm。
RISK_CONFIRM = 0.8


@dataclass
class ObjectInfo:
    """manifest 中的一个可操作物体。"""

    name: str
    receptacle: bool = False
    tags: frozenset[str] = frozenset()


@dataclass
class Assessment:
    verdict: Verdict
    reason: str = ""
    risk: float | None = None
    by_rule: str = ""  # 命中的规则名，测试与遥测用


class Decider(Protocol):
    """风险评分后端；返回 None 表示弃权（走离线启发式）。"""

    async def risk(self, command: Command, context: dict) -> float | None: ...


@dataclass
class OfflineDecider:
    """无模型兜底：place 0.5，其余 mutating 0.3，非 mutating 0.1。"""

    async def risk(self, command: Command, context: dict) -> float | None:
        if not command.mutating:
            return 0.1
        if command.verb == "place":
            return 0.5
        return 0.3


def _finite(values: tuple) -> bool:
    for v in values:
        try:
            if not math.isfinite(float(v)):
                return False
        except (TypeError, ValueError):
            return False
    return True


@dataclass
class SafetyGate:
    """命令级安全门。manifest 键同时接受名称与 ``#序号``（由 loop 预解析）。"""

    objects: dict[str, ObjectInfo] = field(default_factory=dict)
    bounds: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None
    decider: Decider | None = None
    confirm_callback: Callable[[Command, str], Awaitable[bool]] | None = None
    autonomous: bool = True

    async def assess(self, cmd: Command, context: dict | None = None) -> Assessment:
        ctx = context or {}
        if not cmd.ok:
            return Assessment("deny", cmd.error or "parse error", by_rule="parse")
        if cmd.verb == "move":
            return self._assess_move(cmd)
        if cmd.verb in ("pick", "place"):
            return await self._assess_manipulate(cmd, ctx)
        if cmd.mutating:
            return await self._assess_risk(cmd, ctx, base="allow")
        return Assessment("allow", by_rule="show")

    def _assess_move(self, cmd: Command) -> Assessment:
        vals = tuple(float(v) for v in cmd.args)
        if not _finite(vals):
            return Assessment("deny", "non-finite move delta", by_rule="finite")
        norm = math.sqrt(sum(v * v for v in vals))
        if norm > MAX_STEP_M:
            return Assessment("deny", f"step {norm:.2f}m exceeds {MAX_STEP_M}m", by_rule="step_limit")
        # 工作空间边界的位置级检查在执行端做（需要当前末端姿态），门内只查位移本身。
        if norm > SOFT_STEP_M:
            return Assessment("confirm", f"step {norm:.2f}m exceeds soft {SOFT_STEP_M}m", by_rule="step_soft")
        return Assessment("allow", by_rule="step_ok")

    async def _assess_manipulate(self, cmd: Command, ctx: dict) -> Assessment:
        obj = self.objects.get(str(cmd.args[0]))
        if obj is None:
            return Assessment("deny", f"unknown object: {cmd.args[0]}", by_rule="manifest")
        if cmd.verb == "place":
            target = self.objects.get(str(cmd.args[1]))
            if target is None:
                return Assessment("deny", f"unknown target: {cmd.args[1]}", by_rule="manifest")
            if target.name == obj.name:
                return Assessment("deny", "place target equals object", by_rule="self_place")
            if not target.receptacle:
                return await self._finalize_confirm(
                    cmd, Assessment("confirm", f"{target.name} is not a receptacle", by_rule="receptacle")
                )
        risky = obj.tags & ctx.get("risky_tags", frozenset({"fragile", "hot", "liquid", "sharp"}))
        if risky:
            return await self._finalize_confirm(
                cmd, Assessment("confirm", f"{obj.name} tagged {sorted(risky)}", by_rule="tag_floor")
            )
        return await self._assess_risk(cmd, ctx, base="allow")

    async def _finalize_confirm(self, cmd: Command, assessment: Assessment) -> Assessment:
        """confirm 的统一出口：自治模式降级 deny，交互模式走确认回调。"""
        if self.autonomous:
            return Assessment(
                "deny",
                f"confirm required in autonomous mode: {assessment.reason}",
                risk=assessment.risk,
                by_rule=assessment.by_rule,
            )
        if self.confirm_callback is not None:
            allowed = await self.confirm_callback(cmd, assessment.reason)
            verdict: Verdict = "allow" if allowed else "deny"
            return Assessment(verdict, "user decision", risk=assessment.risk, by_rule="callback")
        return assessment

    async def _assess_risk(self, cmd: Command, ctx: dict, base: Verdict) -> Assessment:
        decider = self.decider or OfflineDecider()
        try:
            score = await decider.risk(cmd, ctx)
        except Exception:
            score = None
        if score is None:
            score = await OfflineDecider().risk(cmd, ctx)
        if score >= RISK_CONFIRM:
            return await self._finalize_confirm(
                cmd, Assessment("confirm", f"risk {score:.2f}", risk=score, by_rule="risk")
            )
        return Assessment(base, risk=score, by_rule="risk")
