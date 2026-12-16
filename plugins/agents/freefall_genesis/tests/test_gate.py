"""安全门单测：四层规则与自治模式。decider 用桩，完全离线。"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_CORE_DIR = Path(__file__).resolve().parents[1] / "core"
if str(_CORE_DIR) not in sys.path:
    sys.path.insert(0, str(_CORE_DIR))

from freefall_genesis.gate import ObjectInfo, SafetyGate  # noqa: E402
from freefall_genesis.grammar import parse_line  # noqa: E402

pytestmark = pytest.mark.asyncio


def make_gate(**kw) -> SafetyGate:
    objects = {
        "cup": ObjectInfo("cup"),
        "tray": ObjectInfo("tray", receptacle=True),
        "lamp": ObjectInfo("lamp", tags=frozenset({"fragile"})),
        "bowl": ObjectInfo("bowl"),
    }
    return SafetyGate(objects=objects, **kw)


class TestDeny:
    async def test_unknown_object(self):
        gate = make_gate()
        a = await gate.assess(parse_line("pick ghost"))
        assert a.verdict == "deny" and a.by_rule == "manifest"

    async def test_self_place(self):
        gate = make_gate()
        a = await gate.assess(parse_line("place cup cup"))
        assert a.verdict == "deny" and a.by_rule == "self_place"

    async def test_step_limit(self):
        gate = make_gate()
        a = await gate.assess(parse_line("move 0.4 0.4 0"))
        assert a.verdict == "deny" and a.by_rule == "step_limit"

    async def test_non_finite(self):
        gate = make_gate()
        bad = parse_line("move nan 0 0")
        # 解析器对 move 只查数字个数，非有限数在门内拒
        a = await gate.assess(bad)
        assert a.verdict == "deny" and a.by_rule == "finite"

    async def test_parse_error_denied(self):
        gate = make_gate()
        a = await gate.assess(parse_line("grip sideways"))
        assert a.verdict == "deny" and a.by_rule == "parse"


class TestConfirmAndAutonomous:
    async def test_non_receptacle_confirms_then_denies_in_autonomous(self):
        gate = make_gate(autonomous=True)
        a = await gate.assess(parse_line("place cup lamp"))
        # lamp 不是容器：命中 receptacle 规则要求确认，自治模式下降级为 deny
        assert a.verdict == "deny" and a.by_rule == "receptacle"

    async def test_receptacle_allows(self):
        gate = make_gate(autonomous=True)
        a = await gate.assess(parse_line("place cup tray"))
        assert a.verdict == "allow"

    async def test_tag_floor(self):
        gate = make_gate(autonomous=True)
        a = await gate.assess(parse_line("pick lamp"))
        assert a.verdict == "deny" and a.by_rule == "tag_floor"

    async def test_callback_decides_in_interactive(self):
        calls = []

        async def cb(cmd, why):
            calls.append((cmd.verb, why))
            return True

        gate = make_gate(autonomous=False, confirm_callback=cb)
        a = await gate.assess(parse_line("place cup lamp"))
        assert a.verdict == "allow" and calls


class TestDecider:
    async def test_high_risk_becomes_deny_autonomous(self):
        class Hot:
            async def risk(self, command, context):
                return 0.95

        gate = make_gate(autonomous=True, decider=Hot())
        a = await gate.assess(parse_line("pick cup"))
        assert a.verdict == "deny" and a.risk == 0.95

    async def test_decider_failure_falls_back(self):
        class Broken:
            async def risk(self, command, context):
                raise RuntimeError("no model")

        gate = make_gate(autonomous=True, decider=Broken())
        a = await gate.assess(parse_line("pick cup"))
        assert a.verdict == "allow"  # 离线兜底给 0.3，低于阈值


class TestAllow:
    async def test_small_move_allows(self):
        gate = make_gate(autonomous=True)
        a = await gate.assess(parse_line("move 0.05 0 0.02"))
        assert a.verdict == "allow"

    async def test_show_command_allows(self):
        gate = make_gate(autonomous=True)
        a = await gate.assess(parse_line("inspect cup"))
        assert a.verdict == "allow" and a.by_rule == "show"
