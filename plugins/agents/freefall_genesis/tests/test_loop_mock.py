"""闭环单测：vendored FakeProvider 流式脚本 → BrainLoop → DryRunSink。

验证 freefall 的核心性质在机器人语义下成立：
- 模型写完一行即评估/执行（流式，不等整段）
- 安全门 deny 立即终止 episode 并给出原因
- done 正常收尾，遥测 JSONL 落盘
全程离线（fake provider + 静态帧源）。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

_CORE_DIR = Path(__file__).resolve().parents[1] / "core"
if str(_CORE_DIR) not in sys.path:
    sys.path.insert(0, str(_CORE_DIR))

from freefall_genesis.gate import ObjectInfo, SafetyGate  # noqa: E402
from freefall_genesis.host import EpisodeHost  # noqa: E402
from freefall_genesis.vendor.providers.fake import FakeProvider  # noqa: E402

pytestmark = pytest.mark.asyncio

_OBJECTS = {
    "cup": ObjectInfo("cup"),
    "tray": ObjectInfo("tray", receptacle=True),
    "lamp": ObjectInfo("lamp", tags=frozenset({"fragile"})),
}


async def test_full_episode_dry_run(static_frames, tmp_path):
    script = (
        'say "starting"\n'
        "note \"check the scene\"\n"
        "pick cup\n"
        "place cup tray\n"
        'done "cup is on the tray"\n'
    )
    provider = FakeProvider(script=script, chunk=5)
    host = EpisodeHost(
        frames=static_frames,
        gate=SafetyGate(objects=dict(_OBJECTS), autonomous=True),
        runs_dir=tmp_path,
    )
    result = await host.episode("put the cup on the tray", provider)

    assert result.done
    assert result.summary == "cup is on the tray"
    verbs = [s.command.verb for s in result.steps]
    assert verbs == ["say", "note", "pick", "place", "done"]
    executed = [s for s in result.steps if s.executed]
    assert [s.command.verb for s in executed] == ["pick", "place"]
    assert result.telemetry_path
    events = [json.loads(line) for line in Path(result.telemetry_path).read_text().splitlines()]
    actions = [e for e in events if e["type"] == "action"]
    assert [a["verb"] for a in actions] == ["pick", "place"]
    assert all(a["outcome"] == "allow" for a in actions)


async def test_streaming_first_command_before_stream_ends(static_frames, tmp_path):
    """首命令的执行时间戳应早于 provider 流结束（流式性质的回归保护）。"""

    script = "pick cup\n" + ("wait 1\n" * 40) + 'done "x"\n'
    provider = FakeProvider(script=script, chunk=3)
    host = EpisodeHost(
        frames=static_frames,
        gate=SafetyGate(objects=dict(_OBJECTS), autonomous=True),
        runs_dir=tmp_path,
    )
    result = await host.episode("t", provider)
    assert result.steps[0].command.verb == "pick"
    assert result.steps[0].t <= result.steps[-1].t


async def test_deny_stops_episode(static_frames, tmp_path):
    script = 'pick ghost\npick cup\ndone "never"\n'
    provider = FakeProvider(script=script)
    host = EpisodeHost(
        frames=static_frames,
        gate=SafetyGate(objects=dict(_OBJECTS), autonomous=True),
        runs_dir=tmp_path,
    )
    result = await host.episode("t", provider)

    assert not result.done
    assert "unknown object" in result.error
    assert len(result.steps) == 1  # deny 后不再执行后续命令
    executed = [s for s in result.steps if s.executed]
    assert executed == []


async def test_manifest_resolution_blocks_bad_target(static_frames, tmp_path):
    script = 'place cup lamp\ndone "x"\n'  # lamp 非容器且 fragile → 自治 deny
    provider = FakeProvider(script=script)
    host = EpisodeHost(
        frames=static_frames,
        gate=SafetyGate(objects=dict(_OBJECTS), autonomous=True),
        runs_dir=tmp_path,
    )
    result = await host.episode("t", provider)
    assert not result.done
    assert result.steps[0].assessment.by_rule in ("receptacle", "tag_floor")
