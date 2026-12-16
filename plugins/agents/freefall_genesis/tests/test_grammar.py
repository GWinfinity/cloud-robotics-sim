"""grammar 单测：解析、宽容格式、#序号解析、散文过滤。完全离线。"""

from __future__ import annotations

import sys
from pathlib import Path

_CORE_DIR = Path(__file__).resolve().parents[1] / "core"
if str(_CORE_DIR) not in sys.path:
    sys.path.insert(0, str(_CORE_DIR))

from freefall_genesis.grammar import LineParser, parse_line  # noqa: E402


def test_parse_pick():
    cmd = parse_line("pick round_dining_chair_1")
    assert cmd is not None and cmd.ok
    assert cmd.verb == "pick"
    assert cmd.args == ("round_dining_chair_1",)
    assert cmd.mutating


def test_parse_place_two_objects():
    cmd = parse_line("place cup dining_table")
    assert cmd is not None and cmd.ok
    assert cmd.args == ("cup", "dining_table")


def test_aliases():
    assert parse_line("grasp bottle").verb == "pick"
    assert parse_line("put bottle tray").verb == "place"
    assert parse_line("finish \"all set\"").verb == "done"


def test_prose_returns_none():
    assert parse_line("First I will look around, then decide.") is None
    assert parse_line("") is None


def test_decorations_stripped():
    cmd = parse_line("  - 1. `pick` cup")
    assert cmd is not None and cmd.ok and cmd.verb == "pick"


def test_move_needs_three_numbers():
    cmd = parse_line("move 0.1 0.2")
    assert cmd is not None and not cmd.ok


def test_grip_validated():
    assert parse_line("grip close").ok
    bad = parse_line("grip halfway")
    assert bad is not None and not bad.ok


def test_wait_capped():
    cmd = parse_line("wait 999999")
    assert cmd.ok and cmd.args == (10_000,)


class TestLineParser:
    def test_incremental_feed(self):
        p = LineParser(objects={"cup": "cup"})
        out = p.feed('say "hello"\npi')
        assert [c.verb for c in out] == ["say"]
        out = p.feed("ck cup\n")
        assert [c.verb for c in out] == ["pick"]
        assert out[0].args == ("cup",)

    def test_unknown_object_flagged(self):
        p = LineParser(objects={"cup": "cup"})
        (cmd,) = p.feed("pick ghost\n")
        assert not cmd.ok
        assert "unknown object" in cmd.error

    def test_hash_index_resolution(self):
        p = LineParser(objects={"cup": "cup", "bottle": "bottle"})
        (cmd,) = p.feed("pick #1\n")
        assert cmd.ok and cmd.args == ("#1",)
        # 校验在 gate 用解析后的名字做；这里只确保解析器放行 #序号形式
        resolved = p._resolve("#1")
        assert resolved == "bottle"

    def test_prose_collected(self):
        p = LineParser()
        p.feed("Let me think.\npick cup\n")
        assert p.prose == ["Let me think."]

    def test_flush_tail_without_newline(self):
        p = LineParser()
        p.feed("done \"finished\"")
        (cmd,) = p.flush()
        assert cmd.verb == "done"
