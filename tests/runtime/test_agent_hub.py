"""Tests for the SimHub MCP-style tool surface."""

from __future__ import annotations

import asyncio
import inspect
import json

import pytest

from cloud_robotics_sim.runtime import agent_hub
from cloud_robotics_sim.runtime.agent_hub import (
    SimHub,
    call_tool,
    list_tools,
    serve_stdio,
)
from cloud_robotics_sim.runtime.skills import SkillRegistry, TaskExecutor
from tests.optional_deps import mcp_only, redis_only


@pytest.fixture()
def hub() -> SimHub:
    """SimHub over a small two-skill registry."""
    registry = SkillRegistry()

    @registry.register_skill("ping", "Return pong.")
    def _ping(_p: dict) -> dict:
        return {"pong": True}

    @registry.register_skill("fail", "Always fails.")
    def _fail(_p: dict) -> dict:
        raise ValueError("boom")

    return SimHub(executor=TaskExecutor(registry))


class TestListTools:
    """Tests for tool descriptor shape."""

    def test_tool_descriptors(self, hub: SimHub) -> None:
        tools = list_tools(hub)
        names = {t["name"] for t in tools}
        assert {
            "sim.skills.list",
            "sim.skill.describe",
            "sim.skill.run",
            "sim.goal.run",
            "sim.replay.list",
            "sim.components.list",
            "sim.queue.length",
        } == names
        for tool in tools:
            schema = tool["inputSchema"]
            assert schema["type"] == "object"
            for req in schema.get("required", []):
                assert req in schema["properties"]


class TestCallTool:
    """Tests for tool dispatch and result envelopes."""

    def test_skills_list(self, hub: SimHub) -> None:
        result = call_tool(hub, "sim.skills.list", {})
        assert result["isError"] is False
        payload = json.loads(result["content"][0]["text"])
        assert {s["name"] for s in payload["skills"]} == {"ping", "fail"}

    def test_skill_describe(self, hub: SimHub) -> None:
        result = call_tool(hub, "sim.skill.describe", {"name": "ping"})
        payload = json.loads(result["content"][0]["text"])
        assert payload["name"] == "ping"
        assert result["isError"] is False

    def test_skill_run(self, hub: SimHub) -> None:
        result = call_tool(hub, "sim.skill.run", {"name": "ping", "params": {}})
        payload = json.loads(result["content"][0]["text"])
        assert payload["status"] == "ok"
        assert payload["result"] == {"pong": True}

    def test_skill_run_records_replay(self, hub: SimHub) -> None:
        call_tool(hub, "sim.skill.run", {"name": "ping"})
        result = call_tool(hub, "sim.replay.list", {})
        payload = json.loads(result["content"][0]["text"])
        assert len(payload["records"]) == 1
        assert payload["records"][0]["skill"] == "ping"

    def test_skill_error_envelope(self, hub: SimHub) -> None:
        result = call_tool(hub, "sim.skill.run", {"name": "fail"})
        assert result["isError"] is False  # execution itself succeeded; the
        payload = json.loads(result["content"][0]["text"])  # skill failed
        assert payload["status"] == "error"
        assert "boom" in payload["error"]

    def test_unknown_skill_error_envelope(self, hub: SimHub) -> None:
        result = call_tool(hub, "sim.skill.run", {"name": "nope"})
        assert result["isError"] is True
        assert "unknown skill" in result["content"][0]["text"]

    def test_unknown_tool(self, hub: SimHub) -> None:
        result = call_tool(hub, "sim.nope", {})
        assert result["isError"] is True
        assert "unknown tool" in result["content"][0]["text"]

    def test_goal_run(self, hub: SimHub) -> None:
        result = call_tool(hub, "sim.goal.run", {"goal": "ping please"})
        assert result["isError"] is False
        payload = json.loads(result["content"][0]["text"])
        assert payload["skill"] == "ping"
        assert payload["status"] == "ok"

    def test_goal_no_match_error(self, hub: SimHub) -> None:
        result = call_tool(hub, "sim.goal.run", {"goal": "zzzqqq"})
        assert result["isError"] is True
        assert "no skill matches" in result["content"][0]["text"]

    @redis_only
    def test_queue_length_requires_redis_or_connection(
        self, hub: SimHub, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import redis as redis_pkg

        class FakeClient:
            def __init__(self) -> None:
                self.asked: list[str] = []

            def llen(self, queue: str) -> int:
                self.asked.append(queue)
                return 7

        fake = FakeClient()
        monkeypatch.setattr(
            redis_pkg.Redis, "from_url", classmethod(lambda cls, url: fake)
        )
        result = call_tool(hub, "sim.queue.length", {"queue": "sim-tasks-cpu"})
        assert result["isError"] is False
        payload = json.loads(result["content"][0]["text"])
        assert payload == {"queue": "sim-tasks-cpu", "length": 7}


class TestStdioRegistration:
    """Registration stays aligned without requiring the optional mcp package."""

    def test_declared_tools_equal_registered_tools(
        self, hub: SimHub, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """All list_tools entries are registered and invoke the shared dispatcher."""
        servers = []

        class FakeServer:
            def __init__(self, name: str) -> None:
                self.name = name
                self.tools = {}
                self.descriptions = {}
                self.ran = False
                servers.append(self)

            def tool(self, *, name: str, description: str):
                def decorator(fn):
                    self.tools[name] = fn
                    self.descriptions[name] = description
                    return fn

                return decorator

            def run(self) -> None:
                self.ran = True

        calls = []

        def fake_dispatch(hub_arg, name: str, args: dict) -> dict:
            calls.append((hub_arg, name, args))
            return {"tool": name, "args": args}

        monkeypatch.setattr(agent_hub, "_mcp_server_cls", lambda: FakeServer)
        monkeypatch.setattr(agent_hub, "_dispatch", fake_dispatch)

        serve_stdio(hub)

        assert len(servers) == 1
        server = servers[0]
        assert server.ran is True
        declared = {item["name"]: item for item in list_tools(hub)}
        assert set(server.tools) == set(declared)
        for name, fn in server.tools.items():
            assert server.descriptions[name] == declared[name]["description"]

        arguments_by_tool = {
            "sim.skills.list": {},
            "sim.skill.describe": {"name": "ping"},
            "sim.skill.run": {"name": "ping", "params": {}},
            "sim.goal.run": {"goal": "ping"},
            "sim.replay.list": {},
            "sim.components.list": {"kind": "scenes"},
            "sim.queue.length": {"queue": "sim-tasks-cpu"},
        }
        for name, args in arguments_by_tool.items():
            payload = json.loads(server.tools[name](**args))
            assert payload == {"tool": name, "args": args}
        assert [call[1] for call in calls] == list(arguments_by_tool)
        assert all(call[0] is hub for call in calls)

    def test_list_tools_returns_independent_schema_copies(self, hub: SimHub) -> None:
        """Mutating one returned schema does not alter future declarations."""
        first = list_tools(hub)
        first[1]["inputSchema"]["required"].append("other")
        assert list_tools(hub)[1]["inputSchema"]["required"] == ["name"]

    @mcp_only
    def test_real_mcp_server_accepts_all_declared_wrappers(
        self, hub: SimHub, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Actual MCP list_tools and call_tool work locally without opening stdio."""
        server_cls = agent_hub._mcp_server_cls()
        instances = []
        original_init = server_cls.__init__

        def tracking_init(self, *args, **kwargs) -> None:
            original_init(self, *args, **kwargs)
            instances.append(self)

        def fake_dispatch(hub_arg, name: str, args: dict) -> dict:
            return {"tool": name, "args": args, "same_hub": hub_arg is hub}

        monkeypatch.setattr(server_cls, "__init__", tracking_init)
        monkeypatch.setattr(server_cls, "run", lambda self, *args, **kwargs: None)
        monkeypatch.setattr(agent_hub, "_dispatch", fake_dispatch)

        serve_stdio(hub)
        assert len(instances) == 1
        server = instances[0]
        declared = {item["name"]: item for item in list_tools(hub)}

        async def verify_roundtrip() -> None:
            tools_value = server.list_tools()
            tools = (
                await tools_value if inspect.isawaitable(tools_value) else tools_value
            )
            assert {tool.name for tool in tools} == set(declared)
            for tool in tools:
                schema = getattr(tool, "inputSchema", None) or getattr(
                    tool, "input_schema", {}
                )
                expected = declared[tool.name]["inputSchema"]
                assert set(schema.get("required", [])) == set(
                    expected.get("required", [])
                )

            arguments_by_tool = {
                "sim.skills.list": {},
                "sim.skill.describe": {"name": "ping"},
                "sim.skill.run": {"name": "ping", "params": {}},
                "sim.goal.run": {"goal": "ping"},
                "sim.replay.list": {},
                "sim.components.list": {"kind": "scenes"},
                "sim.queue.length": {"queue": "sim-tasks-cpu"},
            }
            for name, arguments in arguments_by_tool.items():
                result_value = server.call_tool(name, arguments)
                result = (
                    await result_value
                    if inspect.isawaitable(result_value)
                    else result_value
                )
                assert result.is_error is False
                payload = json.loads(result.content[0].text)
                assert payload == {
                    "tool": name,
                    "args": arguments,
                    "same_hub": True,
                }

        asyncio.run(verify_roundtrip())
