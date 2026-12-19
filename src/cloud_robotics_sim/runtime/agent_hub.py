"""MCP exposure layer for the simulation environment (agent tool surface).

Transport-agnostic adapter in the same style as
:mod:`cloud_robotics_sim.devices.mcp_adapter`. ``list_tools()`` returns
MCP tool descriptors (JSON Schema inputs) and ``call_tool()`` dispatches
with MCP-compatible result envelopes, so agents can drive the simulation
platform:

* directly from Python (tests, notebooks);
* from any agent harness that speaks MCP, via :func:`serve_stdio` when
  the optional ``mcp`` package is installed;
* from a plain CLI/JSON-RPC shim without any extra dependency.

Tool surface:

* ``sim.skills.list``      — discover agent-callable simulation skills
* ``sim.skill.describe``   — full parameter schema of one skill
* ``sim.skill.run``        — run a skill with parameters
* ``sim.goal.run``         — resolve a natural-language goal to a skill and run it
* ``sim.replay.list``      — inspect recorded executions (replay buffer)
* ``sim.components.list``  — list registered scenes/robots/tasks
* ``sim.queue.length``     — pending task count on a Redis queue (KEDA deployment)
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from .skills import SkillError, SkillRegistry, TaskExecutor, default_skill_registry

logger = logging.getLogger(__name__)


class SimHub:
    """Skill registry + executor behind a single MCP-style tool surface."""

    def __init__(
        self,
        registry: SkillRegistry | None = None,
        executor: TaskExecutor | None = None,
    ) -> None:
        if executor is not None:
            self.executor = executor
        else:
            self.executor = TaskExecutor(registry or default_skill_registry())

    @property
    def registry(self) -> SkillRegistry:
        """Return the hub's skill registry."""
        return self.executor.registry


@dataclass(frozen=True)
class _ToolSpec:
    name: str
    description: str
    input_schema: dict[str, Any]
    make_wrapper: Callable[[SimHub], Callable[..., str]]


def list_tools(hub: SimHub) -> list[dict[str, Any]]:
    """Return MCP tool descriptors for the hub."""
    return [
        {
            "name": spec.name,
            "description": spec.description,
            "inputSchema": deepcopy(spec.input_schema),
        }
        for spec in _TOOL_SPECS
    ]


def call_tool(hub: SimHub, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Dispatch a tool call; returns an MCP-compatible result envelope."""
    try:
        result = _dispatch(hub, name, arguments or {})
        return {
            "content": [
                {"type": "text", "text": json.dumps(result, ensure_ascii=False)}
            ],
            "isError": False,
        }
    except (SkillError, KeyError, ValueError, TypeError, RuntimeError) as exc:
        return {
            "content": [{"type": "text", "text": f"{type(exc).__name__}: {exc}"}],
            "isError": True,
        }


def _dispatch(hub: SimHub, name: str, args: dict[str, Any]) -> Any:
    if name == "sim.skills.list":
        return {"skills": hub.registry.list_skills()}
    if name == "sim.skill.describe":
        skill = hub.registry.get(str(args["name"]))
        return {
            "name": skill.name,
            "description": skill.description,
            "parameters": skill.parameters,
        }
    if name == "sim.skill.run":
        skill_name = str(args["name"])
        hub.registry.get(skill_name)
        record = hub.executor.execute(skill_name, dict(args.get("params") or {}))
        return record.to_dict()
    if name == "sim.goal.run":
        record = hub.executor.execute_goal(str(args["goal"]))
        return record.to_dict()
    if name == "sim.replay.list":
        return {"records": [r.to_dict() for r in hub.executor.replay.records()]}
    if name == "sim.components.list":
        skill_name = f"list_{args['kind']}"
        return hub.registry.execute(skill_name, {})
    if name == "sim.queue.length":
        queue = str(args["queue"])
        try:
            import redis
        except ImportError as exc:
            raise RuntimeError(
                "sim.queue.length requires the 'redis' package "
                "(pip install cloud-robotics-sim[k8s])"
            ) from exc
        redis_url = os.environ.get("REDIS_URL", "redis://localhost:6379/0")
        client = redis.Redis.from_url(redis_url)
        return {"queue": queue, "length": client.llen(queue)}
    raise SkillError(f"unknown tool {name!r}")


def _json_wrapper(hub: SimHub, name: str, args: dict[str, Any]) -> str:
    return json.dumps(_dispatch(hub, name, args), ensure_ascii=False)


def _skills_list_wrapper(hub: SimHub) -> Callable[[], str]:
    def wrapper() -> str:
        return _json_wrapper(hub, "sim.skills.list", {})

    return wrapper


def _skill_describe_wrapper(hub: SimHub) -> Callable[..., str]:
    def wrapper(name: str) -> str:
        return _json_wrapper(hub, "sim.skill.describe", {"name": name})

    return wrapper


def _skill_run_wrapper(hub: SimHub) -> Callable[..., str]:
    def wrapper(name: str, params: dict[str, Any] | None = None) -> str:
        return _json_wrapper(
            hub, "sim.skill.run", {"name": name, "params": params or {}}
        )

    return wrapper


def _goal_run_wrapper(hub: SimHub) -> Callable[..., str]:
    def wrapper(goal: str) -> str:
        return _json_wrapper(hub, "sim.goal.run", {"goal": goal})

    return wrapper


def _replay_list_wrapper(hub: SimHub) -> Callable[[], str]:
    def wrapper() -> str:
        return _json_wrapper(hub, "sim.replay.list", {})

    return wrapper


def _components_list_wrapper(hub: SimHub) -> Callable[..., str]:
    def wrapper(kind: str) -> str:
        return _json_wrapper(hub, "sim.components.list", {"kind": kind})

    return wrapper


def _queue_length_wrapper(hub: SimHub) -> Callable[..., str]:
    def wrapper(queue: str) -> str:
        return _json_wrapper(hub, "sim.queue.length", {"queue": queue})

    return wrapper


_TOOL_SPECS = (
    _ToolSpec(
        "sim.skills.list",
        "List all agent-callable simulation skills.",
        {"type": "object", "properties": {}},
        _skills_list_wrapper,
    ),
    _ToolSpec(
        "sim.skill.describe",
        "Show the full parameter schema of one skill.",
        {
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": ["name"],
        },
        _skill_describe_wrapper,
    ),
    _ToolSpec(
        "sim.skill.run",
        "Run a simulation skill with the given parameters.",
        {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "params": {"type": "object"},
            },
            "required": ["name"],
        },
        _skill_run_wrapper,
    ),
    _ToolSpec(
        "sim.goal.run",
        "Resolve a natural-language goal to the best-matching skill and run it (deterministic token matching; no LLM required).",
        {
            "type": "object",
            "properties": {"goal": {"type": "string"}},
            "required": ["goal"],
        },
        _goal_run_wrapper,
    ),
    _ToolSpec(
        "sim.replay.list",
        "List recorded skill executions (the replay buffer).",
        {"type": "object", "properties": {}},
        _replay_list_wrapper,
    ),
    _ToolSpec(
        "sim.components.list",
        "List registered scenes, robots, or tasks.",
        {
            "type": "object",
            "properties": {
                "kind": {
                    "type": "string",
                    "enum": ["scenes", "robots", "tasks"],
                }
            },
            "required": ["kind"],
        },
        _components_list_wrapper,
    ),
    _ToolSpec(
        "sim.queue.length",
        "Pending task count on a Redis queue (Kubernetes/KEDA deployment; requires the 'redis' package and REDIS_URL).",
        {
            "type": "object",
            "properties": {"queue": {"type": "string"}},
            "required": ["queue"],
        },
        _queue_length_wrapper,
    ),
)


def _mcp_server_cls() -> Any:
    """Resolve the MCP server class across mcp 1.x/2.x.

    mcp 2.x renamed ``mcp.server.fastmcp.FastMCP`` to
    ``mcp.server.mcpserver.MCPServer`` (same ``name``/``tool``/``run`` API).
    The 1.x fallback imports dynamically so type checkers only see the
    installed generation's symbols (warn_unused_ignores stays honest).
    """
    try:
        from mcp.server.mcpserver import MCPServer

        return MCPServer
    except ImportError:
        import importlib

        try:
            module = importlib.import_module("mcp.server.fastmcp")
            return module.FastMCP
        except ImportError as exc:
            raise RuntimeError(
                "serve_stdio requires the 'mcp' package "
                "(pip install 'cloud-robotics-sim[mcp]' or uv sync --extra mcp). "
                "The list_tools/call_tool adapter works without it."
            ) from exc


def serve_stdio(hub: SimHub) -> None:
    r"""Serve the hub over MCP stdio (requires the optional ``mcp`` package).

    Install with ``uv sync --extra mcp`` and run::

        python -m cloud_robotics_sim.runtime.agent_hub

    """
    server_cls = _mcp_server_cls()
    server = server_cls("genesis-cloud-sim")
    for spec in _TOOL_SPECS:
        server.tool(name=spec.name, description=spec.description)(
            spec.make_wrapper(hub)
        )
    server.run()


if __name__ == "__main__":  # pragma: no cover
    serve_stdio(SimHub())
