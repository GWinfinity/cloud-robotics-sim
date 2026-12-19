# Runtime Architecture

本文描述当前仓库已实现的 Agent Runtime，而不是早期目标架构草案。当前公开入口是 `cloud_robotics_sim.runtime` 下的技能注册表、任务执行器、内存/JSONL 回放记录、MCP 风格 hub 与队列 worker。

> 早期版本文档里的独立 `EventBus`、`ReplayEngine` 和 `AgentRuntime` 类目前并不存在于 `cloud_robotics_sim.runtime`。对应职责分别由 `SkillRegistry`/`TaskExecutor`、`ReplayBuffer` 和 `TaskExecutor` + `SimHub` 承担。

## 模块组成

- `cloud_robotics_sim.runtime.skills`：`Skill`、`SkillRegistry`、`TaskExecutor`、`ExecutionRecord`、`ReplayBuffer` 和 `default_skill_registry()`。
- `cloud_robotics_sim.runtime.agent_hub`：与传输无关的 `SimHub`、`list_tools`、`call_tool`，以及可选 MCP `serve_stdio`。
- `cloud_robotics_sim.runtime.queue_worker`：Redis 任务解析与 worker 循环；当前内建任务类型由 `_TASK_HANDLERS` 决定，不能假定所有世界构建任务已接入。

## Skill Registry

技能通过 JSON schema 描述参数，handler 接收已校验参数字典并返回字典：

```python
from cloud_robotics_sim.runtime import SkillRegistry

registry = SkillRegistry()


@registry.register_skill(
    "ping",
    "Return a pong payload.",
    {"type": "object", "properties": {}},
)
def ping(params: dict) -> dict:
    return {"pong": True, "params": params}


result = registry.execute("ping", {})
assert result["pong"] is True
```

`SkillRegistry.register(skill)` 用于直接注册 `Skill` 数据类；`register_skill(...)` 是装饰器写法。未知技能、缺参数和未声明参数会抛 `SkillError`。

## Task Executor 与回放

`TaskExecutor` 执行技能并生成 `ExecutionRecord`，结果保存在 `ReplayBuffer`；`ReplayBuffer(path=...)` 可将记录追加为 JSONL。执行失败会被记录为 `status="error"`，不伪装成成功。

```python
from cloud_robotics_sim.runtime import ReplayBuffer, SkillRegistry, TaskExecutor

registry = SkillRegistry()


@registry.register_skill("add_one", "Add one to value.", {
    "type": "object",
    "properties": {"value": {"type": "integer"}},
    "required": ["value"],
})
def add_one(params: dict) -> dict:
    return {"value": params["value"] + 1}


replay = ReplayBuffer()
executor = TaskExecutor(registry, replay=replay)
record = executor.execute("add_one", {"value": 1})

assert record.status == "ok"
assert record.result == {"value": 2}
assert len(executor.replay.records()) == 1
```

`TaskExecutor.execute_goal(goal)` 提供确定性的 token 匹配和已注册的参数提取器，不调用 LLM。它只适合内置技能与已配置提取器的目标，不是通用自然语言规划器。

## MCP 风格工具面

`SimHub` 将注册表和执行器包装成 MCP 兼容的描述与结果信封。直接 Python 调用和 stdio 都使用同一组工具声明：

```python
from cloud_robotics_sim.runtime.agent_hub import SimHub, call_tool, list_tools

hub = SimHub()
tools = list_tools(hub)
assert {tool["name"] for tool in tools} == {
    "sim.skills.list",
    "sim.skill.describe",
    "sim.skill.run",
    "sim.goal.run",
    "sim.replay.list",
    "sim.components.list",
    "sim.queue.length",
}

envelope = call_tool(hub, "sim.skills.list", {})
assert envelope["isError"] is False
```

- `list_tools` 与 `call_tool` 不需要安装 `mcp` 或 `redis`。
- `serve_stdio` 需要 `mcp`：`uv sync --extra mcp` 后运行 `python -m cloud_robotics_sim.runtime.agent_hub`。
- `sim.queue.length` 仅在调用时惰性加载 `redis`，并读取 `REDIS_URL`；生产环境应由 Secret 注入含密码 URL，日志不得打印完整 URL。

## 与环境组合的关系

`EnvironmentComposer.compose(scene, robot, task)` 返回 `ComposedEnvironment`，负责场景构建、机器人 spawn、`reset` 和 `step`。它与技能 Runtime 是两层接口：前者运行仿真回合，后者暴露技能与任务记录。不要把 `TaskExecutor.execute(...)` 当作 Gymnasium 的 `env.step(...)`，也不要假定 `ComposedEnvironment.action_space` 是带 `.sample()` 的 Gym Space（当前实现返回描述字典）。
