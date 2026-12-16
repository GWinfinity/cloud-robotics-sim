# 插件化 task 注册路径调研（freefall_genesis 评测套件落点决策）

调研日期：2026-12-16。问题：plugins/ 下的套件怎么挂注册表？freefall_genesis
评测套件（efe_freefall）该落 src 还是插件？结论与证据如下。

## 结论（先说答案）

**efe_freefall 落在 `src/cloud_robotics_sim/runtime/efe.py` 是唯一与现有机制
自洽的选择（P2 已如此落地）。** 当前仓库里 **task 注册路径只有一条在真正
使用**：`core.registry` 装饰器 + 模块导入副作用，全部集中在 src。plugins/
下没有任何套件挂 default_registry——插件是另一种物种（自包含 env 包，
exports 是元数据不是注册）。

## 注册路径全貌

### 路径 A：src 装饰器路径（唯一实际在用的 task/scene/robot 注册）

```
cloud_robotics_sim.core.registry
  ├─ default_registry()          # 模块级单例 AssetRegistry（惰性创建）
  ├─ @register_scene(name)       # 装饰器工厂：default_registry().scenes.register
  ├─ @register_robot(name)
  └─ @register_task(name)
        │
        ▼  "导入即注册"（import side-effect）
runtime/main.py:25   from . import efe as _efe_registrations  # noqa: F401
        │            └─ efe.py 里 20+ EFE 套件工厂全部挂上：
        │               efe_static / efe_robodojo / efe_maniguard / efe_ese /
        │               efe_abc / efe_djx / ... efe_freefall（P2 新增）
        ▼
task_loader.load_task(configs/tasks/**.yaml)
  └─ build_task_components(): _create_from(reg.tasks, spec.task_name, ...)
     # task.type / scene / robot 字段 = default_registry 里的注册名
```

关键证据：

- `src/cloud_robotics_sim/core/registry.py:125` `default_registry()` 单例；
  `register_task` 在 `:155` 只是装饰器，副作用完全取决于模块是否被 import。
- `src/cloud_robotics_sim/runtime/main.py:25` 是 EFE 家族注册的唯一触发点
  （`import cloud_robotics_sim.runtime.main` → 全部 `@register_task` 生效）。
  所有 EFE 冒烟测试第一步都是这个 import。
- `src/cloud_robotics_sim/core/task_loader.py` **零 plugin 引用**
  （`grep -n plugin` 无命中），`:859` 只解析 `default_registry()`。
- 因此 `configs/tasks/efe/*/xxx.yaml` 的 `task.type: efe_*` 能解析，靠的就是
  运行时先 import 过 runtime.main。

### 路径 B：plugins 路径（自包含 env 包，不挂注册表）

`plugins/envs/*`（maniskill / badminton / table_tennis / humanoid_falling /
sky）的形态：

- `plugin.yaml` 的 `exports:` 是**类名清单元数据**（如 KitchenEnv、
  TableTopEnv、PickPlaceTask），**不是注册动作**——没有任何代码消费它去
  调 `register_task`。
- `plugins/` 全仓库 **`grep register_task` 零命中**（插件代码不 import
  core.registry）。
- 加载机制（`core/plugin_manager.py:106` `load_plugin`）：
  `sys.path.insert(0, plugin目录)` + `importlib.import_module(name)`——
  纯 Python 模块加载，与 default_registry 无关。
- 实际调用方只有两处 CLI 入口：`src/cloud_robotics_sim/__main__.py`、
  `tools/match_runtime.py`。**task_loader / load_task 从不调 load_plugin**。
- 插件测试走 `scripts/check_plugin_tests.sh` 白名单 +
  各自 conftest 的 `sys.path.insert(core_dir)`（如
  plugins/agents/uni_robot/tests/conftest.py），与注册表、与主测试树的
  task 组合体系完全隔离。

一句话：**路径 A 是"平台核心资产注册表"（src 内聚、import 触发、
yaml 配置消费）；路径 B 是"外挂工具包"（按需 import、类级 API 直用）。**
两套体系目前没有交汇点。

## 落点决策：efe_freefall 为什么在 src

| 考量 | 落 src/runtime/efe.py | 落 plugins/agents/freefall_genesis |
|---|---|---|
| 先例 | 20+ EFE 家族全在此（efe_static/robodojo/maniguard/ese...） | 插件无任何 register_task 先例 |
| 机制 | import runtime.main 即注册，load_task 直接可用 | load_task 前无人调 load_plugin，注册不会发生 |
| 台账 | census/suite-matrix/compile 链围绕 `task.type` 注册名 | 需新 wiring + census 扫描插件 |
| 双向 import | 判据函数被任务与 tools harness 共享，src 内任意 import | 任务(src)→插件 的反向依赖破坏分层 |
| 语义 | 评测协议面（task/judge/config）属平台核心 | agent 实现（loop/gate/provider）属插件 |

**当前分层本来就是对的**：agent 侧（BrainLoop/SafetyGate/provider/
GenesisArmSink/EpisodeHost）在 `plugins/agents/freefall_genesis/`；
评测协议面（EfeFreefallTask + freefall_pick_place_verdict 判据 +
configs/tasks/efe/freefall/ + data/suites 登记）在 src。harness
（tools/run_freefall_vlm_eval.py）是两者的粘合剂，两侧都不 import 它。

## 如果未来要"插件化 task"（改造清单）

若某个套件确实需要以插件形态提供 task（如第三方闭源迁移），需要补的
wiring（当前全部缺失）：

1. **import 时机**：load_task 前按配置加载插件（如 task yaml 增加
   `plugin: <category>/<name>` 字段，compose_task 先 `load_plugin`）。
2. **依赖纪律**：插件 import src（core.registry）是允许的（单向）；
   src 不得 import 插件模块。
3. **测试与门禁**：插件 task 的 nop/smoke 测试目录登记进
   `scripts/plugin_test_dirs.txt`；census 是否扫描插件套件需决策
   （当前只扫 `configs/tasks/efe/*/ + data/suites/efe_*.yaml`）。
4. **命名空间**：插件注册名建议加前缀（如 `plg_<name>`）避免与 src
   注册名冲突。

无上述 wiring 之前，任何写在插件里的 `@register_task` 都是死代码——
这是本次调研最重要的一条事实。
