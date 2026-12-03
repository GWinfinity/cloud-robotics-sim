# EFE 迁移工程总览

本目录系统归档 **Embodied First Exam（EFE）** 迁移到 Genesis 的工作。目标不是逐个复刻上游脚本，而是把每套基准编译成可审计、可复跑的端口：上游事实源 → 世界包 → 判据 → `schema v1` 任务配置 → 门禁。

## 现状快照

| 项 | 数值 |
|---|---|
| 登记套件 | 36（35 套论文套件 + HumanCLAW） |
| 论文任务 / 测试 | 1,156 / 2,288 |
| 登记任务 / 测试 | 1,211 / 2,398 |
| 已编译套件 | 31 |
| 套件汇总引用的任务配置 | **913** |
| 世界包文件引用 | 2,951（缺失 0） |
| 真判据（进程内） | 19 套 / 556 任务 |
| 真判据（子进程桥） | 2 套 / 108 任务 |
| nop-safe 占位 | 10 套 / 249 任务 |
| 永久排除 | MyoSuite、HumanCLAW |
| 保真度标注 | 全部 `spec`（无位精确 `frozen`） |

> 913 = `data/suites/efe_*.yaml` 实际引用的任务数（2026-12-03：RoboCasa 水槽 2 + RoboCasa365 toaster 1 翻案落地，EmbodiedSWE 13 接入运行时）。历史生成目录里曾有 8 条 pending 任务的孤立配置，已于 2026-11-27 清理；详见 [known-gaps.md](known-gaps.md)。

## 文档索引

| 文档 | 内容 |
|---|---|
| [suite-matrix.md](suite-matrix.md) | 31 个已编译套件的覆盖矩阵、实现入口、pending 清单 |
| [paradigms.md](paradigms.md) | 世界构造、判据移植、机器人接入、测试的范式 |
| [environments.md](environments.md) | 14 个探针环境的用途、依赖、可否删除、重建方式 |
| [known-gaps.md](known-gaps.md) | 未桥接判据、pending 任务、引擎阻塞、排除项、文档漂移 |
| [runbook.md](runbook.md) | 跑评测、校验、重导世界、恢复资产、新增任务的操作手册 |

上游总计划与套件登记仍以 [`../EFE_MIGRATION_PLAN.md`](../EFE_MIGRATION_PLAN.md) 与 `data/efe/registry.json` 为准；本目录是执行层的系统整理。

## 数据流

```text
上游镜像 / 快照
  data/efe/upstream/tasks/<suite>/
        │
        ├─ 世界导出（按上游栈 pin 的探针 venv）
        │    tools/<suite>_worlds.py
        │    → assets/<suite>/worlds/<task>.xml
        │      assets/<suite>/worlds/<task>.qpos.npy / .qvel.npy
        │      assets/<suite>/worlds/<task>.meta.json
        │
        ├─ 判据绑定
        │    data/efe/compile/<suite>.predicates.yaml
        │    tools/<suite>_resolver.py（或 compile_efe_suite.py 内联 resolver）
        │    → data/efe/compile/<suite>.yaml
        │
        ├─ 编译
        │    tools/compile_efe_suite.py
        │    → configs/tasks/efe/<suite>/<task>.yaml
        │      data/suites/efe_<suite>.yaml
        │
        └─ 运行
             core/task_loader.py + core/success.py + runtime/efe.py
             → Genesis（运行时不需要任何上游探针 venv）
```

## 产物地图

| 层 | 路径 | 说明 |
|---|---|---|
| 上游任务清单 | `data/efe/tasks/<suite>.json` | 由 `task.toml` 快照解析，离线生成物 |
| 策划记录 | `data/efe/suites/<suite>.yaml` | 论文事实 + 项目映射（tier/status/note） |
| 机器人来源 | `data/efe/robots.yaml` | 47 台机器人 + 部件机的资产来源 |
| 合并登记 | `data/efe/registry.json` | 生成物；对账论文总数与上游清单 |
| 判据表 | `data/efe/compile/<suite>.predicates.yaml` | 人工策划的唯一事实来源 |
| 世界知识库 | `data/efe/compile/<suite>.yaml` | resolver 产出，含 pending/pending_reasons |
| 判据生成物 | `data/efe/compile/*.checks.json`、`*.probe.json`、`*.specs.md` | 离线跑上游得到的检查表/探针常量/规格摘编 |
| 世界包 | `assets/<suite>/worlds/` | MJCF + 冻结 qpos/qvel + meta（E: junction） |
| 任务配置 | `configs/tasks/efe/<suite>/<task>.yaml` | schema v1 编译物 |
| 套件汇总 | `data/suites/efe_<suite>.yaml` | benchmark runner 的入口 |
| 运行时 | `src/cloud_robotics_sim/runtime/efe.py` | 全部 `Efe*Task` 与场景注册 |
| 判据库 | `src/cloud_robotics_sim/core/success.py` | 通用谓词 + 套件 verdict condition |
| 测试 | `tests/efe/` | nop / smoke / unit / oracle / phase2 |
| 资产包锚 | `data/efe/packs/*.manifest.json` | COS 包的全文件 sha256 |

## 状态语言

| 状态 | 含义 |
|---|---|
| 已编译 | 有任务配置并进入 `data/suites/efe_*.yaml` |
| 真判据 | 运行时在进程内计算并发布 verdict |
| 子进程桥 | verdict 由 pin 住的上游裁判进程给出；venv 缺失时退化为 nop-safe |
| nop-safe | 世界/配置已就绪，判据恒 `False`，等待 Phase 2 桥接 |
| pending | 有意不编译：引擎/资产/判据原因，记录在 `pending_reasons` |
| excluded | 永久排除，只保留论文登记 |
| planned | 尚未开始，登记册保留计数 |

## 快速命令

```bash
# 离线门禁（无需引擎/资产）
uv run python -m pytest tests/efe -m "not slow" -q

# 跑一个套件
uv run python tools/run_benchmark.py \
  --suite data/suites/efe_robodojo.yaml \
  --out outputs/benchmarks/robodojo --policy zero --episodes-limit 1

# 编译物同步检查
uv run python tools/compile_efe_suite.py --suite robodojo --check

# 登记册 / 本体门 / 执行范围门
uv run python tools/build_efe_registry.py --check
uv run python tools/audit_efe_embodiments.py --check
uv run python tools/check_efe_execution_scope.py --check
```

## 阅读顺序

1. 先看 [suite-matrix.md](suite-matrix.md) 了解 31 套的覆盖与判据状态。
2. 再看 [paradigms.md](paradigms.md) 理解为什么这样分层。
3. 需要删环境/省磁盘时看 [environments.md](environments.md)。
4. 需要补判据/解锁 pending 时看 [known-gaps.md](known-gaps.md)。
5. 需要实操时看 [runbook.md](runbook.md)。
