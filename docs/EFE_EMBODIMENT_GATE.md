# EFE 五类本体迁移闸门

> 机器可读产物：`data/efe/embodiment_gate.json`（CI 门禁）
> 工具：`tools/audit_efe_embodiments.py`
> 批次与 decision：`data/efe/embodiment_gate.yaml`
> 输入事实：`data/efe/registry.json`、`data/efe/robots.yaml`、`data/efe/tasks/*.json`

本闸门回答迁移前置问题：**每个套件的机器人本体是否都属于单臂 / 双臂 /
灵巧手 / 人形 / 移动操作五类？** 判定只看机器人自身的 `kinds`，不看套件
标签；一个机器人可以声明多个 kinds（例如 G1+Dex1 是 `humanoid` + `hand`），
只有全部 kinds 都在五类内才算 in-scope。

## 1. 判定口径

| verdict | 含义 | 允许的 decision |
|---|---|---|
| `pass` | 套件内全部机器人都在五类内 | `migrate` |
| `partial` | 部分机器人在五类内，部分在五类外 | `partial`（只迁移 in-scope 任务） |
| `fail` | 套件内没有机器人在五类内 | `exclude`（永久排除） |

工具同时校验：`expected_tests` 必须等于 registry 的论文测试数；套件声明的
`efe.kinds` 必须被某台机器人覆盖；每个任务引用的机器人必须登记 kinds。

## 2. 批次结果（2026-11-19）

| 套件 | 测试 | 本体 kinds | verdict | decision | in-scope 任务/测试目录 | 排除 任务/测试目录 |
|---|---:|---|---|---|---:|---:|
| RoboARC | 212 | arm, two_arms | pass | migrate | 106 / 212 | 0 / 0 |
| Olympics-Fun | 179 | humanoid | pass | migrate | 79 / 179 | 0 / 0 |
| MetaWorld+ | 100 | arm | pass | migrate | 50 / 100 | 0 / 0 |
| Safety Exam | 76 | arm, two_arms, mobile_manip | pass | migrate | 72 / 76 | 0 / 0 |
| DexHandExam | 60 | hand | pass | migrate | 30 / 60 | 0 / 0 |
| MyoSuite | 45 | musculoskeletal | **fail** | **exclude** | 0 / 0 | 22 / 45 |
| BiGym 2.0 | 39 | humanoid | pass | migrate | 13 / 39 | 0 / 0 |
| HumanoidBench | 30 | humanoid | pass | migrate | 10 / 30 | 0 / 0 |
| MuJoCo Playground | 27 | arm, two_arms, quadruped | **partial** | **partial** | 4 / 8 | 9 / 19 |

汇总：7 套 `pass`、1 套 `partial`、1 套 `fail`；批次 395 个任务中
364 个 in-scope、31 个被本体门排除。

## 3. 关键结论

- **MyoSuite 永久排除。** 6 台 MyoSuite 本体都是肌肉骨骼模型
  （`musculoskeletal`，含 MPL 假肢、Torso、Hand、OSL/双腿），不属于五类；
  且依赖 MuJoCo tendon/muscle 致动，Genesis 1.4.7 无等效。决定不放宽
  本体门，套件状态记为 `excluded`，不生成任何执行配置；论文登记保留，
  以维持 35 套件 / 47 机器人 / 1,156 任务 / 2,288 测试的对账。
- **MuJoCo Playground 只有一部分满足。** 4 个 aloha/panda 臂任务在五类内；
  9 个 go1 / spot / barkour 四足 locomotion 任务在五类外，永久排除并
  从执行范围剥离，不写入迁移配置；四足任务如要纳入，需要单独立项扩展
  本体范围，而不是修改本批次门禁。
- **其余 7 套确认通过。** 单臂（Sawyer、UR5e/FR3、franka-robotiq）、双臂
  （ALOHA-2、Franka 双臂、YAM）、灵巧手（SHARPA Wave）、人形（G1/H1/H1-2、
  G1+Dex1）、移动操作（TidyBot++）均落在五类内。

## 4. 与本批次迁移状态的关系

闸门只回答“本体是否可迁移”，不把套件自动标记为 `ported`。当前实际编译
进度以 `configs/tasks/efe/` 与 `data/suites/efe_*.yaml` 为准：

- MetaWorld+：50/50 编译完成（spec 保真级），结论仍为 `partial`
  （非冻结实例位姿、两处判据降级）。
- MuJoCo Playground：in-scope 的 4 个臂任务中已编译 1 个
  （`panda_pick_cube_orientation`）；`panda_open_cabinet` 与 2 个 aloha
  任务因场景/手柄/盒体起点或 aloha-2 本体未镜像而 pending。
- 其余通过闸门的套件仍为 `planned`；迁移落地必须满足
  `docs/EFE_MIGRATION_PLAN.md` §9 的 DoD（判据逐字转写、nop 必失败、
  参考解可通过、三设定映射明确）。

永久排除的执行边界记录在 `data/efe/exclusions.yaml`，并由
`tools/check_efe_execution_scope.py` 校验：排除任务不得出现在
`configs/tasks/efe/`、`data/suites/efe_*.yaml` 或知识库的
任何区域；它们只在 `exclusions.yaml` 与门禁报告中保留记录。

## 5. 门禁命令

```bash
uv run python tools/build_efe_registry.py
uv run python tools/audit_efe_embodiments.py
uv run python tools/audit_efe_embodiments.py --check
uv run python tools/check_efe_execution_scope.py --check
```

新增套件到批次时，必须先在 `robots.yaml` 登记每台机器人的 `kinds`，再在
`data/efe/embodiment_gate.yaml` 写 `expected_tests` 与 `decision`；任何
套件事实漂移都会让 `--check` 失败。
