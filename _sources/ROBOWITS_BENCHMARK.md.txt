# RoboWits-风格推理基准协议（本项目实现）

> 实现状态对应 `docs/ROBOWITS_GAP_ANALYSIS.md` 的 Phase 1–5。
> 对标对象：[RoboWits](https://umass-embodied-agi.github.io/RoboWits/)
> （arXiv 2605.30326，NeurIPS 2026）。本文档描述本仓库软件的基准协议：
> 任务族结构、生成管线、metric 摊销、评测协议与效度门槛。

## 1. 任务族结构（schema v2，`core/reasoning_task.py`）

任务 = `(id, instruction, category, objects[role], success, difficulty 1-5,
family_id, mutation)`。object role ∈ `target / tool / container / obstacle /
trap / distractor / goal_region`；category ∈ `geometry / material / assembly`。

**家族不变式**（`check_family_metric_invariant` 强制）：

- 种子任务 `family_id == id`、无 mutation 谱系；
- 所有变异共享种子的 `instruction` 与 `success` 块——goal 不变、metric 摊销；
- 变异带谱系记录 `(parent, type: pivot|trap|add, rationale)` 与
  blocked/enabled solutions 审计轨迹。

编译执行：`ReasoningTaskSpec.to_task_config_dict()` 输出 schema v1 配置，
直接走 `core/task_loader` + `core/benchmark` 现有执行栈；编译产物默认携带
`simulation: {headless: true, device: cpu}`（确定性优先，GPU 用户可在 v2
YAML 的 `simulation:` 块覆盖，键必须是 `ComposerConfig` 字段）。
`tools/compile_reasoning_tasks.py` 批量编译整个 suite。

## 2. 生成管线（`plugins/agents/robowits_gen`）

5 个 agent 角色，LLM 经注入的 `LLMClient` 协议访问（插件**不自带网络客户端**）：

| Agent | 职责 | 兜底/校验 |
|---|---|---|
| SeedTaskGenerator | 按 brief 产出种子任务 JSON | `parse_reasoning_task` 结构校验，失败反馈重试 |
| TaskVerifier | 可行性/可仿真性/推理必要性 + 难度分 | ≤3 轮修正（`MAX_REFINE_ROUNDS`），仍失败即 `SeedVerificationError` |
| MetricGenerator | 生成 `success`/`progress` 两个函数 | `MetricSandbox` AST 白名单编译，恶意代码拦截 |
| SceneGenerator | workspace 内物体布局 | 越界即打回重提（≤3 轮） |
| TaskMutator | 提出 Pivot/Trap/Add 参数 | 结构化算子执行，参数非法回退默认值 |

变异算子（`core/task_mutation.py`）保证：goal/metric 不变、family 继承、
难度只升（cap 5）、同一任务同一策略最多应用 2 次
（`MutationTree.can_apply`）。资产语义来自标注层
（`core/asset_annotation.py`：affordance 受控词表、功能部件、材料类别）。

## 3. Metric 摊销（`core/metric_gen.py`）

- 每个家族**只生成一次** metric（`MetricFamily`），全部成员共享；
  人工审核面 = 种子数，任务面 = 种子数 × (1 + 变异数)。
- metric 代码运行在受限沙箱：仅可调用预定义 `api` 状态查询方法
  （`get_pos / get_quat / is_fixed / is_in_region / distance / contact /
  above / upright`）与白名单数学函数；无 import / I/O / dunder。
- 双指标：二值 `success(api)` + 连续 `progress(api) ∈ [0,1]`。
- `default_progress_metric()` 为 v1 `distance_threshold` 成功块提供
  通用进度分兜底，等待管线生成任务专用分数。

## 4. 评测协议（`core/eval_protocol.py`）

默认对齐 RoboWits：`EvalProtocol(seed_trials=50, mutation_trials=20, runs=3)`。

- 评测 seed 由任务 id 的 FNV-1a 哈希派生（`episode_seeds`），无需中央
  注册即可复现；同一 seed 的布局采样走 `task_loader.sample_layout`。
- 聚合报告：`SR ± SE`（二项标准误）、`PS ± SE`（均值标准误），按任务 /
  mutation 类型 / category / 难度分层；家族级 `seed_to_mutation_drop`
  量化鲁棒性；难度-SR Pearson 相关（RoboWits 报告 r=−0.55）。
- 失败行为分类学（6 类）：`strategy_transfer_failure / trap_fall /
  distraction / stuck_loop / execution_error / timeout`；`FAIL_STAGE_TO_BEHAVIOR`
  提供从抓取流水线 `FAIL_STAGES` 的粗映射。
- 轻量子集：`select_lite_subset`（RoboWits-10 风格）按 category 轮转
  选代表家族，每族取种子 + 优先不同策略的变异。

## 5. 效度门槛（`core/validity.py`）

发布闸门 `validate_suite`（对齐 RoboWits 的遥操作验证研究）：

- **可解性**：每任务 100% 标注者可遥操作解出（`trials_to_solve ≤
  attempt_limit`，None = 未解出）；
- **无捷径**：标注者对 "task free of shortcuts" 的认同率 ≥ 2/3；
- **难度认同**：难度分认同率 ≥ 1/2；
- 无遥操作记录的任务直接判失败——未验证不发版。
- `difficulty_calibration`：难度分 vs 实测 SR 的相关与分层 SR 表。

## 6. 快速开始

```bash
# 编译示例推理 suite 为可执行 v1 配置
python tools/compile_reasoning_tasks.py \
    --suite data/suites/reasoning_smoke.yaml --out outputs/reasoning_smoke_v1

# 运行评测（现有 benchmark 栈，GPU 前置见 docs/ROBOWITS_GAP_ANALYSIS.md）
python -m cloud_robotics_sim --suite outputs/reasoning_smoke_v1/...

# 离线测试（全部无网络/GPU）
pytest tests/core/test_reasoning_task.py tests/core/test_asset_annotation.py \
    tests/core/test_task_mutation.py tests/core/test_metric_gen.py \
    tests/core/test_eval_protocol.py tests/core/test_validity.py
pytest plugins/agents/robowits_gen/tests
```

## 7. 与 RoboWits 的差异说明

- 引擎：对方 Genesis 1.3.1，本实现 1.4.6（经 `genesis_compat`）。
- metric 本体：对方全部由 LLM 生成可执行代码；我们保留 v1 配置式
  success 块作为执行栈底座，代码 metric 叠加提供 progress score。
- 效度研究：对方已做完人工研究；本实现提供研究数据聚合与发版闸门，
  研究执行（遥操作前端）依赖 `plugins/teleop`，属 GPU/硬件前置工作。
