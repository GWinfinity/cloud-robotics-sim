# freefall_genesis

freefall 式流式 VLM agent 闭环的 Genesis 移植：**相机帧进、一行一命令出、
安全门逐条过、dry-run 默认**。

架构移植自 [`walidboulanouar/freefall`](https://github.com/walidboulanouar/freefall)
（MIT，OpenAI Skydive 的开源对标）。命令语汇、安全规则、观察/执行端全部为
机器人语义重写；freefall 的领域无关组件逐字 vendor 在 `core/vendor/`
（出处与边界见 `core/vendor/ORIGIN.md`）。

## 结构

```
core/freefall_genesis/
  grammar.py   机器人命令语法 + 增量行解析器（一行一命令，宽容模型输出）
  gate.py      四层安全门：硬拒绝 → 必须确认 → decider 风险评分 → 标签兜底；
               autonomous 模式把 confirm 视为 deny（评测用）
  loop.py      Brain 循环：planner 流 → 解析 → 安全门 → 执行端；逐动作遥测；
               sink 的 ArmError 记为 deny（门后的第二道防线）
  observe.py   Genesis 相机 → vendor Frame（ChangeGate 变化帧过滤 +
               inspect 按物体 AABB 投影裁剪）
  actuate.py   执行端协议 + DryRunSink（默认，不驱动任何执行器）
  arm.py       GenesisArmSink live sink：move/grip 直控 + pick/place 顶抓
               原语（工作空间边界 + 关节限位 clip + 持物状态机）
  openai_compatible.py  stdlib 流式 provider（chat.completions + SSE；
               dashscope(Qwen-VL)/moonshot(Kimi)/openrouter/openai/deepseek
               预设；deepseek_flash() = deepseek-v4.1-flash 视觉版 +
               关 thinking）
  host.py      EpisodeHost：任务文本 + provider → 一次评测 episode
  vendor/      freefall Tier-1 vendor（types/clock/redact/telemetry/
               capture_gate/providers base+fake），MIT
tests/         全部离线：fake provider / duck-typed fake camera / FakeArm
```

## 安全模型

- `dry_run` 默认：执行端只记录。live 执行经 `GenesisArmSink`（duck-typed，
  不依赖 uni-robot-agent），其工作空间边界、关节限位 clip、持物状态机是
  安全门之后的第二道防线。
- deny（未知物体、非有限数、单步 >0.5m、自放置、解析错误）立即终止
  episode 并记录原因。
- 自治评测（`autonomous=True`）下高风险动作（放到非容器、风险标签物体、
  decider 风险 ≥0.8）判 deny——与 freefall 的"请人确认"语义解耦。
- 硬规则不可被低分覆盖；decider 失败自动走离线启发式。

## 验证状态

- `tests/` 59 条全离线单测：grammar/gate/loop 行为、流式逐行执行、deny 终止、
  自治降级、遥测落盘、inspect 投影裁剪、provider SSE 解析（假传输）、
  arm sink 原语序列与工作空间拒绝、live sink 全闭环。
- 真实 Genesis 链路（ESEnv-2k usdz 加载 + 相机渲染）以手动冒烟脚本验证
  （2026-12-16，`11_dining_room_v08.usdz`：429 entities 加载成功、960×540
  渲染出帧）；仓库 CI 不做真实 GL 渲染（1.5.1 Windows 退出期 pyglet 崩溃，
  见 AGENTS.md），真实渲染闭环在 Linux/K8s 执行。

## P2：EFE 评测对接（2026-12-16 落地）

- **任务族** `efe_freefall`（`src/cloud_robotics_sim/runtime/efe.py`）：桌面放杯
  判据 `freefall_pick_place_verdict`（坐盘 + 稳定窗口）经
  `info['freefall_verdict_pass']` nop-safe 发布，走统一 `EfeVerdictCondition`。
- **判据对齐**：标准 runner（`configs/tasks/efe/freefall/freefall-pick-place-i00.yaml`
  → nop 门 `tests/efe/test_freefall_nop.py` + 引擎冒烟 `test_freefall_smoke.py`）
  与本插件的 VLM harness（`tools/run_freefall_vlm_eval.py`）共享同一判据函数。
- **harness**：`--provider fake|deepseek|qwen|kimi`、`--live` 经 GenesisArmSink
  真实下发；KEY 经环境变量注入。K8s：`deploy/kubernetes/freefall-vlm-eval-job.yaml`
  （Secret 注入 DEEPSEEK_API_KEY）。
- 套件登记：`data/suites/efe_freefall.yaml` + `data/efe/suites/freefall.yaml` +
  suite-matrix 行；`tools/efe_census.py --check` 已对齐（32 套件 / 914 任务）。

### Known limitation（2026-12-16 记录，遵循 AGENTS.md 不开无底洞原则）

`--live` 物理放置精度：PD gains 修复后臂跟踪到位（`robot.reset()` 应用延迟增益，
FrankaPanda 的 spawn 期实体未建、增益本应在首次 reset 下发），但粘抓传送与
夹爪接触的相互作用在抓取下探阶段可能穿模（观测：脚本 oracle 闭环中杯子被
抛穿地板）。评测协议与判据不受影响——verdict 如实反映世界状态；残余问题属
引擎级操作保真度调参（抓取相接触/传送时序），按平台北极星记 known limitation，
不在评测套件内开洞。harness 默认 DryRunSink（规划路径完整可测），`--live`
标记为实验性。
