# 从当前项目 → 追平并超越 RoboWits 的差距分析与追赶计划

> 评估日期：2026-11-16
> 对标对象：RoboWits（arXiv 2605.30326，UMass Amherst / Princeton / Stanford / CMU，NeurIPS 2026 Evaluations & Datasets Track）
> 前置文档：`docs/ROBOTWIN_TO_ROBODOJO_GAP_ANALYSIS.md`（RoboDojo 对标，本文沿用其口径与部分共用地基评估）

## 一、RoboWits 是什么

RoboWits 是**双臂桌面操作的"认知推理"基准**：考察策略在场景被"做小手脚"
（原解法被封堵、出现看着有用其实没用的 deceptive 物体、干扰物 clutter）后的
推理、创造性用工具与抗干扰能力。它跑在 Genesis World 1.3.1 上（本项目用
1.4.6，引擎层是我们的上游而非差距）。

核心机制：

- **任务族**：30 个种子任务 × 平均 ~7 个变异 ≈ 230 个任务，难度 1–5 分级；
  三类推理维度——几何（geometry）、材料（material）、装配（assembly）。
- **多智能体 LLM 生成管线**：5 个 agent（种子生成、验证、metric 生成、变异、
  场景生成），verifier 带 3 轮反馈修正，任务池采样防重复。
- **三种变异算子**：
  - *Pivot*：堵死原解法（如把容器固定到桌面），引入启用新解法的物体
    （如长柄勺），推动解法多样性；
  - *Trap*：注入"陷阱物体"——看似有用但因尺寸不匹配 / 固定 / 够不着 /
    材料属性出乎意料（如软板假杠杆）而实际无效，制造欺骗性失败模式；
  - *Add*：加入干扰物提升杂乱度，主要增加执行难度。
- **metric 摊销**：二值成功 + 连续 progress score；LLM 对着预定义的 simulator
  状态查询 API 生成可执行 metric 代码；所有变异共享种子 metric——人工只需
  审核 30 个脚本即可覆盖全部 230 个任务。
- **评测协议**：每种子任务 50 回合、每变异 20 回合，物体位姿随机，3 次独立
  重复报标准误；RoboWits-10 轻量子集；失败行为分类学（人工标注 100 个失败
  回合）。
- **效度验证**：3 人遥操作可解性研究（60 任务全部可解、无捷径、难度分
  认同）；难度分与实测 SR 的 Pearson 相关 r=−0.55。
- **基线**：ACT / π0 / π0.5 微调（各 50 条种子 demo）、Astra-Policy 零样本、
  oracle 状态 VLM planner（closed-loop 比 open-loop 高 27–29 个百分点）。

## 二、逐项差距

| 维度 | RoboWits | 当前项目（2026-11） | 差距 |
|---|---|---|---|
| 任务规模 | 30 种子 × ~7 变异 ≈ 230，难度分级 | 2 个原生任务（schema v1） | 数量差两个数量级 |
| 任务设计哲学 | 推理中心（解空间被封堵/欺骗） | 技能中心（抓取-放置-堆叠） | 理念层面 |
| 变异机制 | Pivot / Trap / Add 结构化算子 | `core/domain_rand.py` 参数级随机化 | 无"封堵解法"的算子 |
| 任务生成 | 5-agent LLM 管线 + verifier 反馈 | 手工写 YAML；seed_search 仅配置空间 | 无 LLM 创作/验证管线 |
| 评测 metric | 成功 + progress score，LLM 生成可执行代码，按种子摊销 | `core/success.py` 布尔条件 | 无进度分与摊销机制 |
| 评测协议 | 50/20 回合、3 次重复 SE、lite 子集、失败分类学 | `core/benchmark.py` 有 seeds×episodes 雏形 | 协议完整度 |
| 基线与数据 | VLA 微调基线、50 条遥操作 demo、oracle planner | 无策略基线、teleop 插件有雏形 | 基线生态为零 |
| 效度验证 | 遥操作可解性研究、难度效度 r=−0.55 | 无 | 方法论 |
| 资产标注 | 带 affordance/材料的任务级物体语义 | 129/139 类资产、0 任务级标注 | 共用地基（与 RoboDojo 线共用） |

已有的相对优势（追平时必须保住）：Genesis 1.4.6（比对方新一个 major）、
可微 solver（thermal/acoustics/joule）、MPM 柔体、5 本体资产管线、插件架构
与 A/B 框架、云原生/k8s 部署、GB 标准安全联锁。

## 三、追赶计划（软件实现切片）

实现位置与对应关系：

| Phase | 交付物 | 位置 |
|---|---|---|
| P1 任务规格 schema v2 | `ReasoningTaskSpec`（指令/物体角色/metric 绑定/难度/变异谱系），可编译为 schema v1 执行配置 | `src/cloud_robotics_sim/core/reasoning_task.py` |
| P2a 资产标注层 | affordance/材料/功能部件/成功区标注库 | `src/cloud_robotics_sim/core/asset_annotation.py` |
| P2b 变异算子 | Pivot / Trap / Add，目标+metric 不变式校验，难度增量 | `src/cloud_robotics_sim/core/task_mutation.py` |
| P3a LLM 生成管线 | 5-agent 管线（prompt 构造/响应解析纯函数化，LLM client 可注入可 mock） | `plugins/agents/robowits_gen/` |
| P3b metric 框架 | simulator 状态查询 API 协议 + LLM metric 代码沙箱 + 按种子摊销 | `src/cloud_robotics_sim/core/metric_gen.py` |
| P4 评测协议 | SR+PS 聚合、标准误、lite 子集、seed→mutation 掉分、失败行为分类学 | `src/cloud_robotics_sim/core/eval_protocol.py` |
| P5 效度验证 | 遥操作可解性聚合、难度认同、难度-SR 相关 | `src/cloud_robotics_sim/core/validity.py` |
| 示例与文档 | reasoning smoke suite、基准协议文档 | `data/suites/reasoning_smoke.yaml`、`docs/ROBOWITS_BENCHMARK.md` |

硬性前置（代码之外）：GPU/CUDA 环境解锁（M4 渲染标定、M6 吞吐、cuRobo 端到端
依旧 blocked）。~~RoboWits 代码/数据许可确认~~ **已确认（2026-11-17）**：其
GitHub 仓库为 MIT 协议（UMass-Embodied-AGI/RoboWits），任务定义可移植到 1.4.6
作为冷启动；注意 HuggingFace 上的 demo 数据集与其 BlenderKit 第三方资产不随
MIT 覆盖，场景资产须用本项目资产库重绑。真机验证不在本期范围。

工作量估算（沿用 RoboDojo 分析口径，1 熟练工程师）：P1 2–3 人周，P2 4–8，
P3 5–8，P4 3–5，P5 2–3，合计约 16–27 人周可完成**软件侧追平**；另需 GPU 前置
2–4 人周。加上任务族的实际内容生产（30 种子 × 审核与遥操作验证），总计与
RoboDojo 线合并后约 4–6 个月（2–3 人团队）。

## 四、超越的抓手（复刻之外）

1. **材料/柔体推理维度**——RoboWits 的"软杠杆"陷阱只是参数把戏；本项目
   Genesis MPM 原生，可做真正的材料推理任务族（刚柔、可破碎、液体浮力），
   差异化最大。
2. **云原生弹性评测**——suite 直接跑成 k8s 分片作业 + 聚合 leaderboard
   （`deploy/kubernetes` 有底子），RoboWits 是本地 eval。
3. **生成规模**——对方半人工策展 230 个任务；管线扎实后我们可以
   "生成 1000 个、审核 100 个"。
4. **难度自动标定**——用 verifier 打分的难度分 + 实测 SR 在线校准
   （对标其 r=−0.55 效度结果，做到可迭代）。
