# 可交互世界构建与端云协同实施计划

> 制定日期：2026-12-19
> 状态：实施中（PR-1、PR-2、PR-3 已提交；PR-4 已在工作区实施、待提交，见 §10.7；PR-5 及后续阶段尚未实施）
> 对标对象：[NeoWorld-3 项目页 `#scene-demo`](https://neoworldproject.github.io/Studio/#scene-demo)、[论文 v2（arXiv:2610.27690v2）](https://arxiv.org/html/2610.27690v2)、[NeoWorldStudio 仓库（当前仅文档）](https://github.com/NeoWorldProject/NeoWorldStudio)、[NeoWorld-10K ModelScope 数据页](https://modelscope.cn/datasets/Doxi-AI/NeoWorld-10K)
> 北极星约束（继承 `AGENTS.md` 2026-12-03 定调）：**世界构建与端云协同是为平台的云端并行训练、评测判据、任务生态与 sim2real 服务的上游供给与下游落地能力，不替代平台本体，不做无底洞式单场景攻坚。**

---

## 目录

1. 总体判断与六点的内在关系（含非目标）
2. 已核实的仓库现状：可复用资产与必须先处理的坑（C1–C21）
3. 端云协同架构：边界、职责与数据流（含五条铁律与全链路职责总表）
4. 核心数据契约与目录结构（`ProgramAST`、参数来源、坐标约定、`AssetBundle` / `WorldBundle` / `SkillBundle`）
5. 六条工作流详细实施计划（WS1–WS6 章节顺序与六点一一对应）：
   - WS1 从观测直接生成“可交互世界”的上游入口（含 `SceneReconBench` 基准口径）
   - WS2 结构推理与数值拟合解耦 + 快速批量张量 twin（`S, θ, T` + CEM）
   - WS3 多智能体分治、写入作用域隔离、证据仲裁与事务回滚
   - WS4 可交付资产标准与几何/关节/物理准入门（实施排期提前到 Phase 1）
   - WS5 Real-Sim-Real：物理预演、局部重定位、柔顺接触与安全端侧运行时
   - WS6 作品呈现、交互式证据产品、文档与打包卫生
6. 云端基础设施改造方案（队列可靠投递、ArtifactStore、队列拓扑与 KEDA、镜像与缓存）
7. 分阶段路线图、价值前置与止损线（Phase 0–5、G0–G5、止损线）
8. 测试、CI 与工程规范落地方案
9. 安全、合规与知识产权清单
10. 启动执行建议与待用户拍板事项（Q1–Q5、首批 PR 切分）

---

## 1. 总体判断与六点的内在关系

NeoWorld-3 领先的六点并不是六个互不相干的功能，而是一条首尾相接的流水线：

```text
观测 / 外部资产 (WS1, WS4)
  -> 统一资产包与物理准入 (WS4)
  -> 场景程序 AST + 快速批量参数/位姿拟合 (WS2)
  -> 作用域受控的多智能体修改、证据仲裁与事务回滚 (WS3)
  -> 物理预演（真判据判分）与任务/策略生成 (WS5 云侧)
  -> 端侧局部定位、柔顺执行与安全联锁 (WS5 端侧)
  -> 执行轨迹与失败证据回流云侧、再生成新版本 bundle (WS3/WS5 回流)
贯穿始终：可交互、可审计的证据展示与文档/打包卫生 (WS6)
```

本平台不应照抄 NeoWorld 的重型实现（Blender + 张量 twin + Isaac batch + MuJoCo 四套栈、单场景平均约 4.8 小时 / 1,085 次模型调用、闭源前沿模型强绑定）。本计划的核心策略是**用自己的长板换一种更干净的架构实现同等甚至更强的闭环**：

1. **用平台原生 Genesis 做验收，而不是另建一套与运行时脱节的物理判官。** NeoWorld 的几何 twin、Isaac 物理修正与 MuJoCo 部署分属不同系统，跨引擎一致性要靠额外 parity 检查维持；我们的“所拟合即所仿真、所验收即所训练”直接收敛在 Genesis 上。
2. **用自己的评测与判据长板给“世界重建”出考题、打分。** NeoWorld 只有 9 个 RoboCasa365 场景做重建评测、4 个桌面任务做真机演示；我们有 EFE 编译范式（事实源 → 世界包 → 判据 → schema 任务配置 → nop/smoke/oracle 门禁）、统一 `EfeVerdictCondition` 判据入口（`src/cloud_robotics_sim/core/success.py:2999`）和 `core/task_mutation.py` 的不变量变异。重建出的场景直接编译成平台 schema v1 任务与 EFE 判据可执行的对象，这是我们的差异化。
3. **用并行批量与云端弹性调度摊薄成本。** NeoWorld 每场景串行/半串行跑 6 轮约 1,085 次模型调用；我们把 CEM 候选参数/位姿、资产 Genesis rollout、域随机化（DR）任务预演、PPO 训练全部放进批量张量与 K8s/KEDA 弹性队列里并行。多智能体 LLM 只负责它擅长的离散结构提案，且默认“1 轮主构建 + 仅对客观违约节点定向修复”，不默认跑昂贵多轮全量自评。
4. **用端云分工绕开它的两个真机软肋：4.8 小时离线重建延迟与“zero-shot”口径争议。** 云端做重的、异步的、可花分钟到小时的世界构建和策略/任务预演；端侧只做毫秒到百毫秒级的局部目标位姿重对齐、导纳/柔顺接触控制和安全联锁。真机评测报告把 `sim-only`（零真机预调）与 `sim+real-cal`（披露真机预调回合数与操作员提示次数）分开列示，绝不混称 `zero-shot`。
5. **把可信审计文化延伸到资产与世界构建。** NeoWorld 把 1,324 个 v0.1 实例放进名为 `NeoWorld-10K` 的叙事里、把运动学 viewer 与物理仿真在 README 里区分但网页标题偏向仿真就绪；我们延续 `docs/efe/known-gaps.md` 的显式状态传统：每个参数、每个碰撞体、每个关节限位、每个资产的准入结果都带来源标签（`measured` / `fitted` / `assumed` / `catalog`）和可重放验证报告，未过准入门的一律显式失败或进复核队列，绝不静默通过。

### 1.1 非目标（明确不做）

- 不复制“任意 Python 源码在引擎主进程里 `exec` + Blender `bpy` 自由改写”的 agent 模式；几何与任务程序均采用**可序列化、可静态校验的 AST**。
- 不在第一版追求任意有机曲面、软体、布料、流体的从图像重建；流体/软体 solver 与引擎接触深水区遵守 `AGENTS.md` 已有边界，记 limitation，不开无底洞。
- 不把递归自我改进（RSI）做成运行时自修改 harness 或安全门。可选的工具 helper 沉淀只允许离线、版本化、经单元测试与人工审核的纯函数入库。
- 不在端侧实时控制回路内调用云端 RPC、LLM/VLM 大模型或在线重装几何。
- 不在测试或默认代码路径里隐式联网、隐式下载大资产、访问生产服务；真机 live 写操作永不作为默认路径。

---

## 2. 已核实的仓库现状：可复用资产与必须先处理的坑

本节全部条目均已在 2026-12-19 对照工作区代码核实。标注“拟新增”的路径在计划实施前尚不存在。

### 2.1 可直接复用的长板

| 现有模块（已存在） | 已核实能力 | 在本计划中的复用位置 |
|---|---|---|
| `src/cloud_robotics_sim/core/vectorized.py`、`core/vec_tasks.py`、`core/vec_rsl_rl.py` | 单 `gs.Scene` `build(n_envs=...)` 批量环境、GPU 常驻 torch 张量 `VecTask`、rsl-rl PPO 适配（处理 truncation `time_outs`、显式 auto-reset、`episode_length_buf`） | WS5 云端大规模 DR 任务预演与 specialist RL 训练；WS6 并行规模英雄演示 |
| `src/cloud_robotics_sim/core/success.py`、`runtime/efe.py`、`core/task_loader.py`、`tools/compile_efe_suite.py` | 统一谓词与 `EfeVerdictCondition`、schema v1 任务配置、EFE 世界编译与 nop/smoke/oracle 门禁范式 | WS1/WS5 把重建世界编译成平台标准任务并用真判据判分；WS6 展示判据级 X-Ray |
| `src/cloud_robotics_sim/core/task_mutation.py`、`core/asset_annotation.py`、`core/metric_gen.py`（**当前仅本地未跟踪文件，见 C19**） | 本地代码中有 `pivot` / `trap` / `add` 任务变异与 family 不变量；`affordances`（含 `containable`）、`opening_size` 等功能标注；`MetricSandbox` AST allow-list 先例 | 这些是候选复用点，正式入库前不得成为干净 checkout 的硬依赖；WS4 用 affordance 做容器开口物理测试，WS2/WS3 核心 AST 校验保持自包含 |
| `plugins/scenes/wfc_scenes/`、`tools/build_p1_assets.py`、`tools/build_p2_assets.py`、`tools/build_home_dynamics_assets.py` | 规则化中式户型无限生成并可 build 进 Genesis（CI 白名单内）；参数化 URDF 家具生成（`compose_urdf`、`write_urdf_class`） | WS1 零外部资产、零网络的合成 ground-truth 场景基准；WS5 布局多样性来源 |
| `src/cloud_robotics_sim/robotwin/object_library.py`、`datagen/{specs,episodes,render,writer}.py` | 对象库同时支持 `glb` 刚体与 `mobility.urdf` 关节两种布局；确定性 `EpisodeGenerator`（支持分片 stride）、多相机 `GenesisEpisodeRenderer`、可断点续写的 `DatasetWriter` | WS1/WS4 外部与自产 URDF 资产接入现有数据/合成观测链；WS3 快照续跑思想参考 `DatasetWriter` |
| `src/cloud_robotics_sim/robotwin/seed_search.py`、`robotwin/curobo_planner.py` | `batched_seed_search`（`seed_search.py:69`，批量 seed rollout 收集 success mask）；`HierarchicalCuRoboPlanner`（`curobo_planner.py:158`）、`plan_to_ee_pose`（:252）、`plan_with_fallback`（:300） | WS5 抓取/轨迹候选批量动力学校验与运动规划降级链 |
| `src/cloud_robotics_sim/backend/base.py`、`backends/genesis_backend.py`、`utils/genesis_compat.py` | 后端 ABC（含 `get_contacts(..., envs_idx=...)`、`CameraBackend.render(rgb, depth, segmentation)`、`RendererBackend.render` 返回 `RenderOutput`）；Genesis 兼容初始化与接触辅助（`compute_total_impulse`、`check_joint_stuck` 等） | WS1 合成多视角 RGB-D/分割观测接口；WS5 物理接触判据与力/力矩封装 |
| `plugins/solvers/qd_rbd/`、`plugins/solvers/qd_ik/`（均在 CI 白名单） | `qd_rbd` 批量 FK/RNEA/ABA（`q/v/a` 为 `(B, nv)`，支持 `fext` 外力）；`qd_ik` 批量 ADMM IK（含关节限位、地板、球模型自碰撞约束） | `qd_rbd` 用于云端批量关节 sweep 位姿计算与端侧重力/动力学补偿；`qd_ik` 用于云端多起点批量 IK 候选生成（不用于单点低延迟硬实时环） |
| Genesis 1.6.0 直接依赖中的 `coacd`、`mujoco`、`zstandard`（本机 `.venv` 已安装） | `coacd.run_coacd(mesh, threshold=..., max_convex_hull=..., max_ch_vertex=..., seed=0, ...)` 自带 `seed` 参数；`zstandard` 可压缩 bundle 包 | WS4 无需新增凸分解依赖即可做确定性 CoACD；制品包可用 `.tar.zst` |
| `plugins/sim2real/deploy_drift/core/export.py`、`harness.py`（CI 白名单内） | `export_onnx`（legacy exporter、动态 batch、opset 17，默认输入输出名 `"state"`/`"out"`）、`quantize_dynamic_int8`、`OrtOperator`、`drift` | WS5 云端训练策略导出 ONNX → INT8 量化 → drift 指标筛查 → 端侧纯 ONNX Runtime 推理（端侧免装训练栈） |
| `src/cloud_robotics_sim/devices/base.py`、`faults.py`、`mcp_adapter.py` | `WritePrimitive` / `ReadPrimitive` 声明、`SafetyViolationError`、写值边界校验；故障注入（`SensorDrift`、`SensorStuck` 等）；MCP 适配器模式 | WS5 端侧所有真机/仿真臂写命令统一经 `WritePrimitive` 语义校验；WS5 联锁故障注入测试；WS3 工具错误信封格式 |
| `src/cloud_robotics_sim/runtime/agent_hub.py`、`plugins/agents/robowits_gen/llm.py`（后者**当前未跟踪，见 C19**）、`freefall_genesis/.../gate.py` | 已有 MCP 风格 `list_tools`/`call_tool`/`serve_stdio`；本地候选 `LLMClient` Protocol 与脚本耗尽即报错的 `MockLLMClient`；命令级四层 `SafetyGate` | WS3 复用已跟踪的 MCP 约定，并在核心包自含 `LLMClient`/mock；`robowits_gen` 正式入库后再替换兼容实现；`freefall` 风险确认语义供任务状态机参考 |
| `tools/build_asset_manifest.py`（已有测试 `tests/tools/test_build_asset_manifest.py`） | 资产许可证登记与 `--check` 门；`ALLOWED_LICENSES` 已含 `CC-BY-4.0` | WS1/WS4 外部资产（含 CC BY 4.0 数据）直接过现有许可证审计，零新增合规框架 |
| `scripts/expand_object_library.py`、`tools/import_generated_objects.py` | staging → 导入 → 每块独立子进程 Genesis smoke（防显存累积、分 chunk）→ 可选抓取验证 → `report.json`/`report.md`；导入 provenance 字段（`generator`/`license`/`source`/`source_url`/`author`） | WS1/WS4 扩展出 `articulated` 导入分支，沿用子进程分块与报告格式，不另造入库流水线 |
| `src/cloud_robotics_sim/asset_gen/base.py` | `validate_url`（https-only、禁 userinfo、默认禁非公网解析地址、主机 allowlist）与带 `max_bytes` 上限的下载器 | WS5 bundle HTTPS 下载与 WS1 资产下载复用 URL/大小防护（提炼共享网络工具或显式调用，不重复造 SSRF 防护） |

### 2.2 已核实、会在实施中直接踩到的坑（必须列入前置修复）

| # | 位置 | 核实到的问题 | 计划处理（所属阶段） |
|---|---|---|---|
| C1 | `pyproject.toml:196-198` | wheel 只打包 `where = ["src"]`；`plugins/` 无 `__init__.py`（靠仓库根目录命名空间包与插件加载器导入）。pip 安装用户默认拿不到 `plugins/` 下目录 | **核心契约、几何 AST、twin、包格式、端侧运行时全部放 `src/cloud_robotics_sim/` 下随 wheel 分发**；外部模型/VLM/硬件 SDK 适配器做可选插件或 extra（Phase 0） |
| C2 | `src/cloud_robotics_sim/runtime/queue_worker.py:111-113,216,220,251-259` | `_TASK_HANDLERS` 只有 `"patent"`；`BRPOP` 弹出即删除，worker 崩溃丢任务；结果 `RPUSH` 到 Redis JSON 列表（大文件会撑爆 Redis，小结果也会无界累积）；SIGTERM 只置标志位，不中断正在跑的超长任务也不做任务租约移交；启动日志直接打印完整 `redis_url`，会把 URL 中的密码写进日志 | Phase 0 改造 handler 注册表、`ArtifactStore` 大对象外链、processing list + lease/ack/重试/DLQ、结果保留策略与幂等键；日志只保留脱敏后的 host/db 并加 secret 不出现断言；保留 `patent` 与现有测试契约兼容（见第 6.1 节） |
| C3 | `Dockerfile:24-28,69,85,89,95-107`；`deploy/kubernetes/sim-worker-gpu.yaml:76-77`；`docs/guides/kubernetes.md:55-58` | 镜像默认 `PYTHON_VERSION=3.11`（项目要求 `>=3.12`），且默认 Ubuntu 22.04 系统源并不直接提供 `python3.12`，**只改 ARG 会让 apt 构建失败**；GPU 示例仍是 CUDA 12.1 runtime，而 lock 走 cu128；构建工具 `uv` 未 pin；只 `uv sync --extra dev`（容器内无 `redis`，也无 `fracture` 等可选 extra）；`uv sync` 后再跑 `install_torch.py` overlay 轮子存在重解析/版本漂移风险；worker 仍注入遗留 `TAICHI_ARCH` | Phase 0 选用 Ubuntu 24.04 系统 Python 3.12 或 uv managed Python 3.12（GPU 22.04 base 也能用），同步校准 CUDA runtime/cu128；固定并记录 uv 构建版本；按 target 烘入明确 extras、统一 torch 轮子来源并加镜像内 `uv pip check` 与 import 冒烟门；清理/注释遗留环境变量 |
| C4 | `src/cloud_robotics_sim/robotwin/object_library.py:144-170, 185-188, 214-252, 279-304` | `instance_indices()` 只 glob 类根目录 `model_data*.json`，对 URDF 布局返回 `[]`；且 `class_kind`（:158）、`instance_count`（:170）、`get_instance`（:185）都用 `if instance_indices(...)` 判布局；`_get_urdf_instance` 把入参 `index` 当子目录位置下标、返回的 `ObjectInstance.index` 却用 `int(sub.name)`（子目录名非连续整数时二者错位）。URDF 分支 `spawn_in_scene` 还忽略 `quat`、硬编码 `fixed=False`、只用 `scale[0]`；有 `bounding_box.json` 时走 `normalize_scale`，>0.35 m 的家具会被自动缩到 0.20 m | 保持 `instance_indices()` 旧语义兼容现有 GLB 调用方，新增统一的 `available_instance_indices()` 供 smoke 等全布局遍历使用；修 `_get_urdf_instance` 使入参 `index` 与返回 `ObjectInstance.index` 始终按子目录数值名匹配（而非位置下标）；URDF 分支支持 `quat`、显式 `fixed`、`keep_scale=True` 跳过缩小，非均匀 `scale` 显式抛 `ValueError`；补回归测试（Phase 1 前置） |
| C5 | `scripts/smoke_imported_objects.py:43-79` | 第 43 行只取 `lib.instance_indices(...)`。对 URDF 类返回 `[]`，第 58 行循环 0 次，初始 `ok=True` 导致**零实例被测试也打印 `SUCCESS` 并退出码 0** | Phase 1 必修：改用 C4 新增的全布局实例枚举接口 `available_instance_indices`，断言“发现实例数 > 0 且实际测试实例数 == 发现数”；新增反真空通过测试（空类必须失败） |
| C6 | `tools/build_asset_manifest.py:107-109`、`src/cloud_robotics_sim/robotwin/object_library.py:218-246` | URDF 实例目录必须是**纯数字名**（`sub.name.isdigit()`），否则许可证审计与 `get_instance` 都漏掉该实例 | 兼容导出布局固定用递增数字子目录（如 `0000` 或 `0`，`int(sub.name)` 一致），原始字符串 `object_id` 写进 `model_data.json` 与 `metadata`；长期同时提供 canonical `AssetRegistry` 不再依赖目录名编码（Phase 1） |
| C7 | `plugins/predictors/articulation_gen/core/export_urdf.py:12-14,38-55,85-100,129`；`plugins/predictors/articulation_gen/README.md:101-108`；`plugins/predictors/articulation_gen/core/verify.py:218-230` | collision 恒为 AABB `<box>`；COM 取 AABB 中心、惯量非对角线写 0、质量默认 1.0 kg；effort/velocity 硬编码 `50` / `2`；仅竖直铰链与滑轨；`GenesisVerifier` 穿透检查为子 link 包围盒角点对基座 AABB | WS4 升级为凸碰撞 OBJ（`coacd` 或保留外部 hull）+ 重叠感知 union 体积/COM/完整惯量 + 按类别的有限非零 effort/velocity（AGENTS 提示 URDF effort 0/未设为无界，且现有 `50 N·m` 过强会掩盖卡阻）+ 真实凸包交集检测与驱动力矩检查（Phase 1） |
| C8 | `plugins/predictors/articulation_gen/core/verify.py:187-206` | `_dof_index` 用子串匹配 `jname.endswith(n) or n in jname` 且按文档顺序 `setdefault` 兜底，名字相近的关节（如 `joint_1`/`joint_10`）可能错配 | WS4 改为基于 URDF joint name → Genesis local joint/dof 精确映射并在构建后校验一一对应与总数一致（Phase 1） |
| C9 | `plugins/agents/freefall_genesis/core/freefall_genesis/arm.py:100-143` | `GenesisArmSink` 的 `pick` 是启发式状态机：不验证物理夹持，靠 `held_object` 变量记状态；若注入 `object_teleport`，闭合后直接把物体随末端传送 | WS5 预演**禁用该类执行器**；新建 `PhysicsArmExecutor`（物理接触夹持判据）。同步更新 `GenesisArmSink` docstring 明示其非物理抓取验证用途（Phase 4，docstring 说明可在 Phase 0 先补） |
| C10 | 真机驱动全仓检索结果（`plugins/do_as_i_do/core/deployment_stub.py` 为导出 JSON 占位） | 仓库内**没有真实机械臂在线驱动**；`GenesisArmSink` 调用的是 Genesis entity 的 `control_dofs_position` | WS5 新建 `RobotIO` 协议 + `DryRunRobotIO` + `GenesisRobotIO` + 可选厂商驱动插件；硬件型号/SDK 未确认前不写死特定真机驱动（Phase 4） |
| C11 | `plugins/solvers/qd_ik/README.md:25-27,75-81` | `qd_ik` 定位离线批量吞吐，ADMM 冷启动慢、单 clip 延迟非目标；无通用障碍物 CBF、无多起点全局 IK | 端侧实时跟踪不直接依赖重迭代 `qd_ik`；用本地热启动小步数值 IK/Genesis IK + 本地碰撞检查。`qd_ik` 只用于云端批量候选（Phase 2/4） |
| C12 | `src/cloud_robotics_sim/backends/genesis_backend.py:1151-1157` vs `plugins/predictors/articulation_gen/core/pipeline.py:58-64` | 相机外参约定相反且批量坐标系有坑：`CameraBackend.get_camera_params()` 返回 **camera-to-world**（且 `n_envs>1` 时 `Camera.transform` 含 **env-grid 网格偏移**）；`articulation_gen.Camera.pose` 注释是 **world → camera** | 所有 schema 字段禁止裸叫 `pose`/`extrinsic`，统一命名 `world_from_cam` / `cam_from_world` 并写明方向、单位、坐标系；多视角基准生成显式扣除/转换 env-grid 偏移，配“已知 3D 点反投影与像素投影一致”单测（Phase 0 契约 + Phase 2 基准） |
| C13 | `AGENTS.md`（Windows pyglet 崩溃、`gs-madrona` Linux-only）；`src/cloud_robotics_sim/core/vectorized.py:90-93,116-121`；`configs/render/rasterizer.yaml` | `gs-madrona` 仅 Linux x86_64，本机（Windows）未安装；`vectorized.load_render_config` 当前只接 `mode: batch`，不接受 `rasterizer`（尽管仓库有 `configs/render/rasterizer.yaml`）；Windows 上 Genesis 1.5.1+ 多离屏 GL context 累积有 `pyglet` 崩溃风险 | twin 拟合主路径用**无 GL 张量光栅化器**（PyTorch 基线后端 CPU 可确定性跑，Quadrants 后端经同口径基准实测择优后接入，同样不依赖 OpenGL 窗口）；原生像素渲染与多 context 测试放在 Linux 云侧 worker 子进程里执行；不强行在 Windows CI 里做像素回归（Phase 2） |
| C14 | `mcp` 依赖来源；`src/cloud_robotics_sim/runtime/agent_hub.py:14-23,218-235` | `mcp` 不在核心依赖里，锁文件中由 `claude-agent-sdk`（`agent` extra 链）拉入，本机 `.venv` 未安装；`agent_hub.list_tools()` 宣称 7 个工具，但 `serve_stdio()` 只注册了 3 个（`sim.skills.list`、`sim.skill.run`、`sim.goal.run`） | Phase 0 让 `serve_stdio` 从统一工具表生成注册（或显式一致映射），加“声明工具集 == 注册工具集”测试；若核心 CLI 要直接提供 MCP server，在 `pyproject.toml` 增加显式 `mcp` extra 并按规运行 `uv lock`（不得靠 `uv add mcp` 临时改依赖） |
| C15 | `plugins/predictors/scene_language/__init__.py:33-49`、`plugins/predictors/scene_language/tests/test_scene_language.py:35-36`；`plugins/scenes/art_scenes/README.md:26,34` | `scene_language` 导入不存在的项目内 `core/engine/scene_generator.py` 并吞 `ImportError` 使 `__all__=[]`；测试把**仓库内模块缺失**当“可选依赖缺失” skip；`art_scenes` README 用了不存在的 `genesis_cloud_sim.plugins...` 包前缀 | Phase 0 清理：不再吞 ImportError，改为 PEP 562 `__getattr__` 明确报“该端口未集成 `SceneGenerator`”；测试只按 `tests/optional_deps.py` 判断第三方包；修文档导入路径并加离线 doc-import 检查器（Phase 0） |
| C16 | 本机 `assets/`、`.efe_stage`、`data/efe/upstream` junction 不可达（ripgrep 报路径不存在） | E: 资产盘在当前环境未挂载 | 所有 PR 必过的 CI 测试只用**仓库内纯程序化合成夹具**（`plugins/scenes/wfc_scenes/`、`tools/build_p1_assets.py`、`tools/build_p2_assets.py`、合成柜体/平面）或 tiny 内存数据；依赖 EFE 完整资产盘 / 外部模型权重的评测标 `slow` 或在显式开启的资产型云任务里跑（Phase 0 起全程遵守） |
| C17 | `deploy/kubernetes/networkpolicy.yaml:16-27` | 只有针对 Redis pod 的 `Ingress` 限制，没有 `Egress` 限制；注释也提示 KEDA 命名空间访问 6379 需放行 | 增加分层 `Egress` 策略时**必须同时放行 `kube-system` DNS（UDP/TCP 53）与所需内部服务**，再收敛外网目标；不能把端侧设备放进能直连 Redis 的 pod 标签（Phase 0，部署细化见第 6 节） |
| C18 | `src/cloud_robotics_sim/robotwin/assets.py:23-25` 与 `ensure_for_path` | `RoboTwinObjectLibrary` 指向默认 `assets/robotwin` 缺失路径时会走 `ensure_for_path` 尝试自动下载（可用 `CRS_ROBOTWIN_AUTO_DOWNLOAD=0` 禁用） | 资产导入显式写入 `.efe_stage/` 或用户指定的 `--objects-dir`；CI 全局/相关测试设 `CRS_ROBOTWIN_AUTO_DOWNLOAD=0` 兜底防网络（Phase 0/1） |
| C19 | `git status` / `git ls-files`（2026-12-19 复核） | `core/{task_mutation,asset_annotation,metric_gen,eval_protocol,reasoning_task,validity}.py` 与 `plugins/agents/robowits_gen/` 当前是本地未跟踪文件；干净 checkout、CI 和 wheel 都不能假定它们存在。计划初稿把其中几项写成可直接复用的平台长板，口径过头 | Phase 0 先登记归属与测试状态，**不得用 `git add .` 把用户未提交工作混入本计划 PR**；核心 `expr`/AST/mock client 自包含，在上述文件经用户同意、独立 PR 带测试入库前只把它们标为“本地候选复用点” |
| C20 | `src/cloud_robotics_sim/__init__.py:17-65` | 顶层包用宽泛 `except ImportError` 把整组核心导出折叠成 `_CORE_AVAILABLE=False`；核心依赖虽为硬依赖，内部任意 ImportError 都会被吞成“核心不可用”，与 C15 同类，会让 quickstart 和静态 import 检查产生假阴性 | Phase 0 对硬依赖核心导出改为显式导入、失败即报错；可选 patent 组保留明确可选语义并记录缺失原因。加故障注入测试，证明项目内模块/符号缺失不会被静默吞掉 |
| C21 | `deploy/kubernetes/keda-scaledobjects.yaml:28-39,51-61` | KEDA 只监控 ready list；可靠消费改为 processing list 后，任务一被取走 ready 长度即可归零，`minReplicaCount=0` 会在长任务仍运行时缩容杀 pod。现有 `BRPOP` 模式也有同类风险 | Phase 0/2 把 KEDA 触发口径改为 **ready + 未 ack processing**（聚合指标/external scaler，或长任务改 ScaledJob）；加“运行中 ready=0 但 in-flight=1 不缩到 0”的清单审查与集群 e2e 测试，不只测从空队列拉起来 |

---

## 3. 端云协同架构：边界、职责与数据流

### 3.1 三层划分

这里定义的“端侧”和“云侧”按**物理耦合、延迟等级和故障域**划分，而不按机器摆在哪个房间划分：

- **端侧（Edge / Robot-side）**：直接连接传感器（腕部/固定 RGB-D）与机器人执行器（关节伺服、夹爪、CAN/EtherCAT/RTDE/厂商 SDK）的本地工作站、工控机或实时控制器。拥有机器人基座坐标系、手眼标定、关节状态、电流/力矩、E-stop 的最终事实权。运行环境可能是 Linux 工控机 + 中端 GPU，也可能是弱 GPU/纯 CPU 配置，且可能断外网。
- **云侧（Cloud / Cluster-side）**：K8s 集群内的 CPU worker 池、GPU worker 池、渲染 worker 池、LLM/API 编排 worker、对象存储（兼容现有 COS 包 + sha256 manifest 模式，或 S3/MinIO 兼容接口）、Redis 队列与 KEDA、制品 registry。拥有大模型权重、前沿 VLM/LLM API 凭据、大规模并行 Genesis/PPO 算力和全量资产库。
- **制品与协议层（Shared Contract Layer，放在 `src` 随 wheel 分发）**：两侧共享同一套 pydantic schema、`ProgramAST` 解释器、几何/URDF 导出规则、位姿投影评分内核、bundle 哈希与发布签名验证规则、`TaskProgram` 状态机语义。端云差异只在**算子预算与权限配置**，不在语义分叉。`sha256` 只证明内容完整性；live 发布另需发布者签名与端侧预置公钥，不能把“哈希匹配”称为“验签”。

### 3.2 端云划分五条铁律

1. **内环控制与安全联锁永不出端侧。** 任何伺服设定值、导纳/阻抗更新、力/电流限幅、越界拒绝、E-stop 都在端侧以固定本地周期执行；云端断连不得导致机械臂失去约束或继续执行失去监控的运动。
2. **密钥与大模型凭据不出云侧。** 端侧不存 LLM/VLM API key、不存 Redis 密码、不持有可写全部资产桶的 AK/SK，也不持有 bundle 发布私钥。端侧最多持有：限定只能“拉取 `published/` 前缀 bundle + 写入自身 `telemetry/<edge_id>/` 前缀”的受限对象存储凭证或短期 presigned URL、边缘设备身份证书/token，以及只用于验证发布签名的公钥。密钥一律经 K8s Secret 或环境变量注入，测试使用虚构值。
3. **大文件不进 Redis，控制指令不走公网队列。** Redis 消息只携带小 JSON 信封（`job_id`、`task_type`、`input_uri`/`input_sha256`、参数、预算、能力标签）；网格、渲染图、视频、checkpoint、bundle `.tar.zst` 一律进对象存储/共享卷。端侧通过 HTTPS（API 网关或对象存储 presigned URL）传 bundle 与遥测，不直连 Redis。
4. **世界源状态是不可变、可哈希、可回滚的版本化 bundle。** 端侧执行时必须明确知道自己正在执行哪个 `bundle_sha256`、哪个 `task_program_version`、哪套安全包络。云端任何新构建先落成候选 bundle，跑完云侧准入后才进入 `published`；端侧下载到本地缓存，完成逐文件 sha256、schema、本地 smoke，live 模式还必须用预置公钥验证**覆盖 canonical manifest 的发布签名**，才原子切换“下一回合生效版本”，绝不边跑边替换。预期哈希必须来自经认证的发布元数据或签名 manifest，不能与待验包一起从同一未认证通道盲信接收。
5. **端侧只改“被授权的局部自由度”，不改全局几何与拓扑。** 端侧局部优化器只能更新 bundle 白名单里声明可动的实例位姿 `T`（且受 trust region 限制），不能修改原型尺寸 `θ`、关节父子拓扑、质量惯量或安全限值。几何/结构/安全参数的任何变更都必须回到云侧重跑完整准入并发布新版本 bundle。

### 3.3 全链路端云职责总表

| 活动 | 端侧（Robot-side） | 云侧（K8s / Cloud） | 交换物与时机 | 云不可用时的端侧行为 |
|---|---|---|---|---|
| 多视图 / RGB-D 采集与标定 | 同步采集 RGB、深度、关节角、时间戳；持有相机内参与手眼标定；本地标定板校验 | 提供标定配置版本管理与离线手眼一致性分析报告工具 | 标定版本号写入 `CaptureBundle` 与 `WorldBundle` | 完全本地可用；标定过期/超差时禁止精确定位模式 |
| 物体分割与场景清点 | 局部 ROI 跟踪（上一帧投影框 + 深度连通域/模板匹配）；可选轻量本地分割器（ONNX） | VLM 场景清点与分割 prompt、开放词表分割/大模型 SAM 类推理（显式 opt-in 模型权重）、跨视角实例关联与重复物分组 | 初次建世界：端侧上传 `CaptureBundle`（或裁剪 ROI 后的深度/mask，视隐私策略）到云侧；执行期不逐帧上云 | 执行期靠本地 ROI 跟踪；丢失目标则重扫一次，仍失败安全中止本回合 |
| 相机位姿与全局米制尺度 | RGB-D 标定模式下直接使用已知 `K`、`world_from_cam` 与传感器深度（米制尺度精确已知） | RGB-only 模式下运行可选相机位姿估计（VGGT 类）与预测深度（MoGe 类）适配器 + 跨视角尺度对齐 + 已知锚点（标定板/桌面高度）校核 | 仅离线/初次重建在云端跑一次 | 不影响执行期（执行期只查局部相对位姿 `ΔT`） |
| 几何/原型参数 `θ` 全局拟合 | 不参与 | 云端 GPU 批量张量 twin + CEM（batch 256–1024），异构 prototype 打包并行；Top-K 送原生 Genesis 准入 | 云内队列任务与对象存储中间结果 | 不涉及 |
| 初始全局布局位姿 `T` 拟合 | 不参与初始全局重建 | 云端 CEM/坐标下降 + 支撑面约束全局搜索；Genesis 批量 `n_envs` 独立位姿原生渲染/碰撞复核 | 写入 `WorldBundle` 的初始 `T` | 不涉及 |
| 多智能体规划、owner/critic、结构修改与回滚 | 不运行 LLM agent；可选操作员终端只展示 bundle diff 和验证报告，做“允许下一回合切换版本”的人工确认 | 云端 coordinator（单一逻辑写者）+ 并行 LLM worker（API 调用）+ 云侧 staging Genesis 验收仲裁；快照 DAG 与 receipt 存云存储 | 验收通过后发布不可变 bundle 版本；不在线推送修改进正在执行的回合 | 端侧继续用本地已缓存的最近已验收 bundle |
| 网格修复、CoACD 凸分解、许可证/manifest 审计 | 不做修复、不做凸分解 | 云端 CPU `world-build` worker 池弹性并行（`coacd`、`trimesh`、可选 `manifold3d`）；`build_asset_manifest` 审计 | 产出 `AssetBundle` 与验证报告 | 不涉及 |
| Genesis 动态关节 rollout、drop/tilt/shake、任务预演与 RL | 仅跑轻量本地预激活 smoke（固定 seed、低预算、无优化循环） | 云端 GPU worker 分块独立子进程跑 Genesis 动态准入与 `VecTask` 大规模 DR 预演 / PPO 训练；KEDA 按队列伸缩 | `SkillBundle` 内含云侧预演报告与模型 sha256 | 不涉及 |
| 腕部局部目标位姿重对齐（pre-grasp） | **核心端侧职责**：冻结几何 twin，在局部 RGB-D ROI 上做 ICP + 纯 torch/numpy 投影位姿精修；限制在 trust region 内；检查残差、inlier 比和数据新鲜度 | 预先在 bundle 里提供局部匹配模板（简化视觉/碰撞点云、轮廓模板）与局部搜索初值策略、允许的最大修正范围 | 端内闭环，单次目标耗时目标为毫秒到百毫秒级（具体预算在目标硬件 profile 后写死）；输出 `LocalizedPose` 及 receipt | 完全本地闭环，不受断网影响；残差超门限宁可重扫或安全中止，绝不放宽阈值硬抓 |
| 实时轨迹插补、IK 跟踪与导纳/柔顺控制 | **核心端侧职责**：确定性状态机解释器、本地热启动 IK、速度/加速度限制插补、导纳环（力/电流估计 + anti-windup + 最大位移/力限幅） | 云侧离线验证状态机与导纳参数在随机摩擦/刚度下的稳定性分布，下发已验证参数集 | `SkillBundle` 中的 `TaskProgram`、控制器参数表、安全包络 | 完全本地闭环 |
| 安全包络、WritePrimitive 校验与独立联锁 / E-stop | **核心端侧职责**：类型/有限性/上下限/单步增量/工作空间/关节限位/状态前置检查（抛 `SafetyViolationError`）；独立 supervisor 监控 heartbeat、过流/过力、跟踪误差、传感器断流、外部 E-stop | 云侧审计安全策略 schema 与 HIL 故障注入报告；**云端指令无权覆盖本地联锁** | 安全包络只读随 bundle 下发；运行时本地强制 | 完全本地独立工作；任何联锁触发进入安全停机/保持状态 |
| 策略模型推理（若含 learned primitive） | 纯 ONNX Runtime CPU/GPU 推理（`cloud-robotics-sim[deploy]` 或 `onnxruntime` 运行时），固定动态 shape 上限与线程数 | PyTorch 训练、`deploy_drift` ONNX 导出/INT8 量化/drift 指标门、Genesis 复核 rollout | `SkillBundle` 内嵌 `policy.onnx` 与 sha256、opset/输入输出 schema | 完全本地推理；模型输出仍过本地 `WritePrimitive` 限幅 |
| 执行日志与失败回流 | 本地追加写 JSONL + 压缩 `.npz` 轨迹与关键接触/定位指标；断网时本地 spool（设磁盘配额，环形覆盖最旧非关键日志），联网后批量 HTTPS 上传 | HTTPS 接收网关校验设备身份与大小上限 → 落对象存储 → 投递异步分析任务 → 失败聚类、DR 扩宽建议、候选 bundle 修订 | 只传必要指标/轨迹/（可选裁剪 ROI 关键帧）；带宽与隐私可控 | 本地 spool 不阻塞控制回路；磁盘配额满时按策略丢弃最旧可弃图像、保留元数据 |

---

## 4. 核心数据契约与目录结构（全部核心代码进 `src`）

### 4.1 拟新增核心包布局（进 wheel，纳入 mypy 与覆盖率门禁）

```text
src/cloud_robotics_sim/
  world_authoring/
    __init__.py
    errors.py            # WorldAuthoringError：全包异常基类（MCP 信封等工具边界统一捕获）
    expr.py              # 纯解释器算术表达式（无 exec/eval；长度/深度/节点/数值范围上限；维度推断；规范化）
    transforms.py        # 纯 numpy SE(3)/SO(3)：a_from_b 命名约定、四元数 wxyz、rpy/轴角、定序矩阵乘
    schema.py            # pydantic v2 契约模型：参数来源与 receipt、JointType、RigidTransform、CameraCalibration
                         # （场景实例、预算、验证报告随 WS2/WS3/WS4 各自阶段落地，不预先猜字段）
    ast.py               # ProgramAST：几何原语、变换、布尔/组合、part/link、joint、参数共享引用；树/单位/数值校验
    geometry.py          # AST -> 确定性三角网格/凸部件网格 + numpy 参考 FK（纯 numpy；trimesh 仅在测试中作独立参照）
    urdf_io.py           # AST/AssetBundle <-> URDF 导入导出、路径安全、完整惯量与 effort/velocity；L0 静态门（read_urdf）
    physics_props.py     # 重叠感知 union 体积/COM/惯量（体素占用积分基线；可选 manifold3d 精确 CSG 交叉核对）
    collision.py         # 凸分解适配（内置 coacd，显式 seed/上限）、闭合/流形/法向检查、凸包交集检测
    isolation.py         # 子进程隔离执行 + 墙钟硬超时（给没有超时参数的原生库兜底；超时即杀子进程）
    assets.py            # AssetBundle 构建、打包/解包（tar.zst + sha256 manifest）、内容寻址存储
    registry.py          # canonical ArticulatedAssetRegistry + RoboTwin 兼容导出视图
    verification.py      # 静态准入、Sobol 多关节采样 FK sweep、GenesisVerifier v2（子进程隔离入口）
    capture.py           # CaptureBundle（RGB / 可选 depth / 显式 world_from_cam、K、时间戳、标定版本）
    measurement.py       # 深度反投影、体素自由空间雕刻、RANSAC 平面、OBB 初测 -> θ_meas + receipt
    twin.py              # 无 GL 张量 twin（torch 正确性基线后端 + 可选 Quadrants 后端，统一算子接口）：模板网格 + 批量 FK + 分块 z-buffer 光栅化
    fit_losses.py        # silhouette IoU/L1、EDT 轮廓距离、截断深度残差、先验正则与分量日志
    cem.py               # seeded CEM：bounds、冻结 mask、共享参数映射、方向门控、多起点与早停
    workspace.py         # 内容寻址快照 DAG、ScopedWorkspace、ACL、patch 校验、参数影响闭包分析
    harness.py           # 单一逻辑写者 coordinator、并行提案 worker、staging 合并验收、回滚与预算门
    clients.py           # LLMClient / VisionLLMClient / Segmenter / DepthEstimator / PoseEstimator Protocol
    mcp_server.py        # world.* MCP 工具描述与分发（复用 mcp 可选依赖，异步 job handle）
    task_program.py      # TaskProgram AST（primitives、guards、timeout/recovery）schema 与静态检查器
    rehearsal.py         # PhysicsArmExecutor、Genesis 物理预演环境、扰动注入与真判据评测、ONNX 导出打包
    scene_bench.py       # SceneReconBench mini/standard 生成、实例 Hungarian 匹配与指标汇总
    artifacts.py         # ArtifactStore Protocol + 本地 FS 实现 + HTTP/COS 适配器接口
  edge/
    __init__.py
    bundle.py            # 端侧 bundle 下载（HTTPS + sha256 + 主机白名单）、live 发布签名验证、缓存与原子切换
    localizer.py         # 端侧 ROI ICP（scipy cKDTree）+ twin 位姿精修 + 协方差/残差/TTL 门控
    kinematics.py        # 端侧热启动阻尼最小二乘 IK / 小步局部数值 IK + 关节与工作空间投影
    admittance.py        # 离散导纳/阻抗控制器、anti-windup、力/位移/速度硬限幅、外力估计接口
    safety.py            # 基于 WritePrimitive / SafetyViolationError 的机器人写校验器 + 独立 supervisor 接口
    runtime.py          # 端侧确定性 TaskProgram 执行器（tick 循环、heartbeat、receipt 与本地 spool 日志）
    robot_io.py          # RobotIO Protocol、DryRunRobotIO、GenesisRobotIO（HIL plant 封装）
  runtime/
    queue_worker.py      # （改造现有文件）通用 handler 注册表、可靠消费 lease/ack/retry、ArtifactStore 结果外链
    diagnostics.py       # （复用现有 DiagnosticEngine）接入端侧遥测失败聚类

plugins/                  # 仅放可选、重型或硬件厂商专属适配器（lazy import、独立 extra、明确入白名单后才宣称 CI 保障）
  drivers/<vendor>/       # 例如确认具体真机后再建 plugins/drivers/piper/（或 UR/Franka），官方 SDK 隔离于此
  world_models/           # 可选外部模型适配器（如经许可核查的 VGGT/MoGe/SAM 权重、远端 OpenAI-compatible VLM 客户端）

tests/
  world_authoring/        # 纯离线单元测试为主；Genesis 集成测试按单进程一次 gs.init 或子进程隔离编写
  edge/                   # 安全边界、导纳、定位、断网/缓存、模拟 plant HIL 测试
  runtime/                # 扩展 test_queue_worker.py 等，FakeRedis 覆盖 lease/ack/retry/DLQ
```

打包与依赖规则：

- `src` 内模块**顶层只 import 核心依赖**（`numpy`、`scipy`、`trimesh`、`torch`、`pydantic`、`pyyaml` 等）。`genesis`、`coacd`、`zstandard` 虽属 Genesis 直接依赖，几何/URDF 模块仍在函数内惰性导入 `coacd`/`genesis`，使纯静态 schema/AST 测试可在毫秒级完成。
- `manifold3d` 继续使用现有 `fracture` extra 与 `tests.optional_deps.fracture_only`（可另加语义别名 `manifold_only = fracture_only` 提高可读性，不新增重复依赖声明）。`mcp` 若供正式 `world.mcp_server` 使用，在 `pyproject.toml` 显式新增 `mcp = ["mcp>=2.0,<3"]`（或经验证的版本范围，实施时先 `uv lock` 看解析结果）并更新 `uv.lock`，`tests/optional_deps.py` 复用已有 `HAS_MCP`/`mcp_only`（`mcp_only` 已在 PR-1 补齐；其他新增 skip marker 同样统一放该文件）。
- live bundle 发布签名拟采用 Ed25519：云侧发布者持私钥，端侧只内置公钥与 key ID，签名覆盖 canonical manifest。签名库当前不在核心依赖中；实施时在精简 `edge` extra 显式加入经审查的 `cryptography` 版本范围并运行 `uv lock`，密钥轮换支持多公钥与撤销列表。未完成签名链前只承诺 dry-run/HIL 的哈希完整性，不开启 live。
- `plugins/` 下的厂商驱动和外部模型权重适配器遵循：可选依赖缺失时抛带安装提示的 `ImportError`（**项目内代码缺失绝不允许 `except ImportError: skip`**）、测试全 mock/录制回放、不得进 wheel 核心假设。
- Quadrants 相关纪律（若把某个批量 kernel 用 Quadrants 加速）：遵守 `AGENTS.md`——options 类不得用含非 float/int/bool 字段的 `@dataclass`（显式 `__init__` 普通类）；`@qd.func` 单出口；函数体内不写 `import`。twin 先用纯 PyTorch tensor 算子建立正确性基线与 CPU 确定性参考实现，**但 torch 与 Quadrants 谁的实际性能更好不作预设结论，也不以“先写 torch 所以默认永远是 torch”收尾，必须按 WS2 的同口径基准实测择优后决定默认后端**（2026-12-19 用户定调）。

### 4.2 `ProgramAST` 与参数来源模型

设计要点：**可编辑代码感与安全性兼得**。对外和网页展示时可把 AST 渲染成干净的 Python builder 代码（如 `cabinet(width=cab_w, height=h, ...)` 形式）供人阅读；机器内部存储、传输、执行和批处理的唯一真源是 JSON 序列化的 `ProgramAST`。

节点类型（v1 最小闭集）：

- 几何原语：`Box(size)`、`Cylinder(radius, height, segments)`、`Sphere(radius, segments)`、`ExtrudedPolygon(points_2d, depth)`、`ConvexPart(mesh_ref)`（引用包内已验证凸包 mesh 资源，按内容哈希 `sha256:<64 位十六进制>` 寻址；节点自身不带位姿字段，由外层 `Transform` 摆放）。
- 组合与变换：`Transform(geometry, translate, rotation, scale)` 按 scale → rotate → translate 的顺序组合（`rotation` 是 `AxisAngleRotation(axis, angle)` / `RpyRotation(rpy)` 的判别联合，`rpy` 沿用 URDF 的 `Rz(yaw)Ry(pitch)Rx(roll)`）；**只允许正的 uniform scale**，避免非均匀缩放破坏法向和关节半径语义。绕枢轴 `p` 旋转须嵌套三层 `p → R → -p`：单个节点的 `translate + rotation` 是先绕原点旋转再平移，不是绕枢轴旋转。`UnionParts`（语义组合成同一 link 的多个凸碰撞体，**不在 AST 层默认做昂贵三角网格布尔并集**，渲染视觉网格可分组保留，碰撞直接采用子凸体集合）。
- 装配层级：`Part`（`part_id`、局部视觉体列表、局部凸碰撞体列表、`material_ref`、可选 `density_kg_m3`）→ `Joint`（`joint_id`、`parent`、`child`、`joint_type` ∈ `fixed | revolute | prismatic`、`origin_xyz`/`origin_rpy`、`axis`、`lower`/`upper`/`q0`/`effort`/`velocity`/`damping`/`stiffness` 可选）→ 单根运动树校验（无环、每 child 唯一父节点）。
- 参数表达式 `Expr`：只允许 `ParamRef(name)`、有限数值常量、`+ - * /`、一元 `±`、`min`/`max`/`clamp`/`abs`/`sin`/`cos`。`expr.py` 用纯 Python AST 白名单解析后**递归解释执行**，禁止 `eval`/`exec`、禁止属性访问、限制表达式树深度（如 ≤32）和节点数（如 ≤256）、限制幂运算禁用以防 `9**9**9` 级 DoS。每次求值拒绝除零、NaN/Inf、超界中间值和引用环；`sin`/`cos` 只接受弧度或无量纲参数；角度是独立维度，纯常量按所在字段的单位解释，含参数的表达式必须与字段单位一致（由 schema 做维度检查）。共享参数（如 `cab_w` 同时决定柜体宽、门板宽减缝、拉手偏移）天然通过表达式引用同一 `ParamRef` 表达。

参数来源与可信度（`ParamValue`）：

- `source` ∈ `{"measured", "fitted", "assumed", "catalog"}`，外加 `unit`、`value`、`bounds`、`prior_sigma`（可选）、`provenance_ref`。
- **schema validator 强制的结构与数值一致性（PR-3 已实现）**：`source == "measured"` 时必须内嵌 `MeasurementReceipt`（含观测 ID、算法与版本、`measured_value`、有效点数/掩码覆盖率、残差），且 `value` 必须是可求值的常量表达式并与 `measured_value` 一致（容差 `rel_tol=1e-9, abs_tol=1e-12`）；`source == "fitted"` 必须内嵌 `FitReceipt`（优化器版本、初始值、接受值 `accepted_value`、各视角 loss 分量前后值、准入报告引用），`value` 为常量且等于 `accepted_value`。派生表达式（如 `cab_w - 2*gap`）不得挂 `measured`/`fitted` 标签，只能作为无观测/拟合值回执的来源（如 `assumed`）。
- **patch 边界的来源真实性（防 LLM 自签 receipt，随 WS3 `workspace.py` 落地并纳入 G3 验收）**：内嵌 receipt 是自包含 JSON，schema 只能校验结构与数值一致性，**无法证明它真由 measurement 工具或优化器产生**。因此不可信提案（LLM agent、外部调用方）的 typed patch schema **一律不开放 `source`/`provenance_ref` 字段**：LLM patch JSON 里直接写 `source="measured"` 或自带 receipt 一律拒绝。`source` 与 receipt 只能由 harness/coordinator 按可信 receipt store（以 `receipt_id` 索引，由 `measurement.py` 或 CEM 原生准入工具直接写入）查真后挂载；参数被改成脱离原回执的值或派生表达式时，只能去掉旧 receipt 转 `assumed`，或重新测量/拟合并挂接新 receipt。
- `catalog` 参数默认冻结并附目录/厂商资料版本与页码或条目 ID；只能由显式目录版本修订、重新测量或转入带 receipt 的拟合流程改变，**不因枚举里多了第四类就静默进入 CEM**。
- `assumed` 参数在 viewer 和报告里默认高亮黄色标签展示，提醒用户这是先验假设（如微波炉内壁颜色、隐藏配重），不伪装成观测事实。

### 4.3 坐标系、单位与命名约定（消除 C12 类错误）

- canonical 内部坐标：右手系、**+Z 向上**、长度单位**米**、角度单位**弧度**、质量 **kg**、惯量 **kg·m²**；时间 **秒**。所有角度在 UI 显示层可转角度制，序列化层统一弧度并附 `"unit": "rad"`。
- 刚体位姿在文件 schema 中统一存 4×4 齐次矩阵数组或 `{xyz_m, quat_wxyz}` 对象，字段名显式带方向，例如 `world_from_object`、`world_from_cam`、`cam_from_world`、`base_from_link`；**禁止字段名只写 `pose`、`extrinsic`、`matrix`**。代码里提供 `invert_transform` 工具并断言 `T1 @ inv(T1)` 近似单位阵。
- 相机 `CameraCalibration` 显式含 `width`、`height`、`K`（3×3 pinhole，像素坐标 `(u, v)` 对应 `z_cam > 0` 前方）与 `world_from_cam`（cam 光学系 → world；光学系 `+z` 朝前、`+x` 向右、`+y` 向下，若 RGB-D 设备 SDK 用其他坐标轴必须在驱动适配层转成光学系并写测试）。
- `articulation_gen` 的旧 `Camera(pose=world_to_cam)` 只在适配边界转换，旧测试保持通过；新代码不再裸传方向不明的 `pose`。
- 与 Genesis 交互统一走 `utils/genesis_compat.py` 及已验证的 `gs.morphs` / `entity` API；四元数顺序在 Genesis entity API（通常为 WXYZ，见 `arm.py:7` 注释与 `object_library.py:261`）与 glTF/URDF 之间显式转换，禁止跨模块透传未注明顺序的四元组。glTF 的 Y-up 视觉件用于 URDF `<visual>` 时沿用 `NeoWorld` 样本 URDF 已验证做法（link 下 `<visual><origin rpy=...>` 或导出时预旋转），并在 Genesis 导入后渲染对比像素包围盒做自动核对。
- Genesis URDF 导入注意：`AGENTS.md` 明确“URDF 未设置或为 0 的 effort 视为无界”。本计划所有可动关节必须写**有限非零 `effort` 与 `velocity`**，且经过物理合理性上限审查。

### 4.4 两类标准制品包

**A. `AssetBundle`（单个资产 / 单 link 刚体或关节资产，`schema_version: 1`）**

```text
<asset_root>/
  manifest.json            # bundle_sha256 外部索引、逐文件 sha256+bytes、schema_version、asset_id、license、attribution、
                           # source/source_url/author、modified 标记与修改摘要、generator(名称+版本)、coacd/Genesis 版本
  manifest.sig             # live 发布必需：发布 key ID + 对 canonical manifest 的 Ed25519 签名；哈希本身不等于签名
  asset.ast.json           # 可选：可重建几何的 ProgramAST（外部导入网格资产可缺省，但需在 manifest 标 geometry_origin="mesh"）
  model.urdf               # visual 引用 visual/*.glb（或转换后的稳定网格）、collision 引用 collision/*.obj 凸包、完整 inertial/effort/velocity
  articulation.json        # 与 joint_spec 对齐的 link/joint/q0/axis/limits/rest_pose 及 limit_source 扩展
  physics.json             # 每 link 的 mass/com/inertia(6 独立分量)/friction/restitution、关节 damping/friction；
                           # 每个字段单独标 provenance（density_prior / union_volume / catalog / measured / configured）与 uncertainty
  affordance.json          # 与 core/asset_annotation.py 兼容的 affordances、parts、opening_size、mass 及物理测试结果引用
  visual/                  # 按 link 分开或命名清晰的视觉网格（不与碰撞混用）
  collision/               # 预分解凸包 OBJ（凸性经数值检查：各顶点在 hull 内、体积为正、面闭合）
  model_data.json          # RoboTwin 兼容元数据（scale=[1,1,1]、keep_scale=true、generator、license="CC-BY-4.0"、source 等）
  previews/                # 可选，云侧生成的前/侧/顶/iso 缩略图
  verification/
    static_report.json     # 闭合、法向、凸性、路径引用、树拓扑、惯量正定与三角不等式、许可证
    sweep_report.json      # 单关节+Sobol 组合采样、真实凸包交集、limit_source 统计
    genesis_report.json    # Genesis 版本/后端/dt/substeps、跟踪误差、峰值驱动力矩/力、有限性、穿透与 settle/drop/tilt 指标
    report.md              # 人读汇总与未解决 limitation 列表（不藏缺陷）
  LICENSE.txt / ATTRIBUTION.md  # 原许可证文本与 CC BY 4.0 署名、修改声明
```

**B. `WorldBundle` 与 `SkillBundle`（端侧可部署单元）**

- `WorldBundle`（一个可交互世界在某个版本的状态）：
  - `manifest.json`：整包哈希、资产包引用（允许引用云端已发布的 `AssetBundle` sha256，首次部署也可打成全自包含离线包 `bundle_mode="self_contained"`——端侧默认发自包含包以避免现场缺文件）、`world.ast.json`、每个实例的 `instance_id`、`prototype_id`、初始 `world_from_object`、初始关节 `q0`、房间外壳与静态障碍碰撞定义。
  - `calibration.json`：机器人基座系与相机的标定关系版本、手眼 `base_from_wrist_cam`、标定时间/一致性残差、适用传感器序列号或 rig ID（端侧硬件指纹不匹配则拒绝 live）。
  - `localization_policy.json`：每个实例**是否允许端侧局部重定位**、允许的自由度（如只允许平面 `x,y,yaw` 还是全 6D）、trust region（最大平移 `Δp_max`、最大转角 `Δr_max`）、观测有效期 `max_obs_age_s`、最小 inlier 比例/最大残差门限、局部匹配置信度不足时的 fallback 策略。
  - `safety_profile.json`：机器人型号/驱动配置哈希要求、各关节与笛卡尔空间的 `WritePrimitive` 限值、最大力/电流/力矩、工作空间 3D box/凸多面体边界、E-stop/heartbeat TTL、风险标签（fragile/hot/sharp）对应的人确认规则。
- `SkillBundle`（在某个 `WorldBundle` 或一类兼容世界上运行的一个任务程序）：
  - `task_program.json`（`TaskProgram` AST）、`required_world_schema`、`controller_params`（IK 阻尼、导纳 `M_d/D_d/K_d`、力限幅）、可选 `policies/<primitive>.onnx` + sha256 + 输入输出 tensor schema、成功判据 `success_spec`（复用平台谓词 / `EfeVerdictCondition` 兼容 DSL 或受限布尔表达式）、`verification/rehearsal_report.json`（云侧 DR rollout 成功率分布与失败分解）、`safety_profile` 引用。

打包、缓存与分发约定：

- 所有包内路径必须是**相对 POSIX 路径**，禁止绝对路径、`..`、符号链接逃逸。解包 `.tar.zst` 时使用安全 filter（tar 用 `extractall(filter="data")` 并额外白名单扩展名/大小/文件数上限），ZIP 逐成员校验 `Path.resolve()` 在目标目录内。
- 本地大文件落 `.efe_stage/`（自动走 E: junction，不污染 D: 与 git）；git 只存小型索引/清单 JSON 与 sha256（参照 `data/efe/packs/*.manifest.json` 做法），不存网格/权重/视频本体。
- 端侧缓存目录 `~/.cache/crs/bundles/<sha256>/` 按内容寻址不可变存储；下载先写 `<sha256>.partial` 临时目录，所有文件 sha256 与 schema 验证通过后原子 `rename` 到 `<sha256>/`。切换激活版本只是原子替换指向目录名的指针文件（Windows/Linux 安全写临时文件 + `os.replace`），永远保留 `last_known_good` 指针用于回滚。

---

## 5. 六条工作流（WS1–WS6）详细实施计划

以下 WS1–WS6 与你列出的六点一一对应。每条均给出目标、复用与改造、建设内容、端云分工、验收门禁和依赖估算。文中所有阈值/耗时/成功率数字，凡未在仓库已有报告中实测过的，一律标为**目标门槛（Gate target）**，需在对应阶段首周完成基线测量后把最终数值锁进版本化基准配置；**不得把目标写成已达成结果**。

### WS1 — 从观测直接生成“可交互世界”的上游入口

#### 目标
建立两条互补入口：
1. **资产入口（先落地、确定性最高）**：把外部已有关节 URDF（首期 NeoWorld-10K v0.1，兼容现有 PartNet/SAPIEN/RoboTwin URDF）无损转成平台统一 `AssetBundle`，直接进入现有对象库、数据生成与任务编译链。
2. **观测入口（核心价值、分阶段）**：从真实/合成多视图观测（优先**标定 RGB-D**，兼顾 **RGB-only**）生成房间外壳、物体清单、共享原型的几何/关节 `ProgramAST`、实例位姿与参数来源标签，输出可被原生 Genesis 构建并接平台任务的 `WorldBundle`。

#### 复用与改造点
- 直接对接 `RoboTwinObjectLibrary`（先修 C4/C5/C6）与 `datagen`（`EpisodeSpec`/`ObjectPlacement`/`GenesisEpisodeRenderer`）；对 `datagen` 中需要固定基座家具的放置，扩展 placement/生成器显式支持 `fixed` 或锚定语义（新增可选字段默认保持现有 `glb` 行为不变）。
- 新增 `ArticulatedAssetRegistry`（canonical 主入口），让 `EnvironmentComposer` / scene builder 按 `asset_id` 添加关节实体，同时导出 RoboTwin 目录视图供旧 datagen/grasp 脚本消费。
- 分割、深度、相机估计全部走 `clients.py` 的 Protocol；核心包**不 import 也不绑定**特定闭源 SDK 或特定权重路径。

#### 建设内容

**Track A：外部 URDF 资产入库（Phase 1 主力，最快给平台供弹药）**
1. `tools/fetch_neoworld10k.py`（显式手动/云任务运行，绝不自动在 import 或测试里跑）：
   - 默认数据源 ModelScope（已验证可访问且列出实际 v0.1 1,324 个实例）；支持 `--manifest-only`、`--include-category`、`--max-items`、`--local-dir`（默认 `.efe_stage/neoworld10k`）。
   - 下载 `manifest.jsonl` 与 `LICENSE`，核对数据卡版本/提交 revision（记录 revision commit id 进 provenance，防止上游后续从 v0.1 更新到更多实例时结果不可复现）。对下载文件记录 sha256 并写入本地 lock manifest；重跑幂等复用已验证文件。使用 `asset_gen/base.py` 的 URL 校验、大小上限与超时重试（测试全部 mock HTTP/本地文件服务）。
   - 许可合规：写入 `license="CC-BY-4.0"`、`source_url`、`author`/组织署名；对重标定质量、改自碰撞、改 effort、换目录结构等改动在 `manifest.json` 和 `ATTRIBUTION.md` 里写 `modified: true` 与具体改动列表（满足 CC BY 4.0 标明修改的要求）。
2. `tools/import_articulated_assets.py`（或 `python -m cloud_robotics_sim.world_authoring.cli import-urdf` 入口 + 薄 `tools/` 包装）：
   - **绝不调用 `tools/import_generated_objects.py` 的单网格合并路径**，按 `<link>` 原样保留 link 层级、关节树与每 link 的多个凸碰撞 OBJ；视觉件引用 `visual/*.glb`（若 Genesis URDF 加载特定 GLB 材质/轴系有问题，允许转换为 `<visual>` 稳定加载的 `.obj`/预变换网格并记录转换，不牺牲碰撞精度）。
   - 不在已提供凸碰撞 hull 的 URDF 上再做全局单凸包 `convexify` 合并。构建后检查 Genesis 每个 link 实际生成的碰撞 geom 数与预期 `<collision>` 几何数量关系并写入报告（核对 Genesis 对多 `<collision>` 元素与 `convexify` 参数的实际处理；若开启额外 `convexify` 只作用于已是凸体的 hull 且数量不变则记录，否则显式关闭额外分解）。
   - 写 RoboTwin 兼容目录：`NNN_<safe_category>/<zero_based_index>/mobility.urdf`（`<zero_based_index>` 用 `0, 1, 2, ...` 连续零基数字目录名，满足 `int(sub.name)` 与顺序下标一致）+ `model_data.json`（含 `generator`、`license: "CC-BY-4.0"`、`source`、`source_url`、`author`、`scale: [1.0,1.0,1.0]`、`keep_scale: true`、`original_object_id`、calibrated `extents`）及必要资产文件；目录内 mesh 引用改为相对于 `mobility.urdf` 的正确相对路径，复制资产文件（不依赖跨文件系统硬链接）以保证包自包含。
   - 修 `object_library.py` 实例解析与 URDF `spawn_in_scene`（C4）：
     - 保持 `instance_indices()` 现有“GLB `model_data*.json` 索引”语义不破坏 `class_kind` / `get_instance` 及已有测试；新增 `available_instance_indices(class_name)` 返回所有布局可用的数值实例索引，并在 docstring 写明各布局含义。
     - 修 `_get_urdf_instance` 的 `index` 身份一致性：显式传 `index` 时按子目录数值名 `int(sub.name) == index` 查找匹配项，找不到抛 `IndexError`（不再把 `index` 当列表位置下标却又把目录名当返回 `ObjectInstance.index`）；导入器同时统一写**零基连续数字子目录 `0, 1, 2, ...`**，从构造上保证目录位置与数值名一致。`class_kind` 与 `get_instance` 内部改为显式判断布局，不靠 `instance_indices` 真值猜测。
     - `spawn_in_scene` 的 URDF 分支支持 `quat`（与 `gs.morphs.URDF` 兼容的四元数顺序一致）、显式 `fixed: bool | None = None`（默认仍保持向后兼容 `False`，但橱柜/家电类适配器与任务配置显式传 `fixed=True`）、`keep_scale=True` 时跳过 `normalize_scale` 缩小逻辑；非均匀 `scale` 对 URDF 明确抛 `ValueError`。
   - 修 `scripts/smoke_imported_objects.py`（C5）：改用 `available_instance_indices` 获取全布局实例；断言 `n_found > 0` 与 `n_tested == n_found`（为空时打印明确错误并返回非零退出码）；对 URDF 实体分别处理固定基座（检查基座位置稳定、`qpos` 全有限）与自由基座（静置高度/支撑合理），不再只对自由刚体 `qpos[2]` 套 `scaled_extents` 上限。
3. 物理参数重标定（`physics_props.py` + `urdf_io.py`）：
   - 尺度：优先使用数据包源尺度与类别先验交叉检查（如餐具宽 0.08–0.30 m、门宽 0.5–1.2 m 的宽 sanity 区间只作异常报警不作硬截断），写入 `scale_provenance`（`source_scale_uncalibrated` 或 `known_reference_calibrated`）；发现尺度超类别物理合理带时进复核队列，不静默缩放掩盖。场景里的最终米制对齐留给 WS2 场景级位姿/全局尺度拟合和已知锚点。
   - 质量与惯量：对每 link 的多个可能重叠的凸 hull，**禁止简单把各 hull 体积相加**（重叠区会重复计质量）。默认基线用确定性体素占用网格求并集体积、质心与完整二阶矩惯量（体素边长按 bbox 与最大格数上限自适应，记录网格分辨率与估计误差带）；安装 `fracture` extra（`manifold3d`）的环境可选做精确 CSG union 交叉核对。按材料先验密度（由类别/`material_categories` 映射表 + `robomat` 可选材质映射）求质量与质心，惯量按平行移轴定理换算到 link frame COM。
   - 碰撞与自碰撞策略：数据卡建议整体关闭组装自碰撞，这对“门不能穿柜体”的任务是不够的；**也不能把所有相邻父子对一概豁免**——柜门与柜体往往正是相邻 link，豁免后仍会穿柜。实现时核对 Genesis 1.6 `URDF` morph 与 link/geom 碰撞分组/过滤 API：fixed 连接的安装接触对可按规则豁免；revolute/prismatic 相邻对默认保留任务相关碰撞，只有经几何/动态验证确属铰链安装界面重叠的指定 geom pair 才可豁免。所有豁免以 link/geom pair + 原因 + 验证 receipt 显式写入 `articulation.json`，L1/L2 共用同一碰撞矩阵，并用“柜门反向扫过柜体必须被抓住”的反例验收。`friction`/`restitution` 默认值显式记录来源。

**Track B：观测驱动场景重建（Phase 2 主力）**
1. `CaptureBundle` 与两种输入模式：
   - **模式 R-D（标定 RGB-D，机器人/平台默认推荐）**：输入 `N` 帧同步或近同步 RGB + metric depth + 精确 `K` + `world_from_cam` + 手眼/世界外参。尺度直接来自传感器与已知外参，不需要 MoGe 猜全局尺度；相机外参直接来自机器人正运动学 + 手眼标定或固定相机标定。这是端云协同下最准确、最可复现的路径。
   - **模式 RGB（研究对标/无深度传感器输入）**：`N` 张 RGB + 可选已知内参/位姿；未知时调用云端 `CameraPoseEstimator`（如经许可核查的 VGGT 类模型适配器）与 `MetricDepthEstimator`（如 MoGe 类）并做跨视角深度尺度对齐。在此基础上增加**物理锚点约束**（已知桌面/地面高度、已知尺寸参考物或标定板距离）压低全局尺度不确定性——这是直接针对 NeoWorld A.5“预测深度中位数给尺度”的改进。
2. 测量前端 `measurement.py`：
   - 分割层：pluggable `Segmenter` Protocol（输入图像与文本/框 prompt，返回 mask + score）。云端适配器可接 SAM 类模型（权重许可先审查、显式下载），CI 用程序化给定 mask / 解析投影 mask 测试。跨视角关联同一物体实例，重复物体（如 4 把相同凳子）聚成 `prototype_group` 并记录 `count`、阵列/分布间距与各自 `T`。
   - 几何初测：多视角 mask + 深度反投影点云 + **自由空间雕刻**（利用“视线在到达物体表面前穿过但像素不在 mask 内”的空间投反对票，遮挡区域弃权，参考 NeoWorld A.2.1 但保持实现自主简洁）→ 初始 OBB、朝向候选与尺寸 `θ_meas`。投票被遮挡/置信度过低时在 **measurement receipt** 标 `trust="untrusted"`（不扩充 `source` 枚举）；该值只作为 `source="fitted"` 参数的搜索初值与不确定度依据，不能继续带可信 `measured` 标签，也不强行当精确测量值。
   - 房间壳：对场景深度点云做 RANSAC 主平面提取（地面、墙面、台面，纯 numpy/scipy 实现）生成房间壳 AST；被遮挡但未观测到的延伸墙面/地面标记为 `inferred/assumed`，与观测可见面区分。地板补全（floor-completed）在元数据中显式声明 `floor_completed: true`。
3. 结构归纳（与 WS2/WS3 衔接）：
   - LLM/VLM planner 看校准渲染/标注图提出对象清单、类别、原型分组与**结构草案 AST**（部件划分、铰链/滑轨父子关系、共享参数约束）。
   - 关节几何初估与 WS4 共享同一个增强版 `articulation_gen` 几何估计器：除现有竖直铰链/滑轨外，增加水平轴 revolute 初估（翻盖、前开门微波炉/烤箱）、基于旋转对称面/主轴与运动区间证据的铰链轴优化；2D/视觉运动学先验（若有开合前后两帧观测）作为 `observed_motion` 证据来源，优于纯静态猜测。


4. **用你自己的平台造考题与判分器：`SceneReconBench`（供 WS1/WS2/WS3 统一打分）**：
   - 设计原则：重建评测最容易作弊的地方是“只挑好认的物体报位置误差、或漏掉难物体却显得中心误差小”。因此考题、真值、匹配规则和未匹配罚则全部由确定性脚本定义；小型 mini 配置入库，大型生成配置与 seed 集入库，渲染图与大 GT 包放对象存储。
   - **子集 M（`mini`，PR CPU CI 默认跑）**：纯程序化生成 8–16 个参数化桌面/房间小场景（平面支撑 + 2–5 个长方体/圆柱静态物体 + 1–2 个带竖直铰链门或滑轨抽屉的合成柜体，资产参数直接由代码给定，**不读任何外部资产、不触发 `gs.init`、不开 GL context、不访问网络**）。用解析相机模型（已知 `K`、`world_from_cam`）在 numpy 下计算三角形光栅真值深度图与实例分割 mask，同时提供相机外参已知与人为偏移后的“未知外参”两种测试输入。GT 精确记录每个物体的局部尺寸、世界中心、关节类型/轴/pivot/限位。用于在每次 PR 上秒级验证从观测反投影 → 初测 → CEM 拟合 → 指标汇总的端到端数学正确性。
   - **子集 S（`standard`，云 GPU 任务跑，非 PR 阻断）**：由平台组合生成 **≥40 个场景**（具体场景数在配置中写死；显式划分开发可见的 `dev` 子集与训练/调参全程不碰的 `held_out` 子集，例如按场景 ID 与原型类别双维度留出——既留 held-out 房间布局，也留出一部分未在调参 prompt/原型库中出现的物体类别检验泛化）：
     - 布局来源：`plugins/scenes/wfc_scenes/` 中式户型局部房间/台面排布 + 参数化厨房/工作台模板；
     - 物体来源：`tools/build_p1_assets.py` / `tools/build_p2_assets.py` 参数化家具 + Phase 1 准入通过的 NeoWorld-10K/程序化 URDF 资产（只在资产就绪环境跑）；
     - 相机与观测：按固定相机 rig 配置（如 12 或 16 个有重叠视场的机位，写进 config）渲染 RGB、depth 和实例 segmentation。使用 `src/cloud_robotics_sim/backend/base.py` 的 `CameraBackend.render` / `get_camera_params` 时，实施前先用一个单测核实 Genesis 1.6 当前返回的 depth 单位（米还是归一化深度）、seg 索引映射（像素值对应 entity/link 还是 geom）与近裁剪面行为；**`n_envs > 1` 批量渲染时 `Camera.transform` 含 env-grid 偏移（C12）**，GT 脚本必须把相机外参显式转换回该环境的场景局部世界系，并断言“同一 GT 3D 点在各视角经 `K @ cam_from_world @ world_point` 投影像素一致”。
     - 真值标注：逐实例导出物体局部 OBB（存物体局部 extents + 关节/物体位姿 `world_from_object`，**不要把旋转物体的世界 AABB 尺寸误当 OBB 真值**，世界 AABB 随旋转虚胖）与世界中心、GT 关节类型、`axis`（转同一坐标系单位向量）、`pivot`（米制点）、上下限与参考几何点云（用于 Chamfer）。
   - **子集 R（可选真实 RGB-D 核验集，实验室显式采集，不进 CI）**：用实际端侧 RGB-D 相机在标定后采集若干桌面/柜体场景，用标定板间距与已知尺寸标准块做独立米制尺度核验；真值中心由多视角标定测量/标定物拟合获得，报告明确标注真值测量不确定度。未采集前 `SceneReconBench` 报告只声明 M/S 结果，不冒称真机实拍重建精度。
   - **统一实例匹配与防刷分指标定义（`scene_bench.py`）**：
     - 先用匈牙利算法（`scipy.optimize.linear_sum_assignment`，`scipy` 核心依赖已含）在预测实例中心与 GT 实例中心之间求最小总代价匹配（代价为欧氏距离，超过 `max_match_dist_m`（如 0.5 m）的配对在代价矩阵中置大常数禁止配对，解出后丢弃仍大于该阈值的配对；不允许把完全错误的远处物体强行配成对）。
     - **主口径 OCD_all（cm）**：对**所有 GT 物体**求平均——匹配上的用配对中心距离，**漏检/未匹配的 GT 物体按惩罚距离 `d_miss`（显式写入 config，如场景对角线或固定 `0.75 m`）计入**；多出来的未匹配预测物体单独计入 `ExtraObjects`（多报数）并拉低 `DetectionF1`。同时附报 `OCD_matched_only` 供诊断，但**主榜单和准入默认看 `OCD_all`**，杜绝“只输出最有把握的 2 个物体就把 OCD 降到 2 cm”的刷分漏洞（NeoWorld 的 OCD 口径未在正文说明漏检如何计入，我们把这个口径写明）。
     - `Obj@25%`：匹配成功且局部三轴尺寸误差（口径固定为“三轴相对误差的最大值”，写进 config）≤25% 的 GT 物体数 / **GT 总物体数**（分母用 GT 总数，漏检不计入分子，避免靠少报提高比例）。
     - `Pair@10cm`：在所有 GT 相邻物体对（邻接判定规则写死，如 GT 中心距 < 1.0 m）中，两端均成功匹配且预测相对偏移与 GT 相对偏移欧氏误差 < 0.10 m 的对数 / **全部 GT 相邻对数**（漏检一端的对同样留在分母）。
     - 几何与闭合指标：多视角 Framed IoU（已知相机对应关系；若额外测自动视角匹配，同时报告 Hungarian 视角匹配口径并写明规则）、采样表面点双向 Chamfer Distance（单位与归一化基准写明）、`Closed`（闭合流形三角面面积占比，同时给 link 数占比，避免小零件权重偏差）；关节 `Type Acc`（分母含漏检 GT 关节）、`Axis Error`（对无向轴报告 `min(θ, π-θ)`，对 prismatic 推/拉有方向轴同时报告带方向夹角）、`Pivot Error`（**同时给米制 m 与相对 GT 物体对角线归一化值两种单位**）。
     - 物理可用性指标：`GenesisSettlePass`（世界包在 Genesis 构建并运行固定步数后无非有限值且最大漂移低于阈值的场景比例）、`JointSweepPass`（声明关节在采样区间通过 L1/L2 检查的资产比例）、静置非豁免 link 穿透超阈值比例。
     - 成本与效率指标（每个场景自动记录）：总墙钟时间（区分 GPU 计算时间与外部 LLM API 等待时间）、模型调用次数、总 input/output tokens（planner + owner + critic 全部累计，provider usage 缺失时估算并打 `estimated_tokens` 标签）、原生 Genesis 场景 build 次数、twin 候选评估总次数。让“效果提升是不是靠多烧 10 倍 token 换来的”一眼可见。

#### 端侧与云侧分工（WS1）
- **云侧**：Track A 全部批处理（拉取、转换、CoACD/静态审计、批量 Genesis smoke/rollout、许可证门、打包入库）；Track B 的大模型分割、RGB-only 深度/位姿基础模型推理、自由空间雕刻与多场景并行重建、跨场景原型去重与目录管理。
- **端侧**：负责高质量同步采集、内参/手眼/时间同步的本地校准保管与自检；按配置的隐私策略决定上传原始 RGB-D 还是“工作区裁剪深度点云 + 实例 mask + 低分辨率上下文预览”；接收入库/重建后的 bundle 做本地快速 smoke 后缓存。端侧不承担在线分割大模型或全局重建任务。

#### 验收门禁 G1（对应 Phase 1 出口）与 WS1 后续入口指标
- Track A（Phase 1 出口必过）：
  - 单测与集成测试覆盖 C4/C5/C6 修复：URDF 对象 `available_instance_indices` 非空且 `class_kind` 仍正确返回 `"urdf"`、`get_instance(index=...)` 对非连续起始编号目录也按数值身份精确取到对应 `ObjectInstance.index`、smoke 空类必失败且非零退出码、`fixed=True` 时基座在重力下保持固定、传入 `quat` 后 base link 姿态方向符合预期、>0.5 m 且 `keep_scale=True` 的柜体高度不被缩到 0.20 m。
  - 显式下载模式下对 NeoWorld-10K **锁定 revision** 的样本跑流水线（云任务报告，不进无网络 PR CI）：分层抽样至少 200 个实例覆盖主要域（kitchen/furniture/storage/electronics 等），并尽量对全部当前 v0.1 1,324 个做静态+sweep；报告四类数字：`static_pass_rate`、`kinematic_sweep_pass_rate`、`genesis_rollout_pass_rate`、`review_rate` 与拒绝原因 Top-10。L2 可以按预算分批跑完全库，但**每个标为 `admitted` 的实例都必须实际通过 L2**；只过 L0/L1 或尚未跑 L2 的实例保留为 `candidate/review_required`，不得进入正式对象库或端侧包。首周跑出基线后再冻结“下一阶段抽样自动接受率下限目标”，**首轮不预设虚高目标掩盖问题**。
  - 所有写入正式兼容对象库的实例通过 `uv run python tools/build_asset_manifest.py --objects-dir <dir> --out <report_dir>/asset_manifest.json --check`（显式给 `--out` 避免默认把清单写回资产目录上级；门退出码为 0，0 `UNREGISTERED`、0 `disallowed_instances`），`manifest.json` 含完整 attribution 与修改说明。
- Track B（Phase 2 内，与 WS2/WS3 共用 `SceneReconBench` 指标）：场景生成与统一指标口径见上方 Track B 第 4 项，验收门与消融要求见 WS2「验收门禁 G2」。

依赖与工作量估算：Track A 约 2.5–3.5 人周（含 C4/C5/C6 修复、`articulation_gen` 必要接口对接、对象库/datagen 兼容测试）；Track B 观测测量与入口约 3–4 人周（与 WS2 的 twin/拟合紧密耦合，部分并行）。

---

### WS2 — 结构推理与数值拟合解耦 + 快速批量张量 twin（`S, θ, T` + CEM）

#### 目标
建立 `Prototype = (S_ast, θ, T)` 表示：agent 负责离散结构 `S_ast` 与参数语义，连续参数 `θ` 与位姿 `T` 由确定性数值优化器在快速批量 twin 上拟合；重复实例共享原型与尺寸参数、各自持有位姿；所有数值更新受多视角证据和原生 Genesis 准入约束，可解释、可回滚。

#### 复用与改造点
- 复用 WS4 的 AST→凸部件/视觉网格导出与 FK（numpy 参考 + `qd_rbd` 批量选项）。
- 参数表达式复用第 4.2 节「`ProgramAST` 与参数来源模型」的 `expr.py` 纯解释器；参数 `source` 与 receipt 不变量同该节约定。
- 原生准入调用 WS4 的 `verification.py` 与 Genesis 批量环境接口；需要像素渲染对比图时，在 Linux worker 用 Genesis camera / `backend/base.py` `RendererBackend` 渲染（其返回 `RenderOutput(rgb, depth, segmentation)` 已在 `genesis_backend.py:1239-1262` 定义）。注意不要假设 `vectorized.load_render_config` 已支持 `rasterizer` 模式（C13）；若需要给 `vectorized.py` 增加 `mode: "rasterizer"` 配置支持，单独提小改动并加契约测试，不混进 twin 核心逻辑。

#### 建设内容
1. **原型与实例表示**：
   - `prototype_id -> {ast, θ_shared, param_spec}`；`instance_id -> {prototype_id, θ_instance_overrides（默认仅允许白名单内可实例差异化参数）, world_from_object, q_joint}`。同类重复物体共享 `θ_shared` 与结构 AST，降低自由度并保持对称一致；确有个体尺寸差异的（非标准化物体）才开实例级 override 并在报告中注明数量。
   - 跨部件共享参数：例如柜门宽度 = `cab_w - 2*gap`、把手位置 = `door_w * 0.5 - handle_inset`，这些在 AST 表达式中显式引用命名参数 `cab_w` 等。优化器优化的坐标是**命名参数向量 θ 的选定子集**，而不是每个网格顶点独立坐标——天然保证几何相关性和低维搜索空间（这正是 NeoWorld §3.1/3.3 最有效的思想）。
2. **无 GL 张量 twin（`twin.py`，PyTorch 为正确性基线后端，Quadrants 为对比候选后端）——主拟合引擎（后端可切换，性能实测择优）**：
   - 为避免 NeoWorld 那种“写 Python `bpy` 程序再翻译到 tensor twin，结果只覆盖 171/212 程序、57.7% 参数”的覆盖缺口，我们的 twin **直接解释执行 `ProgramAST`**：在 AST 定义域内，任何合法 AST 的网格顶点与 link 变换都是 `θ` 和张量算子的纯函数，覆盖率由 schema 编译期保证（不支持的构造在 AST 校验阶段直接报 `UnsupportedASTError`，不进入“跑到一半静默跳过”状态）。
   - 几何批量化（语义与后端无关，torch 基线与 Quadrants 后端共用同一份 AST 编译产物）：
     - 对参数化规则原语（box、圆柱、多边形拉伸），预先构建模板单位网格 `(V0, F)`，每个原语顶点是参数的分段线性函数或经解析顶点生成器生成 `V(θ)`（例如 box 8 顶点 = 半尺寸符号矩阵 × `(w/2, d/2, h/2)`，圆柱环顶点 = `(r cos α_k, r sin α_k, z)`），保证 `θ` 变化时顶点与面索引稳定；
     - 每个 `Part` 内的几何体经各自局部变换矩阵合批为部件顶点/面，再按关节树做**批量 FK**（torch 基线用张量矩阵链乘，支持 `(B, n_joints)` 关节角 `q` 同时批量变化；Quadrants 后端用同一定序矩阵链 kernel）变换到世界系；运动 link 网格各自保持独立拓扑，永不为拟合而合并 link；
     - 对导入的外部非参数网格 `ConvexPart(mesh_ref)`，twin 默认只优化刚体位姿与有限各向同性缩放；轴向缩放仅在资产 schema 显式声明可拟合轴与 bounds 时开启，并同步变换视觉/碰撞几何、重算法向与质量属性，禁止只拉视觉顶点。顶点数大时先离线预计算简化代理网格用于 CEM 内环（记录简化面数），Top-K 候选用原始精度网格在 Genesis 复核，避免“简化模型拟合好、原模型穿模”。
   - **无 GL、无 OpenCV GUI、无窗口的分块三角形 z-buffer 光栅化器**：
     - torch 基线后端用纯 torch 实现透视投影（使用显式 `K` 与 `cam_from_world`）+ 视锥/近裁剪面处理（**跨近平面三角形必须先做多边形 clipping 再投影**，只剔除完全位于近平面后/无效的面；不得直接删掉跨面三角形造成轮廓空洞，剔除/裁剪比例写入诊断）+ 屏幕空间 tile/face chunk 重心坐标覆盖测试与 `scatter_reduce(reduce="amin")` 最近深度缓冲；Quadrants 候选后端实现时必须复用同一投影/clipping/分块语义与 tie-break 规则，不得为了提速偷换光栅定义；
     - 显存/内存控制：按 `(B_chunk, F_chunk, tile_pixels)` 分块计算，单块中间张量元素数设硬上限（如 ≤2e7 元素，超出自动细分 chunk），保证 batch=256/1024 时不会因一次性物化 `(B, F, H, W)` 四维大数组 OOM；
     - CPU 小图测试确定可重复（固定候选顺序与浮点累加顺序，z 值平局按固定 face index tie-break）；同一 `θ` 在同一 backend/device/dtype 下结果可重复。测试用解析可算的盒子投影面积、前后遮挡深度顺序做精确锚点断言，再与离线/CPU 参考光栅器抽样对比。
     - 这个光栅化器**只用于几何拟合打分与快速可视化预览**，不是物理碰撞引擎，也不是最终渲染画质承诺；报告里明确写清“twin 分数 = 几何观测一致性代理”。
   - **后端抽象与 PyTorch vs Quadrants 性能实测择优（2026-12-19 用户定调：两者谁性能更好必须实际确认，不凭经验预设）**：
     - **接口与依赖隔离**：twin 拆为“后端无关的 AST 编译产物（模板网格、面索引、关节树拓扑、共享参数表达式编译图）+ 后端算子接口（批量顶点生成与 FK、近平面 clipping 与 z-buffer 光栅化、silhouette/深度输出）”，通过 `backend="torch" | "quadrants"` 配置切换。`quadrants` 仅在选用 `quadrants` 后端时惰性导入，torch 路径不初始化 Quadrants；Quadrants kernel 遵守 `AGENTS.md` 编译约束（Options 显式 `__init__` 普通类、`@qd.func` 单出口、函数体内无 `import`），只加速几何/FK/光栅打分，不承担物理动力学。
     - **同口径基准矩阵（同机、同 GPU 型号、同 dtype/精度口径、同 batch、同视角数、同分辨率）**：batch `B ∈ {32, 256, 1024}` × 分辨率 `{128×128, 256×256}` × 视角数 `{4, 16}` × 代表性 AST 四档（① 纯 box 小柜体；② 含圆柱/多边形拉伸的原语混合；③ 多 link 关节链 + 共享参数同时变 `q` 与 `θ`；④ 含 `ConvexPart` 中等面数简化代理网格）。
     - **计时与吞吐口径（防“微基准赢、整代输”与冷启动盲区）**：分别报告：① JIT/编译与首次 warmup 耗时（Quadrants 内核编译冷启动 vs torch 首次算子加载，缓存目录冷/热两种状态分开报）；② 单次 twin 评估稳态 p50/p95 与每候选均摊 ms；③ **完整 CEM 一代端到端耗时**（含候选参数采样、共享参数映射、批量 FK/光栅、silhouette+深度+先验损失累加、elite 筛选与必要 host-device 同步，按真实 CEM 调用方式测，禁止只挑对某一方有利的子算子单独计时）；④ 峰值显存/RAM；⑤ 在 KEDA `min=0` 缩容到 0 后 worker 拉起场景下的**冷启动摊销吞吐**（含镜像内 kernel 预编译缓存预热选项的实测效果）。
     - **数值一致性与可复现前置门**：对比性能前先过正确性——Quadrants 后端与 torch 基线（及 numpy/`trimesh` 参考）在相同 `θ, q` 下顶点与 FK 误差在声明精度容差内（float32 `< 1e-5`，float64 `< 1e-9`），近平面 clipping 用例不产生轮廓空洞差异，遮挡前后顺序与平局 tie-break 一致，渲染 silhouette IoU 与深度图误差在像素量化/浮点容差内（预登记具体容差，如平均 IoU 差 `< 1e-3`、最大深度差按分辨率量化步长给阈值），固定 seed 多次运行可复现。正确性不过关的后端直接淘汰，不参与速度排名。
     - **选型决策规则（预登记阈值，测完按规则执行）**：先跑 torch 基线达到 G2 正确性门；再实现/接入 Quadrants 候选后端跑同一基准矩阵。**默认后端切换阈值建议预登记为：在目标 `world.fit` 典型负载区间（`B=256`、4–16 视角、128×128）上，Quadrants 相对 torch 的“完整 CEM 一代稳态端到端吞吐提升 ≥ 20%”（或峰值显存下降 ≥ 30% 且吞吐不降），且在计入冷启动摊销后的平均任务墙钟同样占优**（阈值数值在 G2 首周跑出 torch 基线分布后可一次性锁定进配置，之后不因结果不合预期而改动规则）。达到阈值则 `world.fit` 默认切到 `quadrants`、torch 保留为参考/降级后端；未达到则保持 `torch` 默认、Quadrants 代码作为可选后端保留或按维护成本裁剪（裁剪需记录实测依据）。无论选谁，都把完整对比原始数据（JSON/CSV）与结论表落盘进 `SceneReconBench`/性能报告并写回本计划，**不允许只用单次微基准或“理论上 CUDA kernel 更快”下结论**。
     - **适用范围**：本选型针对**云端 `world.fit` 几何/位姿 CEM 内环**；端侧 pre-grasp 局部定位仍默认 torch/numpy 小 batch（32–64）冻结几何路径（避免端侧引入 JIT 冷启动与额外运行时依赖），端侧若要引入 Quadrants 须另做端侧硬件 profile 实测，不自动继承云端结论。
     - **CI 与跨平台**：torch 基线测试保持 PR CPU CI 秒级无 GL；若保留 Quadrants 后端代码，其在 CPU 后端的小分辨率解析锚点与数值一致性测试进入 PR CI（Quadrants CPU 后端可在无 GPU 环境运行，若实测本机/CI 编译耗时超标则单独标记并说明），GPU 性能基准只在指定 Linux GPU 云任务里显式跑、结果落盘，不做 Windows PR CI 像素回归。
3. **观测损失 `fit_losses.py`**（全部返回命名分量字典，便于诊断，不只给一个标量）：
   - 轮廓/掩码项：目标 mask 与渲染 silhouette 的 soft/连续覆盖 IoU 损失 + L1 像素差（splat/覆盖率可用局部盒滤波一次近似，但主指标用硬光栅 IoU 校验）；未观测视角权重显式配置（如遮挡严重视角降权）。
   - 轮廓距离项：目标轮廓的欧氏距离场（EDT）用 `scipy.ndimage.distance_transform_edt` 离线预计算；CEM 内环以 torch 批量采样渲染轮廓点并查目标 EDT。反向“目标点 → 渲染 EDT”的精确 SciPy 计算只跑 elite/Top-K，避免每个候选都做 CPU EDT 与 host-device 同步；若以后要进全批量内环，需另写有精度对照的 torch 批量近似 EDT 并标明近似。双向截断距离比单纯像素 L1 对细小边缘偏移更敏感。
   - 深度项（R-D 或 RGB-only 有预测深度时）：只在双方有效深度像素上计算 Huber 或截断绝对/对数深度残差；跨深度不连续边缘设容忍带或降权；若源是 RGB-only 预测深度，给预测深度项相对低信任权重并在报告标 `predicted_depth`。
   - 正则与约束项：向 `θ_meas` 可信初值的弱先验惩罚（随 `measurement` receipt 置信度调整权重）、尺寸/比例上下界软约束（同时 CEM 本身采样在硬 bounds 内）、非穿透/支撑罚项（可用 AST 原语 AABB/OBB 距离快速近似预筛，最终非穿透由 L1 凸包检查裁决）。颜色/材料先按观测区域均值初始化，不把纹理 DINO 特征塞进每个候选内环；语义特征相似度只在每轮 elite / Top-K 上做低频复核（可选，缺模型权重时不启用）。
4. **CEM 优化器 `cem.py`（v1 主力，与 NeoWorld v2 一致选采样搜索）**：
   - 纯 torch/numpy 实现，显式 `seed` → `np.random.Generator` / `torch.Generator`；超参数：`population_size`（如 64–512 按维度缩放）、`elite_frac`（如 0.1–0.2）、`num_generations`、`noise_std` 初值与衰减下限、`smoothing`（分布均值/方差指数滑动平均防塌缩）。
   - 参数掩码与四类来源的优化边界（落实“解耦”而非口号）：
     - `θ_meas`：默认可信测量值**冻结**或在测量不确定度给出的窄区间 `[v - kσ, v + kσ]` 内微调；
     - `θ_fit`：开启 CEM 优化，范围由测量初值 ±范围与物理合理 bounds 交集确定，且区间不跨无意义零点（如半径/宽度恒正）；
     - `θ_asm`：默认**不进 CEM 连续拟合**（图像里根本看不见，拟合它就是过拟合噪声）；只能由 agent 在结构修订里显式改语义先验并保留 `assumed` 标签。这一条从机制上杜绝“看不见的微波炉内壁颜色被拟合成奇怪尺寸/参数”。
     - `θ_catalog`：默认冻结；目录修订走独立版本变更，若要把目录值当初值再拟合，必须产生新的 `source="fitted"` 参数与 receipt，不能原地覆盖 catalog provenance。
   - 方向门控（direction gating）：正式采样前对每个待拟合维度做 ±小步探测（用 twin 批量评估，成本极低），若该方向所有视角 silhouette/深度变化都低于阈值（不可观测方向），本轮将其冻结，避免浪费种群多样性去改不可见参数（借鉴论文 §3.3 的有效技巧）。
   - 位姿搜索 `T`：
     - 场景级初始摆放：对桌面物体默认约束底面落在支撑平面 `z = z_support`（只允许平面 `x, y, yaw`，除非观测证明倾斜/悬空），粗搜索 yaw 多起点（如 0/90/180/270° 或按朝向初测）+ 平面位置网格/全局粗撒点 → CEM 局部细化；允许的全 6D 搜索仅限显式声明 `free_6dof=True` 的目标。
     - **原生批量加速选项**：对于**几何固定、只搜位姿 `T`** 的子问题，Genesis `scene.build(n_envs=B)` 下每个 env 可以放一个候选位姿 `T_b`（`set_pos`/`set_quat` 或位姿 setter 支持 `envs_idx`），直接用 Genesis 原生批量渲染/碰撞回调评估一批位姿——因为同一批内几何 `θ` 相同、只有位姿不同，完美契合 Genesis“跨 env 共享 morphology、独立 pose/qpos”的机制。实现成可选 `NativePoseEvaluator`，在 GPU Linux worker 上与张量 twin（`torch`/`quadrants` 后端）位姿评估对比速度和分数一致性后按场景规模选用；而**不同候选几何 `θ` 不同**时，Genesis 单 scene 的各 env 共享同一 mesh 尺寸，不能假装改 per-env 顶点，这种情况必须走张量 twin（`torch` 或 `quadrants` 后端，或离线生成多 mesh 场景串行/多进程池准入）。
   - 异构原型打包（发挥你的批量 DNA，差异化于 NeoWorld 逐程序 twin）：把一批不同 `prototype_id` 的参数向量右零填充到 `(B, d_max)`，配合 `(B, d_max)` active mask 和按 AST 模板分组的指针表，使同一 kernel/矩阵链在一次前向里同时评估多种柜子/椅子/家电候选（第一版先按 AST 拓扑分组组内大 batch，再做跨拓扑 packing，降低工程复杂度）。云侧队列 `world.fit` 把多个物体的拟合请求打包成微批派给 GPU worker，提高 GPU 利用率。
5. **Top-K 原生准入与多视角不退步门（“Search in twin, admit in Genesis”）**：
   - 每轮 CEM 选 top-K（如 K=8）候选送入原生 Genesis 准入：按候选几何/关节实例化（在独立 staging 场景或子进程池，避免并发改同一 scene），做关节 sweep/穿透检查、支撑落座 settle（一定步数重力沉降后位置不漂移超阈值、无 NaN、无异常反弹）以及原生 Genesis 相机渲染与输入视角 IoU/深度复核。
   - **候选采纳规则**（确定性函数，结果写 receipt）：
     - 全局多视角综合分改善（相对当前已准入版本超过最小增益 `min_improvement`，防止数值噪声导致来回抖）；
     - **最差视角保护**：任一受保护已验收视角的 silhouette IoU 下降不得超过 `max_view_regression`（如 0.01–0.02，具体值 G2 首周用基线锁进配置），防止“正面更像了、侧面反而错了”；
     - 必须**通过 L1 几何准入和规定的原生 Genesis 检查**；未通过则尝试次优候选，全部失败则保留上一已准入版本并记 `admission_failed` receipt。
   - 参数/位姿接受历史以不可变快照保存（见 WS3），支持从任意历史 revision 一键重放并核对网格/位姿哈希。

#### 端侧与云侧分工（WS2）
- **云侧**：全部几何参数 `θ_fit` 的 CEM 拟合、初始全局位姿/布局搜索、大批量异构候选组批、Top-K 原生 Genesis 准入与多视角渲染对比图生成。运行在 GPU `world-fit-gpu` worker 池（KEDA 按该队列长度伸缩）；张量 twin 的 torch 基线天然跨平台，Quadrants 后端亦支持 CPU/GPU，同一镜像也可在离线工作站运行（后端默认选择按 G2 实测择优结果写入配置）。
- **端侧**：**只复用位姿局部拟合子集，且几何完全冻结**。端侧预抓局部定位调用同一 `twin.py` + `fit_losses.py` 位姿路径（小 batch 如 32–64 个 `ΔT` 候选，优化坐标仅局部 `Δx, Δy, Δz, Δroll, Δpitch, Δyaw` 的子集），输入仅为腕部当前 RGB-D ROI 与局部点云/深度，更新量限制在 `localization_policy.json` 的 trust region 内；端侧**永不执行** CEM 几何形状拟合或全房间布局搜索。

#### 验收门禁 G2（核心指标，全部可复跑）
- twin 正确性与性能：
  - AST → twin 网格与独立 `trimesh`/numpy 参考网格在相同解析参数下的顶点包围盒与采样顶点坐标一致（误差 `< 1e-6 m` 级容差）；批量关节 FK 与 numpy 参考 FK 在随机 `q` 下最大位姿误差 `< 1e-6`（若数值精度设 float32 则按 float32 合理容差如 `1e-5` 写明，不混用精度口径）；
  - 无 GL 光栅化器（torch 基线后端，以及若实现的 Quadrants 候选后端在各自 CPU 后端上）在解析正方形/前后遮挡盒用例上的 IoU 与深度与手算解析结果一致（离散像素误差边界内），CPU 测试完全无 OpenGL/Genesis 窗口依赖；
  - CEM 收敛测试：对隐藏真值 `θ*` 生成的合成多视图 mask+depth，从扰动初值出发能恢复 `θ`（如尺寸相对误差 `< 5%`、平面位姿误差 `< 1 cm`、yaw 误差 `< 3°`——作为合成可识别基准的目标断言，实施时按固定 seed 测试集验证，不放宽既有断言）；
  - 共享参数约束测试：拟合 `cab_w` 后依赖它的门板与把手间距同步更新且关系式残差为 0；`θ_asm` 在 CEM 前后完全不变；方向门控能冻结完全不可见参数维度。
- 性能目标（Gate target，在指定云 GPU 型号上实测后锁定数值进配置）：
  - 单 prototype 一批 `B=256` 候选在 4–6 个视角、规定分辨率（如 128×128 拟合分辨率，原生准入再用高分辨率）下 twin 评估中位耗时进入**毫秒级/十毫秒级每批**量级（报告每候选均摊 ms 与显存峰值，与 NeoWorld 报的 batch=96 下 0.60 ms/候选放在相同口径或注明差异口径下比较）；
  - **torch vs Quadrants 实测对比与后端定版（G2 必交付，不得以“未测/理论上更快”带过）**：在指定云 GPU 型号上按 WS2 第 2 项的工作负载矩阵输出两后端对比报告（冷启动含 JIT/预热、热启动稳态 p50/p95 单批与每候选 ms、完整 CEM 一代端到端耗时、峰值显存，附原始 JSON/CSV 与数值一致性核对表），按预登记的切换阈值（默认建议：典型负载整代稳态吞吐提升 ≥ 20% 或显存降 ≥ 30% 且吞吐不降，且冷启动摊销后占优）确定 `world.fit` 默认后端并写入配置与实施记录；若基准实测后某后端在某平台不可用，写明实测环境与原因，不用估算数字顶替；
  - 统计 twin top-K 与原生 Genesis 复核分数的相关性（Spearman rank correlation、top-1 一致率或 top-K 命中率）并设预登记门槛（例如 top-K 至少包含一个原生更优候选的比例下限，首周测基线后锁定），避免只在 twin 里自嗨。
- 基准验收：`SceneReconBench`（生成与防刷分指标口径见 WS1 Track B 第 4 项）上必须跑出并公开四组消融：
  1. 无 CEM twin（仅测量初值 + LLM 直接改数值）vs 加 CEM twin；
  2. 无原生准入/回滚 vs 有 Top-K 原生准入 + 最差视角保护；
  3. 参数无共享（每部件独立尺寸）vs 共享命名参数；
  4. 仅几何拟合 vs 几何拟合 + 位姿 support 约束搜索。
  报告 OCD（cm，越低越好）、`Obj@25%`、`Pair@10cm`、Framed IoU、Chamfer/深度误差、`Closed`、关节 `Axis Error`（rad）/`Pivot Error`（**同时给米制 m 与相对物体对角线归一化两种单位**，避免 NeoWorld normalized pivot 与米制混淆）、端到端墙钟时间、模型调用次数与**包含 critic 在内的全部 input/output token 数**。只有在完全相同输入集/视角数/深度设置下才与外部公开数值并列对比；自造基准上的结果只与自己的消融和基线比。

依赖与工作量估算：AST→twin 网格/批量 FK 与无 GL 分块光栅器（torch 基线 + Quadrants 候选后端实现与同口径基准对比）约 2.5–3.5 人周；CEM/共享参数/原生准入与异构打包约 2–3 人周；`SceneReconBench` mini/standard 约 2 人周（与 WS1 Track B 测量前端部分共享，合计 Phase 2 约 5.5–7 人周，可 2 人并行；含 Quadrants 候选后端实测工作量，是否保留其 kernel 由 G2 基准结果决定）。

---

### WS3 — 多智能体分治、写入作用域隔离、证据仲裁与事务回滚

#### 目标
把多智能体协作建立在**确定性的权限、并发控制、快照事务和证据验收门**上，而不是靠 prompt 恳求 agent 不要越界。场景以 `Scene Program Tree` 组织，子树 owner 并行提案、全局上下文可读、局部子树可写、跨边界变更走工单、合并先在 staging 环境验收、失败精确回滚到具体子树而不误伤已完成的好分支。

#### 复用与改造点
- 参考本地 `plugins/agents/robowits_gen/pipeline.py` 的五阶段流水线与不变量思想、`llm.py` 的 `LLMClient` Protocol + `MockLLMClient`（脚本耗尽立即 `AssertionError`，绝不在测试里给兜底假文本）。该目录当前未跟踪（C19），WS3 先在 `world_authoring/clients.py` 自含最小 Protocol/mock；只有用户同意将其独立入库后才改成复用导入。
- 视觉/多模态客户端在 `clients.py` 定义独立 `VisionLLMClient` Protocol（消息包含文本 + 图像字节/本地图像引用 + JSON schema 约束输出），核心包默认不附网络客户端（与 `robowits_gen` 一致：未注入 client 时抛 `LLMUnavailableError` 清晰报错）；测试全用脚本化 mock。
- 扩展 `src/cloud_robotics_sim/runtime/agent_hub.py` 的 MCP 模式或新增 `world_authoring/mcp_server.py` 暴露 `world.*` 命名空间工具；先修 C14 中 `sim.*` 的 `list_tools`/`serve_stdio` 不一致。所有 MCP `call_tool` 返回统一 JSON 信封与 `isError`（沿用 `agent_hub.py:127-141` 的风格）。

#### 建设内容
1. **场景程序树与目录/节点模型**：
   - 逻辑树节点：`Room`（根，房间壳参数与共享平面）→ `Region`（如台面区、橱柜区、餐桌区，含语义/空间分组）→ `PrototypeNode`（共享结构 AST 与 `θ_shared`）→ `InstanceNode`（`prototype_id` + 实例 `T` + 少量实例 override）。
   - 每个节点在 workspace 中有稳定 `node_id`（UUID 或内容无关的稳定 slug，**不要用文件路径字符串当永久身份**，因为移动子树时路径会变）和独立存储文档；文件布局仅作为物化视图：`tree/room.json`、`tree/regions/<region_id>/region.json`、`tree/prototypes/<proto_id>.json`、`tree/instances/<inst_id>.json`。
   - **依赖与跨边界关系图**：节点间显式声明关系边（`supported_by`（物体在桌面上）、`contained_in`、`attached_to`（门连柜体）、`shares_param`（共享尺寸参数）、`aligned_with`）。这张依赖图有两个用途：变更影响面分析（改桌子高度必须通知/评估上面放着的物体）和局部场景评估（重建某子树时自动加载其依赖支撑物与邻接遮挡物进 staging 场景——对应 NeoWorld“subagent 在包含依赖物的场景快照里工作”的设计）。
2. **ScopedWorkspace：ACL 不靠自觉，且防“共享参数绕道越权”**：
   - `OwnerGrant`：`agent_id` → 允许写的 `node_id` 集合（own nodes）+ 允许申请的共享参数修改权。读权限默认放开整棵树（保持全局上下文），写权限严格按 grant。
   - Agent 不直接拿 filesystem 路径写文件，只能拿到 `ScopedWorkspace` 句柄（Python API / MCP 工具）调用 `propose_patch(grant_token, base_revision, ops, evidence_view_ids, rationale)`。
   - 支持的 typed patch ops（pydantic 严格校验，`extra="forbid"`）：
     - `SetParam`（`param_id`, `new_expr_or_value`）——只能改 `fitted`/`assumed` 对应权限参数，`θ_meas` 不可由此写；所有 typed patch op 的 schema 均**不含 `source`/`provenance_ref` 字段**（`extra="forbid"` 直接拒收 agent 自带 receipt），修改导致参数值或依赖关系偏离原 receipt 时，由 coordinator 去掉旧 receipt 转 `assumed`，或挂接经可信 receipt store 按 `receipt_id` 核验的新测量/新准入 receipt；
     - `AddPart` / `RemovePart` / `ReplacePartPrimitive` / `SetPartTransform`（在指定 `part_id` 所属 prototype 下）；
     - `SetJointSpec`（`joint_id`, `joint_type/axis/limits` 更新，重算后必须过树拓扑和限位合法检查）；
     - `AddJoint` / `RemoveJoint`；
     - `MoveInstance`（`instance_id`, `proposed_world_from_object`——只是提案初值/布局意图，最终仍需视觉/物理验收）；
     - `LinkInstances` / `UnlinkSupport`（声明/调整支撑关系，更新依赖图，触发受影响支撑物复评）。
   - **权限双重检查（防路径与共享参数旁路）**：
     - 直接目标 `node_id` 必须在 `grant.writable_node_ids` 内；操作 `part_id`/`joint_id` 必须属于该 grant 覆盖的 prototype；
     - 对 `SetParam` 和任何参数化表达式修改，执行**参数影响闭包分析**：静态遍历 AST/实例表达式依赖图，找出所有引用了被改参数的 `Part`/`Instance`。如果闭包涉及不属于该 owner 的子树（例如公共 `room_height` 或跨组共享台面厚度 `counter_t`），则该 owner **无权直接执行**，harness 拒绝并自动生成 `ChangeRequest` 转交该共享参数的 owner 处理。这一机制堵住了“我只改了自己目录里的参数名，结果表达式引用了隔壁家的参数导致跨组被改”的漏洞。
   - 并发控制（乐观锁 CAS）：每个 patch 必须携带 `base_revision`。coordinator 是**唯一逻辑写者**（单进程内串行合并队列，跨云 pod 部署时只部署 1 个 coordinator replica 或用分布式锁+单主租约保证串行，数据库/对象存储记录 revision head）；若 `base_revision != current_head` 且变更与已发生 head 变更在依赖图上相交，抛 `StaleRevisionError` 并要求 agent 读取新 head 后重放；若完全不相交（不同独立子树、无共享参数交集），可以做**确定性三方合并/rebase**并记录 rebase receipt，仍须通过全量准入检查。第一版为稳妥可先采用“head 变了就要求重读重提（对不相交子树自动 rebase 直接对象级 diff）”的简单规则并配并发测试。
3. **内容寻址快照与确定性重放**：
   - 每次接受的合并生成 `SnapshotManifest`：`revision_id`（内容规范化 JSON 的 sha256）、`parent_revision_id`、规范化后的整树 AST/参数/实例位姿哈希、依赖图版本、验收报告引用、时间戳、操作来源（`agent:<id>` / `cem` / `arbiter` / `human`）、模型名称与版本（若由模型提案）。
   - 快照本身不可变；回滚**不是删除历史**，而是生成一个内容等于目标旧版本的新 revision（或把 accepted head 指针指回旧快照并记 `RevertReceipt`），完整保留审计链。
   - 可重放性契约：同一 canonical JSON 快照经 `geometry.py` + `urdf_io.py` 纯几何重放，产出的顶点/面数组（固定 float64、固定顶点顺序）哈希完全一致；URDF XML 规范化序列化字节一致（浮点格式固定如 `%.9g` 并在文档注明精度位数）。Genesis 物理 rollout 因 GPU 非确定性不承诺位精确哈希，只承诺在固定容差/阈值内判据结论一致并在报告中区分 `deterministic_geometry_hash` 与 `physics_rollout_metrics`（延续 `docs/efe/known-gaps.md` 对跨引擎/状态哈希不作虚假位精确承诺的传统）。
4. **证据驱动的 critic 与仲裁（防 LLM 互相抬杠空转）**：
   - 工具 `world.look(node_id, view_ids)` 返回并排面板（原图 crop / 当前渲染 / 深度差或轮廓差 heatmap + 当前测量框与实际构建 bbox 数值对比表）。图像用压缩 JPEG/PNG bytes 或对象存储短期 URL 传给 `VisionLLMClient`。
   - critic 返回结构化 `Finding`：`target_node_id`、`finding_type`（missing / extra / wrong_category / wrong_part_count / orientation / proportion / pose / articulation）、`claim_view_ids`（**非空列表**）、`suggested_fix_hint`（自然语言建议，**不直接执行**）、`severity`。
   - 确定性证据筛选：critic 的异议分两类处理——
     - 能被数值测量独立证实的（如该视角里目标 mask 与渲染 IoU < 阈值、构建计数 != 测量计数、包围盒尺寸与自由空间测量偏差超阈值）：直接生成 `RepairTask` 进 owner 队列，优先修复；
     - 只有语义判断、缺乏数值差异支持的（如“我觉得这个微波炉把手应该再往左一点”）：标记为 `advisory`，允许 owner 引用视图反驳；owner 采纳与否都要通过提案后的**多视角数值不退步门**，绝不允许 critic 一句话直接回滚别人已验收的几何。这条直接回应 NeoWorld 消融中 critic 大量 token 只换来 Obj@25 +0.003 的低效点。
5. **Staging 合并验收流水线（子树局部验收 + 全局集成验收）**：
   - 子树 owner 在**分支沙箱快照**中工作（逻辑 copy-on-write，只复制元数据引用，不复制大 mesh 文件）；它调用 `world.build(target_nodes)` 时，harness 把目标子树 + 其 `depends_on` 支撑/邻接上下文实例化进一个隔离 staging 场景。
   - 每次 build 产出 `BuildCard`（结构化数值卡，而非只给一句“看起来不错”）：计划/测量物体计数 vs 实际实例计数；每个实例测量 OBB vs 构建 OBB 尺寸与中心偏差；共面黑面/自交/凸包重叠告警（可复用 `trimesh`/几何距离检查，定义明确阈值）；AST 编译告警；未解析关节字段列表；L0/L1 快速结果。需要图像时渲染校准视角并附对比图引用。
   - 子树验收通过后提交给 coordinator 合并队列；coordinator 在 **staging 全局快照**应用 patch → 构建完整场景（或增量构建受影响子树及邻接体，但必须周期做全场景检查防缓存状态漂移）→ 跑**全局集成门**：
     - 所有已保留子树的 protected views 指标不退步超阈值；
     - 跨子树物体间无非预期穿透（用 WS4 L1 凸包检查在 staging 世界实例上做全场景 link-pair 筛查，包括运动到采样关节角时的邻近空间检查）、支撑关系成立（物体在支撑面上且稳定，不悬空不沉降穿桌——支撑关系在 `Tree` 里显式声明 `supported_by` 的可由几何高度 + Genesis settle 双重验证）；
     - 测量到的场景物体总数与可见实例计数一致（漏建/多建有显式 receipt 例外说明）；
     - 若涉及关节，过 WS4 关节 sweep 快速门。
   - 通过 → 原子推进 `head` 并广播新 head 给还在运行的 owner（让它们下次提案基于新 head）；失败 → 丢弃该候选合并、保持 `head` 不变，向 owning agent 的 inbox 写入带具体失败项、失败视角图引用和数值读数的 `RejectionNotice`。其他无关子树已验收成果**完全不受影响**。
   - **跨 owner 工单 `inbox` 协议**：owner A 发现隔壁 B 缺把手或挡了自己柜子，只能发 `ChangeRequest(to_owner=B, about_node_id=B_node, evidence_view_ids, requested_change_description)` 到 A 的 outbox；harness 校验 A 的 `target_node_id` 越权但请求合法后路由给 B 的 inbox；B 在自己的分支里修改并走正常验收。所有请求有状态（`open` / `accepted` / `rejected_with_evidence` / `superseded`），防同一请求死循环重复提（按内容哈希去重，同一 revision 内相同工单最多处理一次）。
6. **预算与终止策略（比 NeoWorld 更严格的交付底线）**：
   - `Budget` 硬限制项：`max_wall_time_s`、`max_model_calls`、`max_llm_input_tokens`、`max_llm_output_tokens`（**显式记录 critic 与 planner 的 token，provider 返回 usage 就累加，不返回时按 tokenizer/字符近似估算并标记 `estimated_tokens=true`**）、`max_native_builds`、`max_rounds`、`max_concurrent_llm_requests`（外加 API provider 侧 RPM/TPM 限速令牌桶，避免 429 风暴）。预算由 coordinator 在派发前**原子预留**，in-flight 请求也计入已预留额度；provider 实际 usage 返回后结算差额，输出 token 按请求上限预留，超额即停止派发新工作，不能靠各 worker 本地计数形成并发超支。
   - **默认执行计划**：第 1 轮规划 + 分治并行建模（含定向子树 fit）→ 全局 critic 一次（或只看高误差节点）→ **仅对存在客观数值/物理违约的子树开启定向修复轮**（最多 `max_repair_rounds`，默认如 2 轮而非全树固定 5 轮）；已达标且无争议的子树冻结不烧 token。
   - **预算耗尽/超时/异常终止行为**：永远选择当前 **head 上已通过全部门禁的最高分快照**交付，并在 `selection_reason` 写明 `budget_exhausted_best_validated`（或正常收敛 `converged`）。如果预算在连一个完整已验收场景快照都没产出前耗尽，则任务状态返回 `failed_incomplete` 并附已有部分成果路径供人工检查——**绝不学习 NeoWorld `harness_budget_fallback` 那样把“最近完成的未入选 preview”直接当交付结果**（论文 A.3 末尾自曝了这一 fallback 行为）。
7. **MCP 工具面（`world.*`）与异步长任务**：
   - 工具列表（全部走 `list_tools()` JSON Schema + `call_tool()` 分发，stdio 与本地 Python 共用同一 dispatch 保证行为一致）：
     - 只读类：`world.tree.get`、`world.node.get`、`world.measure.get`、`world.look`、`world.plan.topdown`、`world.jobs.status`、`world.revisions.log`；
     - 动作类：`world.propose_patch`（同步快速返回接受/拒绝 receipt 或返回 staging 验证 `job_id`）、`world.fit.request`（提交 CEM 拟合任务，返回 `job_id`）、`world.build.staging`（返回 `job_id`）、`world.critic.request`（提交 critic 任务或内部由 agent 直接看 `world.look` 自审）、`world.inbox.list`、`world.inbox.send_change_request`、`world.session.finish`（声明完成并列出遗留不确定项，harness 独立核验后才接受 finish——agent 说“做完了”不算真做完）。
   - **长任务一律异步 `job_id`**：Genesis build、CEM 拟合、原生准入、批渲染可能耗时数十秒到分钟，绝不让 MCP stdio 调用同步阻塞几十分钟。Job 由后端执行器（本地进程池或云队列 `ArtifactStore` + queue handler）执行，状态写持久 store（`queued` / `running` / `succeeded` / `failed` / `cancelled` / `timeout`），`world.jobs.status` 查询进度与结果引用。`serve_stdio` 默认进程内 JobExecutor（受限并发 + 超时强杀子进程）便于本地开发；云部署配置远程队列 executor。
   - 安全与沙箱：所有文件读写都被约束在会话 workspace root 内（`Path.resolve()` 后 `is_relative_to(root)` 校验，防符号链接逃逸）；用户给的外部 Python 脚本（例如数据集的 `static.py`）默认**不执行**，只有显式开启 `--allow-legacy-script` 的一次性转换工具在独立无网络、资源限额（CPU 时间、内存、墙钟超时、非特权 uid、只读输入挂载）的容器中运行，提取输出网格后再转 AST/AssetBundle，主 agent loop 永远不 exec 任意代码。

#### 端侧与云侧分工（WS3）
- **云侧**：coordinator、workspace 快照库与 ACL、并行 LLM/VLM worker（凭据存云 Secret，专用 LLM worker pod 配独立 ServiceAccount 与 egress 策略）、MCP/API 接入网关、staging Genesis 验收池（CPU 几何准入 + GPU Genesis 原生构建/渲染验收）、job 状态存储与审计日志。
- **端侧**：
  - 运行时不跑 WS3 多智能体（不在机器人工控机上跑 coding agent 循环改世界代码）；
  - 提供只读的本地 inspector CLI/轻量本地 web 页面，供现场操作员查看待激活 `WorldBundle`/`SkillBundle` 的 diff（哪些物体尺寸/位置/任务步骤变了、哪些参数是 `assumed`、云侧验证报告结论），并执行“批准下一回合切换 bundle”或“拒绝并保持 last-known-good”；
  - 端侧遥测（见 WS5）经 HTTPS 回流云侧后，可以在**离线/异步的下一轮次**触发基于失败证据的定向结构或布局修订（如某个把手抓取点经常偏 2 cm、某容器 opening 标定偏小），但新 patch 必须重新过完整云侧 WS3/WS4/WS5 验收门和发布审批后才成为新 bundle。

#### 验收门禁 G3
- 对抗与并发测试（全部在 `tests/world_authoring/` 离线跑，无网络、无 LLM API）：
  - 越权写自己 grant 外的 `node_id`/`part_id` → `ScopeViolationError`（测试覆盖率 100% 拒绝，0 次写入落盘）；
  - **共享参数旁路测试**：owner A 修改自己名下的局部参数/引用，但其表达式闭包会影响 owner B 子树的部件 → 被拦截并自动转 `ChangeRequest`；
  - 伪造 `source="measured"`、引用不存在的 `evidence_view_ids`、patch 带未声明字段或恶意表达式（`__import__`、`().__class__`、超深嵌套、超大指数）→ 全部被 schema/expr 校验拒绝，无代码执行；
  - 两个 mock agent 并发从同一 `base_revision` 提交相交 patch → 不发生丢失更新（串行化后一个成功推进 head，另一个收到冲突或 rebase 后仍保留双方不冲突改动）；不相交 patch 按定义合并成功；
  - critic 无证据异议不触发回滚；构造“修改某参数提升视角 1 IoU 但使视角 2 IoU 下降超过阈值”的 patch → 被最差视角保护拒绝且 head 回滚/保持不变，其他已验收子树哈希完全不变；
  - 预算耗尽测试：设置极小 `max_model_calls` 或 `max_wall_time_s`，断言返回快照必须是历史已通过验收的快照（或与旧 head 一致），绝不返回未过验收的最新草稿；
  - 可重放测试：随机抽 20 个历史 `revision_id` 重建 AST 几何与实例位姿，canonical 几何哈希与记录完全一致。
- MCP 一致性测试：`mcp_server.list_tools()` 返回的工具名集合与通过 mock/真实 MCP server 注册的工具名集合严格相等（若安装 `mcp` extra 则同时跑 stdio/内存 client 往返测试，用 `tests/optional_deps.py` 的 `mcp` skip guard；核心 dispatch 测试不需要 `mcp` 包）。
- `SceneReconBench` 同模型、同输出 token/预算对照实验（云任务 `slow` 报告）：single scene agent vs scoped parallel tree（同 NeoMCP 类工具面），报告 `Obj@25%`、`Pair@10cm`、OCD、跨子树穿透率、`Closed`、每场景 input/output token（含 critic）与墙钟时间。明确把“层级/分治（equal-token）”、“数值证据 critic”、“定向修复轮”三者拆开做消融，对应 NeoWorld Table E.5 的实验设计但补上 critic token 统计。

依赖与工作量估算：schema/快照/CAS/ACL/参数闭包与 workspace 约 2–2.5 人周；staging 合并验收、inbox、预算仲裁与 MCP 异步 job 约 2–3 人周；对抗测试与基准消融执行约 1 人周（Phase 3 合计约 4–5 人周，依赖 G0 契约、G1 静态/几何门，原生 Genesis 准入复用 G2 接口）。

---

### WS4 — 可交付资产标准与几何/关节/物理准入门

> 本节标题编号 WS4 与你的第 4 点一一对应（全文 WS1–WS6 章节顺序与你的六点一致）。**实施排期上，WS4 与 WS1 Track A 提前到 Phase 1 共同先行**，因为它是外部 URDF 资产入库、WS2 重建产物物理验收和 WS5 任务预演的共同地基。具体先后顺序见第 7 节路线图。

#### 目标
建立平台统一的 `AssetBundle` 交付标准与“准入门”：任何进入平台对象库、任务生成或下发到端侧的资产，必须带有可检查的闭合碰撞几何、显式关节、物理合理且标出来源的质量/惯量/驱动参数、以及**在目标引擎 Genesis 里实际验证过**的报告；不合格资产进入显式复核队列，绝不静默放行。

#### 复用与改造点
- 原地升级 `plugins/predictors/articulation_gen/`（保留在 `scripts/plugin_test_dirs.txt:19` 白名单内，现有公开导出与测试意图保持，不因升级删除断言）：
  - `plugins/predictors/articulation_gen/core/joint_spec.py`：向后兼容扩展字段（如 `limit_source`、`damping`/`stiffness`/`friction` 可选字段，带默认值，旧位置参数构造不变）。
  - `plugins/predictors/articulation_gen/core/export_urdf.py`：新增可选参数（如 `collision_mode="box"` 默认保持旧函数兼容，新增高层包导出函数固定用 `convex`），支持多 `<collision>` 凸包 mesh 引用、真实 `<origin>` COM 与非对角惯量、显式非零 `effort`/`velocity`/`damping`、可选 `<mimic>`（实施时先核实 Genesis 1.6 对 URDF mimic 的支持，未支持则在资产层声明约束并用运行时耦合或拆独立关节处理，不盲目写 XML 属性）。
  - `plugins/predictors/articulation_gen/core/estimate.py`：扩展水平轴 revolute 初估与轴线优化；`plugins/predictors/articulation_gen/core/verify.py` 升级 `GenesisVerifier`（新 v2 实现可放 `src/cloud_robotics_sim/world_authoring/verification.py` 供核心测试与对象库共用，`articulation_gen` 包一层薄兼容导出，避免核心 `src` 反向依赖仓库根 `plugins` 目录）。

#### 建设内容
1. **几何完整性、凸分解与“凹腔不被封死”**：
   - 静态检查：按 link 独立检查 visual 与 collision mesh 索引闭合性（每条边恰好被 2 个面引用为闭合 2-manifold 判据之一，非流形边 >2 单独报告）、法向一致性、正体积、非退化面积、坐标有限性；只缝合容差内重合接缝，不把独立运动 link 合并。
   - 自产 AST 几何的先天优势：AST 里的 `Box`/`Cylinder`/凸多边形拉伸本身就是凸体或易拆凸体，`Part` 的碰撞直接是凸子体列表，无需先合成凹网格再猜凸分解。对导入的非凸任意网格（如外部 `.glb` 或复杂件）调用内置 `coacd` 适配器，参数显式记录进 `manifest.json`（如 `threshold`、`max_convex_hull`、`max_ch_vertex`、`seed=0`、`preprocess_resolution`/`resolution` 有内存上限）；限制单件 CoACD 最长耗时与面数（超大 mesh 先做保体积/保 bbox 的简化并记录简化比）。
   - **容器内腔保护规则**：对碗、杯、锅、篮、抽屉内腔、微波炉腔体等可能被标注 `containable` 的物体，禁止以“单凸包通过闭合检查”视为合格碰撞。优先采用 AST 腔壁分解（底板 + N 段侧壁凸条，显式留出开口）；外部网格经 CoACD 分解后，跑**物理开口功能测试**：
     - 根据资产尺度与标注 `opening_size`（无标注时由几何腔口测量估计并标 `assumed`）选择一组测试小球（例如直径为估计开口短边的 25%–40%）；
     - 在 Genesis 中让小球从开口正上方中心落入并 settle，判据：≥规定比例的小球最终停在**内腔底部区域**（球心位于内腔包围区域且低于开口平面一定阈值，而非停在凸包封死的顶面上）；
     - 未通过者**不得写入 `"containable"` affordance**，并进复核队列（对应 `AGENTS.md`：“安全相关元数据……必须与实际行为一致，不得用元数据代替运行时保护”及资产标注真实性）。
2. **质量、惯量与摩擦/驱动参数**：
   - `physics_props.py` 计算 union 质量属性（重叠体素并集积分基线 + 可选 `manifold3d` 精确布尔并集核对），输出非零质量、COM、对称正定惯量张量（检查 `Ixx, Iyy, Izz > 0` 及主惯量三角不等式 `I1 + I2 >= I3`），URDF `<inertial><origin xyz="com_local" rpy="0 0 0"/>` 与 `<inertia>` 非对角项一致写出；实现单测用一个已知解析解的偏心长方体 + 重叠双盒组合验证 COM/惯量误差上界。
   - `physics.json` 为每个物理量记录 `provenance`（`density_prior` / `measured` / `catalog` / `assumed`）和材料映射版本；摩擦/材质可调用现有 `robomat` 映射适配（参考 `object_library.py:46-79` 的安全 fallback 写法），无映射时显式给默认值并标 `assumed`。
   - 驱动参数去危险化：替换硬编码 `effort="50" velocity="2"` 为按关节类型/尺度的有上限参数表（如小家电旋钮、抽屉滑轨、柜门、重门不同上限），并设策略硬顶；`<limit effort=... velocity=...>` 永远有限、非零。
3. **关节限位与语义可信度**：
   - 明确区分三种限位来源并写入 `limit_source`：
     - `collision_clearance`：几何碰撞自由区间边界（它只是“几何上不撞”的区间，不等于机械限位，继承 NeoWorld A.4.2 的有益区分）；
     - `prior`：类别先验或 agent 声明未经视觉证实的区间；
     - `measured`：来自运动序列/真实机构观测验证的区间。
   - 几何 sweep 不再只试“两条竖直棱选一”：对候选轴向和 pivot 做参数搜索（轴向角度网格/局部优化 + 候选 pivot 线），用批量 FK 对候选转角采样（如每关节 64–129 个样本）评价可动行程、碰撞自由空间与保持装配约束，输出连续区间或标注多区间/卡滞点。
4. **三级准入门（`verification.py`）**：
   - **L0 静态门（纯 CPU，毫秒–秒级，全 CI 可跑）**：包结构、路径无逃逸、manifest sha256、许可证字段、XML 解析与 joint-link 引用完整、运动树无环单根、数值全有限、惯量正定性、effort/velocity 非零有界、凸包确实为凸（顶点-面半空间检查容差内成立）且闭合、link 数/关节数/碰撞顶点总数在预算内。
   - **L1 运动学批量 sweep 门（纯 CPU / numpy 权威实现 + 可选 `qd_rbd` 加速交叉验证）**：
     - 用 `scipy.stats.qmc.Sobol` 生成确定性的单关节扫掠 + 多关节组合样本（同时覆盖所有关节联合处于中位/上限/下限等极端角点）；
     - 批量 FK 得到每个样本的所有 link 世界位姿（写一份 numpy 参考 FK 作为测试金标准；`qd_rbd` 批量 FK 开启时与其交叉核对一致性，处理 `joint ≤ 63` 与 1-dof 类型范围——超 63 关节资产使用完整 numpy 运动树，不任意拆子树牺牲跨子树碰撞检查）；
     - 在真实凸碰撞体上做碰撞检测：粗筛用世界系 AABB/OBB 重叠，**无额外依赖的权威基线用凸多面体分离轴定理（SAT，面法向 + 两边方向叉积候选轴）判定是否相交**；`manifold3d` 可用于双精度布尔交集体积与穿透量交叉核对。射线/抽样顶点-半空间只能做诊断，不能作为“无碰撞”的充分判据（交叉穿插可以没有任何顶点进入对方）。穿透深度若采用近似算法必须在报告标 `estimated`，并加“两个长盒十字穿插但顶点均不在对方内部”的反例测试。按归一化穿透深度阈值报告经 receipt 豁免的安装界面对其余碰撞对。注意：检查目标不是“任何接触都算失败”（门关闭状态本来接触门框密封面），而是检查**运动过程中非预期侵入深度超过界面裕量阈值**与部件脱钩（link 相对装配偏移异常）。
   - **L2 Genesis 动态与物理压力门（目标引擎实测，子进程隔离）**：
     - 复用并升级 `GenesisVerifier`：URDF 加载进 Genesis articulation，**精确 joint name → dof index 映射**（修 C8），检查 `dof` 数量与预期一致；驱动关节在采样点间往返 ramp 而不只从零拉到 `upper`（能抓回程卡滞/间隙/铰链侧镜像错），记录最大跟踪误差、是否达到目标、非有限值、地面/支撑穿透；
     - **记录并限制峰值关节驱动力/力矩**：不能只看 `qpos` 到位——若控制器靠超大 PD 力把门“硬顶穿障碍”，位置跟踪仍达标。统计最大关节执行器力/力矩（按 Genesis 可读取的执行器/约束力接口实测封装并写契约测试），若持续顶在 effort 上限且关节速度≈0（卡死征兆，结合 `genesis_compat.check_joint_stuck` 或自实现明确定义的卡滞判据）判失败或进复核；
     - 自碰撞检查与邻接豁免策略一致；对比关闭自碰撞（仅用于几何 sweep 对照）与开启自碰撞的动态差异写入报告；
     - 可选物理 profile（云任务 `slow` 批量跑，对应 NeoWorld 数据卡的 drop/incline/shake 思路但直接在你的 Genesis 里跑）：自由物体 `drop_test`（规定高度落下后无爆炸/不反弹飞出场外）、`incline_test`（斜面静摩擦保持或受控滑动，按材质类别标定期望区间）、`shake_test`（支撑台正弦激励后组装不散架/不飞散，关节不超限爆炸）。
   - **执行隔离**：每 chunk（如 8–16 个资产，按资产复杂度配置）起一个独立子进程运行 Genesis 验证，进程内只 `gs.init` 一次（复用 `genesis_compat.genesis_init`），子进程退出即彻底释放显存与 context（沿用 `expand_object_library.py` 的 VRAM 隔离思想并推广到 URDF rollout）。Linux 云 GPU worker 跑大批 L2；PR CI 只在 CPU（或 tiny fixture）跑少量合成资产的 L0/L1 与少量 L2 smoke，物理像素渲染测试不做或放 Linux 专用 job。
5. **入库报告与状态机**：每个资产状态 ∈ `candidate`（未跑完 L2）/ `admitted` / `review_required` / `rejected`；`batch` 输出 `results.json`、`review.jsonl`（兼容 `articulation_gen` 习惯）与机器可读汇总（含 auto acceptance 分母定义：总是除以**输入总数**，不允许把执行失败的资产从分母剔除——这一点比部分文献“只对成功执行样本算质量指标”的口径更诚实；同时附报 `among_executed` 指标供分析）。

#### 端侧与云侧分工（WS4）
- **云侧**：全部 L0 批处理、CoACD 凸分解、体素/CSG 质量属性计算、L1 高采样 sweep、L2 独立子进程 Genesis rollout 与 drop/tilt/shake 压力测试；`build_asset_manifest --check` 与打包签名/哈希；K8s CPU `world-build` 队列与 GPU `asset-verify-gpu` 队列独立伸缩。
- **端侧**：只接收状态为 `admitted` 的 `AssetBundle`（或含它们的 `WorldBundle`）；本地做包完整性/哈希/资源预算（最大面数、最大关节数、最大纹理内存）检查与一次快速 Genesis 本地加载 smoke，live 激活前另验发布签名。端侧不做网格修复、不跑 CoACD、不修改物理参数；本地 smoke 失败则拒绝激活并自动回到 `last_known_good`。

#### 验收门禁（并入 G1，部分在 G4 前复核）
- L0/L1 单元测试离线全绿，覆盖：重叠 hull 不重复计体积的解析/数值对照、非对角惯量与 COM 平移正确性、凹杯/碗多壁凸分解通过开口球落入测试而单凸包封盖方案**被测试证明会失败**（防止测试本身恒真）、错误 `effort=0` 或越界 effort 被 L0 拒绝、错误 dof 子串名不再错配、`smoke_imported_objects` 空类/缺失 URDF 实例退出码非 0；同时运行已有 `tests/robotwin/test_object_library.py` 与 `tests/tools/test_import_generated_objects.py` 确认原 GLB 索引与类接口契约未被破坏。
- Genesis 集成测试遵守单进程一次 `gs.init` 或子进程隔离，Windows 物理测试按 `plugins/solvers/conftest.py` 同款方式避免真实离屏 GL context；验证 `GenesisVerifier` 对“故意把铰链轴放反/镜像”的合成柜门能判失败（修复 `articulation_gen` README 已指出的镜像铰链问题在凸包/动态自碰撞下真正有效）。
- NeoWorld-10K 导入报告显式公开通过率与拒绝原因分布，不隐藏失败样本。

依赖与工作量估算：核心 L0/L1/物理属性/凸包与 URDF 导出升级约 2.5–3.5 人周；L2 GenesisVerifier v2 与压力 profile 约 2–3 人周（与 WS1 Track A 重叠部分合计后，Phase 1 总盘子约 4–5 人周，可两人并行拆“几何/物理属性”与“Genesis rollout/入库兼容”）。

---

### WS5 — Real-Sim-Real：物理预演、局部重定位、柔顺接触与安全端侧运行时

#### 目标
把重建/入库的世界变成能在真机上闭环干活的系统，同时发挥你在**大规模并行预演、RL 策略训练、判据验证、ONNX 部署漂移检查**上的长处：
- 云侧用真实物理接触（无粘抓 teleport）和大规模域随机化（DR）预演并改进任务程序或训练 specialist 策略；
- 端侧用最新腕部 RGB-D 做**局部目标位姿重对齐**，用**导纳/柔顺接触控制**跟随真实门轴/抽屉机构，用**三层安全防线**保证任何云端/LLM 指令都不能越界伤人或损物；
- 云端断网时端侧仍能安全执行已发布 bundle；真机实验的“纯仿真零真机预调”与“有真机预调”严格分列报告。

#### 前置诚实声明（写进代码注释、文档与所有报告页脚）
1. 当前仓库**没有真实机械臂驱动**（C10），本计划先交付完整可测的 `RobotIO` 协议、`DryRunRobotIO` 与驱动独立 Genesis plant 的 `GenesisRobotIO`（在环仿真 HIL）。真实硬件适配器必须在用户确认机器人本体、SDK/总线接口与安全认证条件后作为单独里程碑开发，CI 只用 mock SDK 与录制数据回放测试。
2. 现有 `GenesisArmSink` 含粘抓/teleport 语义（C9），**不得用于任何物理预演准入或成功率统计**。Phase 0 即更新其 docstring 警示；Phase 4 新建 `PhysicsArmExecutor`，并在测试里用插桩断言**整个物理 rollout 期间被操作物体的 `set_qpos`/teleport 调用次数为 0**。

#### 建设内容

**A. 云侧物理预演与任务程序合成（`rehearsal.py`、`task_program.py`）**
1. **`TaskProgram` 强类型 AST（禁止自由 Python 上真机）**：
   - 顶层结构：`metadata`（`program_id`、版本、适用 `world_bundle` 约束/类别规则、目标机器人配置要求）、`params`（有类型和上下限的命名常量，如抓取高度偏移、目标力阈值，端侧允许现场调的参数必须显式列入 `tunable_on_edge` 白名单并受限幅约束）、`states`（命名状态 → 动作 primitive 列表/子图转移）、`initial_state`、终态 `success`（引用真判据 `success_spec`）与 `abort`。
   - Primitive 类型（v1 闭集）：
     - `wait_settle`（步数/时长上限）、`scan_pose`（移动到预定义安全观察位姿并触发端侧 localizer 更新指定实例位姿，带最大修正门限与失败转移 `on_fail`）、
     - `move_cartesian`（目标 `frame` 引用：可以是固定 `world` 坐标、相对某 `instance` 局部坐标的偏移 `offset_local`，或关节命名帧；包含位置/姿态容差、最大速度/加速度、接近方向、避障选项）、
     - `move_joints`（预定义命名关节构型如 `home`/`pre_scan`，目标值必须在 `safety_profile` 限位内）、
     - `grasp`（目标 `instance_id`、夹爪闭合策略、最大闭合力/力矩与最大闭合时间、**物理夹持成功判据**：夹爪宽度处于该物体预期夹持宽度带内 + 手指与物体存在有效接触力/接触对且提升至检查位后目标物体高度随动增加达到阈值——防“夹空了但状态机以为抓到了”）、
     - `release`（张开到目标宽度、确认目标已静置/脱离或完成放置判据后再后撤，后撤方向显式指定防带倒物体）、
     - `admittance_pull` / `admittance_push`（参考帧/目标实例的把手局部轴、初始拉动方向、最大行程、期望末端力上限、允许拉力方向随实测关节角或力方向旋转的最大范围、导纳参数引用——用于开门/抽屉而无需精确铰链动力学模型）、
     - `press` / `insert`（可用导纳限力或引用 bundle 内的 ONNX specialist policy 子原语）、
     - `gripper_width`（在安全 gripper 限值内设宽度）、`verify`（检查平台谓词或子条件）、`confirm_human`（风险标签触发时请求现场操作员确认；自治评测模式下按 `freefall` `autonomous=True` 语义把需要确认的动作转为拒绝/中止而非放行）。
   - 每个 primitive 强制带 `timeout_s` 与显式 `on_timeout` / `on_fail` 转移（如 `re_scan` 最多 N 次后 `abort_safe`）；静态检查器拒绝无界循环（除非有显式最大迭代计数）、未定义状态跳转、引用不存在的 `instance_id`、缺少 `safety_profile` 或安全限值超出硬件 profile 的程序。这样 LLM 再“会写代码”，产出的也只是受限状态机图。
2. **物理执行器 `PhysicsArmExecutor` 与真判据判分**：
   - 运动执行：在模拟预演中用 Genesis entity 关节位置/阻抗控制，目标经速度/加速度限幅生成平滑轨迹；每次 `move_cartesian` 做逆运动学（优先复用 `RobotEmbodiment` / `genesis_compat` 兼容接口或 Genesis `.inverse_kinematics`，记录 local solver 收敛误差与关节限位裕量；多解歧义时用当前构型热启动最小范数步，防关节跳变翻转）+ **路径段碰撞检查**（将轨迹离散成若干中间构型，用批量 FK + WS4 凸包检查对场景障碍物做干涉检查；撞则判路径不可行，尝试绕障中间点或用 `plan_with_fallback` / 规划器重新规划）。
   - 抓取物理验证：夹爪闭合后读取手指与目标实体的接触信息——复用 `backend/base.py:392` `get_contacts(with_entity=..., envs_idx=...)` / Genesis 1.6 接口封装（注意 `AGENTS.md` 提到的 `get_contacts` 修复与 link 净力惰性计算行为，写契约测试验证返回非空且形状正确，不靠未经测试的属性名猜测），检查目标物体与左右手指/指垫存在接触；提升阶段检查目标物体世界高度增量与夹爪末端高度增量跟踪（如相对滑落小于容差），**绝不调用 `set_pos`/`set_qpos` 把物体绑到手上**。
   - 判分独立性：预演是否成功由 `success_spec`（平台 `core/success.py` 已有谓词体系或 `EfeVerdictCondition` 约定的 verdict 字段）在 rollout 末或持续满足窗口后独立计算；状态机自己进入 `success` 状态而谓词为 `False` 时，回合结果一律记失败并诊断 `state_machine_false_positive`。若需要自然语言/任务级复合判据代码，使用类似 `core/metric_gen.py` 的 `MetricSandbox` AST allow-list 机制，且同样受安全限制。
3. **分布级预演（用并行规模替代“单场景练 38 遍”）**：
   - 每个候选 `TaskProgram` 在云端批量 Genesis 环境中并行跑多组 seed，DR 维度显式配置且分 train/validation 两组 seed 集（防对评测 seed 过拟合）：
     - 物体初始平面位姿/朝向扰动（范围可配，如桌面 ±0.10–0.20 m、yaw ±30°–90°，不重叠约束采样参考 `datagen/episodes.py` 的间距拒绝逻辑）；
     - 关节摩擦、阻尼、限位偏移、门 latch 脱开力阈值扰动（在合理物理区间内，例如阻尼/摩擦 ±30%–50% 量级，具体区间按资产类别表配置）；
     - 相机外参/观测噪声（深度高斯噪声、像素级 mask 边界腐蚀膨胀、局部遮挡）；
     - 来自 `wfc_scenes` 或布局采样器的多桌面/家具排布变体与 `task_mutation.py` 启发的干扰物增加（在目标工作空间可容纳前提下）。
   - 评估直接复用或封装 `batched_seed_search`（`seed_search.py:69`）的批处理模式 / `GenesisVectorizedEnv` + `VecTask`（当程序与状态机张量化收益大时，实现 `VecTask` 版原语执行器；注意 `VecTask.step` 约定由任务实现推进 `scene.step()`，把状态机编译成 batched tensor 阶段计数器即可整批并行执行同一状态机在不同初始条件下的不同分支——`dones` 的 env 走 auto-reset 或 mask 冻结。为保证 CPU 开发调试可读性，先交付清晰的分支解释器版本并用批量环境池并行跑，再对热点任务做张量化 `VecTask` 版本，两种版本在同一组 seed 上做轨迹一致性测试）。
   - 准入指标：不仅看平均成功率，还报告 `success_rate`（均值与 Wilson 95% 置信区间——纯 Python/numpy 可算 Wilson 区间，无需 statsmodels）、`p10/p50/p90` 回合时长、最大关节力矩/接触力峰值、碰撞/联锁拒绝次数、按失败码分类的失败率。候选程序进入 `SkillBundle` 的云侧门槛由 benchmark config 预先固定（Gate target 例：名义 validation seed 成功率下限、压力 DR 成功率下限、安全联锁触发误报率为 0 或经审核为零非预期触发；首周测基线后锁值）。
4. **学习策略补充原语（你的 RL 长板补 state machine 短板）**：
   - 触发条件（止损纪律）：某接触子原语（如精细插笔、易滑落瓶抓取、复杂形状稳定抓持）在固定参数/轨迹搜索预算内，`PhysicsTaskEnv` 分布级成功率仍低于预登记下限，且失败聚类显示是连续接触控制问题而非纯定位问题 → 为该子原语训练云端 specialist policy，**而不是让 LLM 无限改 if-else 状态机参数**。
   - 云端训练：用 `VecTask` + rsl-rl PPO（`core/vec_rsl_rl.py` 现成）在 Genesis 并行环境里训练，观测只用端侧真实可得的量（关节状态、夹爪宽度、腕部 RGB/深度或点云、目标相对位姿估计——**训练时可用特权信息做 critic（asymmetric actor-critic）或 teacher-student 蒸馏，但部署给 actor 的输入必须与端侧可获取观测严格一致**）。
   - 导出与端侧适配：使用 `deploy_drift` 的 ONNX 导出思路扩展通用 actor 导出包装（`export_onnx` 当前默认输入输出名写死 `"state"`/`"out"`（`export.py:50-53`），实施时增加可选 `input_name="obs"`/`output_name="action"` 参数且默认值不变以兼容旧测试），跑 `quantize_dynamic_int8` 与 `drift`（比较 PyTorch fp32、ONNX fp32、ONNX INT8 在相同观测轨迹上的输出漂移与动作抖动；policy 对量化敏感时默认部署 fp32 ONNX，INT8 只有在 Genesis 闭环成功率不掉出门槛时才启用）。端侧只需 `onnxruntime`（随 `[deploy]` 或精简 edge extra 安装），**不安装 torch 训练器或 rsl-rl**。

**B. 端侧局部重定位 `edge/localizer.py`（每次抓握前“看一眼再抓”）**
- 输入：当前腕部 RGB-D（或固定相机 + 当前关节角经手眼链得到的 `world_from_cam`）、待定位 `instance_id`（必须在 `localization_policy.json` 允许列表中）、上一已相信位姿 `world_from_object_prev` 与当前关节/机器人基座状态。
- 四步确定性流水线（无任何 LLM/云端调用）：
  1. **新鲜度与坐标自检**：图像/深度时间戳与当前机器人状态时间差 `<= max_obs_age_s`；`world_from_cam` 由当前时刻编码器 `q`（而非移动前缓存的旧 `q`）+ 最新手眼矩阵计算；相机内参与 bundle/标定匹配。
  2. **ROI 提取目标观测点云/深度**：先用 `T_prev` 把资产碰撞/视觉点集投影到当前图像得到预测包围框并外扩 margin 作为初始 ROI（避免每帧全图跑重型分割网络）；在 ROI 内用深度阈值背景剔除（距预估表面深度窗内的点保留）、法向/平面去除（桌面平面已知，剔除桌面深度带）、空间连通域筛选保留与预估位置最近的簇。若目标遮挡超过设定比例或 ROI 内有效点数不足 → 返回 `relocalize_failed(reason="insufficient_points")`，由状态机决定换一个 `scan_pose` 观察位再试一次（最多 `max_rescan` 次），仍失败安全放弃本回合。**绝不在点不够时硬用 `T_prev` 假装看到了**（若状态机策略明确允许小扰动内回退 `T_prev` 直抓，也必须显式标注 `fallback_no_observation` 并在评测统计中单列，不混入真重定位成功口径）。
  3. **局部几何配准 + 位姿 CEM/坐标下降精修**：先用 ROI 点云对资产局部模板点云跑 Kabsch 粗对齐（限制旋转候选在初值附近分支，防对称物体 180° 翻转歧义——对称轴候选枚举固定小集合）+ `scipy.spatial.cKDTree` 迭代最近点（ICP，限制最大对应距离、剔除离群点）；再用 WS2 的纯 torch 冻结几何 twin 投影渲染深度/轮廓与 ROI 观测做 1–2 小轮局部位姿细化（batch 32–64）。
  4. **信任域裁剪与接受门**：计算 `ΔT = inv(T_prev) @ T_new`；任何自由度修正量超过 `localization_policy.json` trust region（如平移 ≤0.15 m、旋转 ≤20°，数值按任务配置）直接判失败或拒绝该维超限分量（推荐整体拒绝更保守，防止把错误匹配截断成一个看似合理的小错误）；同时检查配准残差中位数/RMS、有效 inlier 比例、点云重叠率。通过后返回 `LocalizedPose`（含 `world_from_object`、协方差/残差指标、inlier_ratio、时间戳、`source_observation_id`、`bundle_sha256`）并写端侧日志 receipt；端侧只更新当前回合内存里的实例 `T` 缓存，**不改磁盘上不可变 bundle 的几何/初始位姿文件**。

**C. 端侧柔顺/导纳接触控制 `edge/admittance.py`**
- 控制律（离散实现，全部矩阵正定性与维度启动自检）：
  `M_d · a_cmd = F_ext_est - D_d · (v_actual - v_nominal) - K_d · (x_actual - x_ref)`，每个控制周期对期望位姿增量做积分，带 **anti-windup**（位置积分偏差超上限时停止继续累积并/或回拉积分状态）、速度上限、单周期位置增量上限、末端力/力矩硬上限。
- 外力估计接口 `ForceEstimator` Protocol，支持两类实现：
  - 有腕部六维力/力矩传感器：读取传感器 wrench，扣除工具重力与零偏（提供 `calibrate_tool_wrench` 在静止自由空间姿态采集均值作为偏置，测试验证偏置扣除后零输入输出在噪声带内）并转换到控制坐标系；
  - 无六维力传感器、只有电机电流/力矩（如 AgileX Piper 路线）：用 `qd_rbd.rnea` 或厂商重力/动力学补偿模型计算自由空间期望力矩 `τ_model(q, q̇, q̈)`，残差 `τ_ext ≈ τ_measured - τ_model` 经雅可比转置伪逆转为末端估计外力（`J^T` 条件数过大即近奇异位形时降权或拒绝启用高增益导纳，并做工作空间奇异位形规避）。`qd_rbd` 的 C 后端适合无 `fext` 的模型力矩计算；其 README 明确 **C 后端暂不支持 `fext`**，需要外力项的交叉验证走 Quadrants 后端，不能混写。电流残差还要标定关节摩擦/驱动器偏置并低通滤波，未标定置信度不足时只允许低速低力模式。`qd_rbd` 在核心 wheel 外位于 `plugins/solvers`，端侧默认以 `src` 内纯 numpy/scipy 的最小 RNEA/雅可比实现独立可用，`qd_rbd` 只作可选加速后端。
- 门/抽屉/铰链操作专用策略（复用 NeoWorld“接触收敛机构误差”的思想，但保持物理诚实）：
  - `admittance_pull` 只要求一个初始拉出方向与最大行程估计，不要求从图像精确恢复铰链轴距或阻尼；随着实测关节/末端位置变化或接触力切向角变化，按受限规则更新拉力方向（方向更新率与最大累计旋转角设限，防止被瞬时碰撞力带偏去撞别处）；
  - 检测 latch 突破（初始力峰值超过可配上限则立即停止并后撤 2–5 cm 释放过载，而不是继续加力硬拉坏锁扣）；
  - 所有导纳环外力/电流阈值、最大行程、最大持续时间都来自 `safety_profile.json` 的硬上限与 primitive 请求值二者的**较小者**（任务程序只能申请更保守的值，不能放大安全上限）。

**D. 端侧三层安全防线与 `RobotIO`（安全为最高优先级硬门）**
- **安全校验器（Layer 1，所有写必经）**：`edge/safety.py` 复用 `devices/base.py` 的 `WritePrimitive` 数据结构与 `SafetyViolationError` 异常类型（必要时扩展 `WritePrimitive` 支持可选单位/元数据但保持原有字段签名兼容），声明机器人可写原语：`joint_position_target`、`cartesian_impedance_target`、`gripper_target`、`admittance_gain_scale`、`enable_motion`、`request_stop`（注意 `estop`/急停通道应**直接调用驱动硬件急停接口**，不能只依赖软件 Python 对象方法）。每次写前强制检查：
  - 类型严格校验（拒绝 `bool` 冒充数值——参考 `devices/base.py:111` 的 bool 处理，对机器人位置/速度数组要求元素均为非 bool 的实数标量；拒绝字符串、list 嵌套错位）；
  - 有限性（任何 NaN/Inf 立即抛 `SafetyViolationError`）、形状与 DOF 数完全匹配；
  - 各关节位置上下限（由硬件 URDF/厂商规格与安全收窄值取交集）、速度/加速度上限、相对当前实测位置的单周期最大跳变（防 planner 算出跳变解猛甩臂）、末端工作空间 3D 边界与禁入区（`shapely` 已在核心依赖里，可做多边形 2D 工作区 + 高度区间检查；复杂凸多面体用半空间不等式 numpy 检查）；
  - 夹爪位置/力上限、导纳参数范围（刚度矩阵必须对称正定且在配置最小/最大特征值区间内，防止 agent 写出负刚度或无限刚度把臂变成刚性撞锤）；
  - 状态前置与新鲜度（未使能不允许运动写；目标命令携带的源观测时间戳过旧拒绝执行；状态机互锁如未张开夹爪/未解除附着不允许高速移动等按任务语义配置）。
  - 任何违规抛 `SafetyViolationError`，上层 runtime 捕获后记为安全中止事件并触发受控停止，**绝不静默 clip 后假装没事继续跑**（注意区分：`clip` 只能作为控制器内部数值保护并显式记录 `clamped=True` receipt，但**越界超过安全包络必须抛异常拒绝**；对位置限位裁切与包络拒绝的边界在接口文档里写死并配测试）。
- **独立安全监督器（Layer 2，拥有高于任务程序与云端命令的否决权）**：
  - 独立运行循环：dry-run/HIL 可用本地线程快速测试；**live 必须是独立 supervisor + 驱动网关进程**，通过共享内存/本地 socket 心跳交互，所有运动写命令由 supervisor 放行计数器授权。这样即使 Python 主 planner 死循环或 GIL 卡死，supervisor 也能因 heartbeat 超时切断使能。厂商 SDK 句柄只存在于驱动网关进程，planner 环境不安装/不暴露 SDK，OS 用户与 IPC 权限只允许白名单 `WritePrimitive`；“藏在 Python 对象属性里”不算安全边界，架构测试不得宣称同进程代码无法 import SDK；
  - 监控项：主循环 heartbeat TTL、指令流超时（死区开关/deadman 语义：操作员或上位调度未续期则减速停）、实测关节位置/速度越界、跟踪误差持续超限、关节电流/估计外力超限、腕部相机断流且当前处于依赖视觉阶段、驱动器 fault code、外部硬件 E-stop 输入信号；
  - 触发动作分级：`SOFT_HOLD`（保持当前位置/减小导纳输出）、`CONTROLLED_STOP`（按受控减速度斜坡停）、`HARD_DISABLE`（立即撤销使能/调用硬件急停，例如过流、碰撞风险、外部 E-stop）。恢复使能必须**显式人工/现场流程重置**，绝不允许云端下发一条消息自动清故障重新使能。
  - 故障注入测试（硬门必过）：模拟传感器卡死（复用/参考 `devices/faults.py` `SensorStuck` 模式）、位置读数漂移（`SensorDrift`）、电流尖峰、网络指令延迟/断流、主 planner 挂起（mock heartbeat 停止）、关节编码器跳变；断言在配置反应时间预算内触发对应级别停机。live 另做进程边界测试：planner 进程没有厂商 SDK/设备节点权限，直接构造原始驱动写包会被驱动网关 schema 与 OS 权限拒绝，不能仅靠“对象上没暴露方法”的形式检查。
- **云端命令也过同一安全门**：端侧 `RobotIO` 不接收来自云端的逐 tick 位置流控制（架构上就不提供“云端实时遥操作直写关节”的接口）；云端只能下发完整、经哈希与本地版本检查的 `SkillBundle` 供下一回合加载，live 还必须通过发布签名验证。这样从协议结构上消除了“云端网络抖动直接变成机械臂抖动”的风险。
- **`RobotIO` 协议三种实现**：
  - `DryRunRobotIO`（默认）：执行完整 Layer 1 校验与状态机模拟但只记录命令和 receipt，无硬件动作；
  - `GenesisRobotIO`（HIL 主力）：封装一个独立运行的 Genesis 场景作为“物理世界 plant”（含机械臂、被抓物体、关节门家具、RGB-D camera 与模拟接触力/电流读数；向 edge runtime 暴露与硬件一致的关节 q/dq、模拟电机电流/外力估计（含可配噪声和重力补偿误差）和 RGB-D 帧），runtime 通过其接口发控制、推进 plant `dt` 步进；进一步支持 **runtime 与 plant 分进程通过本地 socket/共享内存通信**（Phase 4 G4b），测真实序列化/IPC/延迟开销与断连行为；
  - 厂商硬件实现（仅在用户确认具体硬件后开发，放 `plugins/drivers/<vendor>/`）：官方 SDK/CAN/RTDE 客户端全部惰性导入并封装在最小函数内；支持 `simulation_mode`/`mock_sdk` 测试夹具；live 模式启动需同时满足：CLI/配置显式 `live=True`、环境变量硬件解锁标志（不设具体名称现在不绑定，但设计上需双重显式确认，防止误改 yaml 就上真机）、当前连接的机器人型号/序列号或标定 rig ID 与 `safety_profile.hardware_fingerprint` 匹配、本地 E-stop 自检通过。默认配置永远是 dry-run。

#### 端侧与云侧分工（WS5 小结）
- **云侧负责“慢思考与大规模试错”**：生成与修改 `TaskProgram`、批量候选轨迹规划与 `batched_seed_search` 筛选、数百/数千并行环境 DR 物理预演、针对失败模式的参数/拓扑修订、训练接触困难子原语的 PPO specialist policy、ONNX 导出/量化与 `deploy_drift` 漂移检查、输出签名/哈希的 `SkillBundle` 与 `WorldBundle` 并发布到 `published` 存储前缀。
- **端侧负责“快闭环与保命”**：本地 bundle 验真与快速 smoke、每抓前 wrist RGB-D 局部 pose 重对齐、确定性 `TaskProgram` 状态机执行、本地 IK 与平滑插补、导纳/柔顺接触环、`WritePrimitive` 安全校验与独立 supervisor 联锁、ONNX Runtime 策略推理、本地遥测记录与断网 spool。
- **回流闭环（云—端—云）**：端侧只上传结构化轨迹与指标（外加策略允许的裁剪关键帧）→ 云侧 `ArtifactStore` 落盘并触发异步诊断任务 → 复用 `runtime/diagnostics.py` 的 `DiagnosticEngine` 思路按失败签名分类（例如 `localization_residual_high`、`grasp_slip_detected`、`door_latch_force_exceeded`、`ik_unreachable`、`state_machine_false_positive`）→ 生成离线改进提案（扩大某类 DR、调整抓取偏移参数、补一个 specialist policy 或改状态机恢复转移）→ 在云侧用**相同任务评测协议 + 新随机 held-out seed** 重跑对比旧 bundle（防“修了 A 失败打坏 B 场景”）→ 通过门控后发布新 `SkillBundle` 版本 → 端侧在非执行间隙（两回合之间）验证并切换，操作员可配置自动切换需人工确认。

#### 验收门禁 G4（分三级，未过前级不得进入后级）
- **G4a：云侧纯仿真物理预演基线（PR CI 跑 mini，云任务跑 standard）**
  - 任务集：至少 4 个桌面刚体任务（抓取放置入容器、叠放、扶起/立瓶、放入笔筒/窄口容器，全部由接触与重力完成）+ **3 个铰链/滑轨接触富集任务**（开门→放入→关门或抽屉拉出→取放→推回；前两者瞄准 `docs/efe/known-gaps.md` 暴露的门/抽屉薄弱类型，但在自建的、有明确物理验收的微基准里评价，与上游跨控制器 oracle 回放问题分开报告）。
  - 本阶段只验收 `open_loop` 与云端固定轨迹/参数候选基线，报告 DR 成功率、Wilson 95% 置信区间、回合时长、力/力矩峰值和失败分布；完整 realign/admittance 三组对照属于 G4b，避免在端侧模块尚未实现时提前宣称 G4a 已覆盖。
  - 必过断言：插桩统计整个预演过程被操作环境实体的外部 `set_qpos`/`set_pos`/`teleport` 调用次数，`PhysicsArmExecutor` rollout 中**被操作物体外部位置/状态重置调用次数 == 0**（只允许初始 reset；通过包装 scene/entity 引用计数，不改全局 Genesis 源码）；构造状态机进入 `success` 而独立谓词为 False 的反例，结果必须记 `state_machine_false_positive` 失败。
- **G4b：完整三组 RSR 对照 + 进程外端侧 HIL 与延迟/断网/故障测试（无真机即可在 CI Linux runner 或目标工控机跑）**
  - 同布局、同 seed、同扰动序列、同 DR 参数表跑三组：`open_loop`（只用云端初始位姿）、`realign_only`（局部重对齐 + 固定刚性轨迹）、`realign_admittance`（局部重对齐 + 导纳柔顺接触）。报告成功率与差值置信区间；提升目标须预登记，若实测不显著必须如实报告，禁止事后挑选有利子集。
  - 重定位模块单元测试：给定已知 `ΔT` 扰动的合成腕部 RGB-D（解析深度或 Genesis 渲染深度），在 trust region 内恢复位姿误差低于阈值；给定超出 trust region 的大偏移、纯背景无物体帧、过期时间戳帧，必须返回拒绝而不是输出错误位姿。
  - 导纳与重力补偿单元测试：自由空间无外力时导纳输出无积分漂移（anti-windup 生效）；恒力阻力下输出力不超过 `max_force` 上限；门卡住到刚性死点（测试夹具限位）时触发力上限并安全停止，不持续累积位置积分硬顶。
  - 安全测试：非有限值、错误类型、超关节限位、超工作空间、负刚度/非正定导纳矩阵、过期观测时间戳、heartbeat 超时、模拟过流/传感器卡死注入 → 100% 按预期抛 `SafetyViolationError` 或触发 supervisor 停机，0 例漏拦。
  - `edge.runtime` 独立进程通过本地 IPC/socket 连接 `GenesisRobotIO` plant 服务跑完整任务；注入网络延迟抖动（可配 10–50 ms）与随机断连。**edge↔plant/驱动网关心跳丢失时，runtime 与 plant/网关两侧各自 watchdog 都必须在 `ttl_ms` 内进入安全停止/保持**（调用方已断连时不能只指望它发 stop）；云端永久断网不触发该停机路径，已预载 bundle 的任务仍可完整运行到正常结束。新版本 bundle 下载中途损坏 sha256 或签名不匹配时拒绝切换且当前任务与下一回合仍用 `last_known_good`。
  - 延迟报告：在指定的目标端侧工控机配置（写清 CPU/GPU 型号、线程数）上实测 pre-grasp localizer 的 p50/p95 总耗时、ONNX 策略单步推理 p99、状态机 tick 周期抖动、supervisor 响应时间。作为 Gate target 示例（需按真实硬件 profile 后锁定）：局部 6D 位姿精修 p95 ≤ 200 ms（GPU 端）或 ≤ 500 ms（纯 CPU 端，降采样 ROI/点云预算相应调小）；导纳/伺服周期按底层驱动要求（如 5–10 ms 或跟随驱动硬件循环）。
- **G4c：物理真机试点（显式人工批准后执行，不纳入普通 CI）**
  - 准入前提：G4a/G4b 全绿；厂商 `RobotIO` 在 mock 与 HIL 下通过安全故障注入；现场安全员、物理 E-stop、低速低力初始包络到位；操作员书面确认安全包络参数。
  - 最小试验协议：2–4 个任务（至少 1 个铰链任务），每任务 ≥10 个预先固定 seed/清单但真机未在开发中使用的 held-out 布局，每布局每方法 1 次（样本小就老实承认统计功效有限，附 Wilson 置信区间）；每回合开始后任何人工干预直接计失败并记原因。判分优先用外部客观测量（顶视/固定相机标尺或赛后量测）+ 双人或固定 rubric 人工核验，不用机器人自报成功。
  - 报告**强制两列分离**：
    - `sim-only`：策略/任务程序完全在 twin 预演产出，除机器人基础出厂标定与手眼/工具标定外，**未在任何真机试验回合后修改任务参数**的测试集结果；
    - `sim+real-cal`：若开发过程中在真机非评测布局上调试过，如实报告预调回合次数、修改的参数清单（如抓取深度 +3 mm、夹持力参数调整）与操作员提示次数（目标也是尽量做到 0 次提示；若用了提示就如实写，绝不包装成“完全自主 zero-shot”）。

依赖与工作量估算：
- 纯仿真物理预演 + `TaskProgram` + `PhysicsArmExecutor` + DR 评测 + 云端扰动基线：约 3–4 人周；
- 端侧 `localizer` + `admittance` + `safety`/`supervisor` + `RobotIO` 三件套（含 `GenesisRobotIO` 进程外 HIL）+ bundle 下载缓存回滚：约 3–4 人周；
- 学习策略 specialist PPO + ONNX/drift 集成（按需触发，可后置）：约 2–3 人周；
- 厂商真机驱动与 G4c 现场标定/安全验收/真机试验（**条件里程碑，依赖硬件与 SDK 到位**）：另估 3–6 人周（视 SDK 成熟度、通信总线与现场安全流程浮动，不作为无硬件承诺）。

---

### WS6 — 作品呈现、交互式证据产品、文档与打包卫生

#### 目标
既解决你自己的“长板被埋住、README 和移植插件有可验证硬伤”的可信度赤字，又做出对标 `#scene-demo` 但突出**平台差异化**的交互展示：对方展示“我重建出了一间厨房”，我们展示“**我能从真实/外部来源快速造出可动世界，在云端大规模并行预演、训练、按真判据筛错，并安全地下发到端侧执行**”。所有展示数字都能被脚本从 JSON 重算，运动学预览与物理仿真在界面上明确区分。

#### 建设内容

**A. 文档、导入与打包卫生（前置到 Phase 0 立即做，不等功能完成）**
1. 修 `README.md` 硬伤（并加自动化守护防复发）：
   - 快速开始示例（`README.md:38-56`）：删掉未定义 `env`，使用真实 `composer.compose(scene, robot, task)`（签名已核实 `core/composer.py:279-285`，参数为 `Scene`、`RobotEmbodiment`、`Task` 实例）。实现 PR-1 前先选定仓库内可构造的具体 scene/robot/task，让 README 片段自身包含全部构造与 `env = composer.compose(...)`，并由测试**原样抽取该代码块执行**，不向命名空间偷偷注入 `env`、未在文档出现的 stub 或错误签名。若真实 Genesis compose 运行成本过高，可把“完整 compose + reset/step”放进有明确标记的集成测试，同时保留一个真实组件构造 smoke；不能只靠 mock 证明用户示例能跑；
   - `README.md:210` 的 `Genesis World 1.4.7` 改为 `1.6.0`（与 `pyproject.toml:39` 一致）；
   - `README.md:165` 的“三个结构一致”改为与表格一致的“四个”；
   - 顶层叙事重构：首屏一句话收敛到平台定位（基于 Genesis 的云原生机器人仿真、评测与训练平台：并行 RL/IL、可组合任务与判据、多物理插件、可动世界构建与端云协同）。EFE 迁移（标明已收官与当前判据成色口径，链接 `docs/efe/suite-matrix.md` 与 `known-gaps.md`）、多物理 solver、WFC 场景、资产准入作为并列子能力卡片，不再互相稀释主线。人形机器人段落继续保留“资产未随仓库分发、回退 `humanoid.xml` 占位”的诚实提醒。
2. 修复与隔离半集成插件宣称（修 C15）：
   - `plugins/predictors/scene_language/__init__.py`：删掉尝试 import 不存在文件再静默 `__all__=[]` 的写法；用 PEP 562 模块 `__getattr__(name)` 对 `SceneGenerator`/`ProgramExecutor` 等未落地符号抛出带明确说明的 `AttributeError` 或 `NotImplementedError`（说明该插件当前仅包含上游 `core/scripts` 端口、哪些入口可用），不再让 `from ... import SceneGenerator` 报含糊的模块空导出错误；README 顶部加状态横幅说明实际可用入口（`core/scripts/run.py` 等以代码核实为准）、依赖条件（Mitsuba 等）和当前**未纳入 CI 白名单**的事实；删除或标注未实现的 `SceneGenerator`/`export_to_genesis` 示例代码块为“上游设计示意（当前仓库端口未提供该封装类）”。
   - `plugins/predictors/scene_language/tests/test_scene_language.py`：把 `except ImportError: pytest.skip` 去掉对项目内模块缺失的宽容——项目内模块若应存在则测试必须失败；测试改写为覆盖**真实存在**的模块/纯函数（如 `core/scripts/prompts` 下纯解析/数学 helper 或元数据），第三方可选包（如 `mitsuba`）才用 `tests/optional_deps.py` 检查 skip。
   - `plugins/scenes/art_scenes/README.md`：将 `genesis_cloud_sim.plugins.scenes.art_scenes` 改为真实导入路径 `plugins.scenes.art_scenes`（已核实 `plugins/scenes/art_scenes/__init__.py:13-36` 直接导出 `SceneBuilder`、`RoomConfig`、`SpringFestivalScene` 等符号），并注明需在仓库根目录运行（因 wheel 只含 `src`，见 C1）。同步修 README 中其他 `genesis_cloud_sim` 前缀的示例。
   - 新增离线文档导入检查 `tools/check_doc_imports.py`：
     - 用 Python `ast` 解析 `README.md`、`docs/**/*.md`、`plugins/**/README.md` 中 Python fenced code block 里的 `Import`/`ImportFrom`（不执行代码块）；
     - 对仓库内前缀（`cloud_robotics_sim`、`plugins`、`genesis_cloud_sim`）：验证包/模块源文件存在；若 import 具体符号 `from mod import Name`，静态检查 `mod.py` 顶层是否有 `Name` 的 `def`/`class`/赋值或 `__init__.py` re-export（支持本项目常见显式导入形式；动态 `__getattr__` 导出必须走明确白名单注释说明，默认不豁免）；
     - 对第三方 import 不做安装检查（离线静态检查不管可选包是否装）；支持文件级显式忽略清单，但每条必须附原因字符串并在 PR review 可见。接入 `ci.yml` 的 `lint` job（秒级、零网络、零 GPU）。
3. 修 `agent_hub` MCP 声明与注册不一致（修 C14）：重构 `runtime/agent_hub.py` 用一张工具描述表同时生成 `list_tools()` 描述和 stdio 注册 wrapper（全部 7 个工具都注册，wrapper 调统一的 `_dispatch` 并把 JSON 结果序列化为字符串，`sim.queue.length` 等需要 redis 的工具仅在真正被调用时惰性 import redis，不影响其他工具）。新增测试断言 `list_tools` 名称集合与 stdio server 注册工具集合相等；安装说明从不留改锁文件痕迹的 `uv add mcp` 改成显式 extra 的安装/锁定命令。
4. 修顶层核心导入吞错（修 C20）：`src/cloud_robotics_sim/__init__.py` 对硬依赖核心导出取消 blanket `except ImportError`，确保项目内模块/符号缺失直接失败；可选 patent 导出单独处理且不在日志中泄露内部路径。新增故障注入回归测试，避免 quickstart 因 `_CORE_AVAILABLE=False` 静默变成另一组导入错误。
5. 插件 CI 诚实分级（呼应 C1/C16）：
   - 在 `docs/guides/testing.md` 与插件目录说明中写清三种状态：`core-shipped`（在 `src`、随 wheel 分发、受核心 CI/mypy 覆盖）、`plugin-ci-verified`（在 `plugins/`、源码 checkout 可用、列入 `scripts/plugin_test_dirs.txt`）、`plugin-experimental`（源码 checkout 可用但未入 CI 或需外部资产/专用硬件，README 顶部必须显示状态与已知缺口）。禁止 `plugin-experimental` 在 README 里写成“开箱即用”。

**B. 交互式展示产品（两个互补 Hero 页面 + 一个共用资产 Inspector）**
技术形态建议：纯静态前端（HTML/JS + Three.js 或 Babylon/原生 WebGL 二选一，构建产物放 `site/` 或文档静态页）+ 预生成 JSON/GLB/压缩 mesh 资产，可直接部署到现有 GitHub Pages 工作流（扩展 `.github/workflows/docs.yml` 把静态 demo 资源拷入 `docs/_build/html/demos/`，**不需要暴露任何内网 K8s API 给公网访客**）。所有本地实时交互只是前端对预生成数据的查询/几何变换，或本地可选 Python 后端模式。

1. **共用组件：Articulated X-Ray Inspector（对标对方 X-Ray + Code，并超越为 X-Ray + Provenance + Physics + Judge）**
   - 左侧 WebGL 视窗渲染 GLB/分 link 网格；滑块可独立或组合拖动 URDF 关节（前端纯 FK 按 `articulation.json` 层级变换局部 mesh，正确区分 revolute 角度制显示/内部弧度、prismatic 单位米），带“回到 `q0`”和“按声明区间往返播放”按钮；显式标注：**“本视图是运动学预览（kinematic viewer），不代表物理碰撞/接触仿真结果；物理验证结论请查看右侧 Genesis 验证报告”**（这句话直接沿用对方坦诚做法）。
   - 一键 X-Ray 模式：非选中物体半透明，选中 link 高亮并显示：局部坐标轴、关节轴线（带方向箭头）与 pivot、碰撞凸包线框叠加（开关切换 visual mesh vs collision hulls——用户一眼能看出“用的是精细凸碰撞还是粗糙包围盒”！这是展示我们 WS4 成果最直观的视觉证据）。
   - 点击部件展示四栏信息卡：
     - `ProgramAST` / 构造逻辑片段（由 AST 渲染的可读 builder 代码，支持切换看 JSON AST 或导出 URDF XML）；
     - 参数来源标签（`measured` 绿 / `fitted` 蓝 / `assumed` 黄 / `catalog` 紫），鼠标悬停显示 measurement/fitting receipt 摘要与不确定度——把“哪些是真看到的、哪些是猜的”变成核心视觉语言；
     - 物理参数表（mass/COM/inertia/friction/effort 及各自来源标签）+ 验证徽章（L0/L1/L2 是否通过、Genesis 版本、最大跟踪误差、开口球测试结果，失败或未测明确灰显“未测”而不是默认绿勾）；
     - 若属于任务场景，额外一栏 **Judge X-Ray**：显示当前任务 `success_spec` 树，每个叶子谓词对应选中物体的条件名与在播放轨迹到当前帧时的真假状态（用预生成 rollout 逐帧判据真值序列驱动）。**把平台独有的判据可解释性做成对方没有的视觉长板。**
2. **Hero Demo 1：`#world-authoring` —— 从观测到可交互世界（正面回应 `#scene-demo`）**
   - 顶部并排对比：真实采集视频/照片 vs 同机位 Genesis 重建渲染（支持拖动滑块分屏 wipe，而不是只能并排小图看）；
   - 下方放场景程序树浏览器（Room → Region → Prototype → Instances）与构建过程时间线：展示初始自由空间测量 → AST 结构草案 → CEM 拟合前后轮廓/深度差热图收敛过程 → 物理准入发现穿透/开口问题 → 修复/回滚后版本对比（用真实运行记录的 `revision` receipt 生成时间线，失败与回滚也展示出来，证明 harness 真的在工作而非剪辑只留成功）；
   - 指标面板嵌入由基准脚本自动生成的表格与消融柱状图（含 token/耗时成本和置信区间），数字旁链接对应 JSON 报告文件 sha256。若在自造基准上运行，标题写 `SceneReconBench` 全称与场景规模，绝不把自造基准数字混排成“RoboCasa365 9 场景 SOTA”。
3. **Hero Demo 2：`#cloud-edge-loop` —— 你独有的平台叙事（云侧并行规模 + 端侧安全闭环）**
   - 分四幕可交互切换的故事板（每幕都有真实录制/生成证据）：
     - 第一幕 **World & Asset Supply**：展示资产池（入库的 NeoWorld-10K 子集 + WFC 无限中式户型 + 程序化家具）和统一 `AssetBundle` 准入报告，演示一个坏关节/封死容器资产如何被 Genesis 准入门拦截进 review；
     - 第二幕 **Cloud Parallel Rehearsal & Training**：多环境 tile 视频墙（如 64/256 个并行 Genesis 环境同屏跑不同 `wfc_scenes`/task mutation 布局），旁边实时/回放曲线显示成功率、判据 verdict 分布与失败原因分类（`DiagnosticEngine` 聚类结果）；提供下拉选择任务变体（`pivot`/`trap`/`add`）与 DR 强度查看对应预演报告；若跑了 PPO specialist，显示训练 reward/success 曲线和 ONNX 导出前后 `deploy_drift` 误差对比；
     - 第三幕 **Edge Real-Sim-Real**：同屏三路——真实腕部视角画面、局部重定位前后位姿投影框对比（清晰显示物体移动后开环目标偏了、局部 realign 把目标框拉回物体）、导纳开门接触力曲线（拉力峰值、latch 突破、方向随弧线旋转）；
     - 第四幕 **Safety & Fault Injection**：交互按钮注入“遮挡目标导致重定位残差超限”“门被卡住拉力超限”“edge↔plant 心跳断连”“云端网络断连”“关节命令越界”五种故障。前三种与越界展示本地 supervisor 在限定时间内拒绝/停机并给出 `SafetyViolationError` 或停机码；云端断连则展示已缓存任务安全完成、遥测本地 spool、恢复后补传，不错误画成急停。这个安全交互演示直接体现你仓库 `devices`/安全门文化与断网自治能力。
   - 一键复现路径：页面底部给两条清晰命令：
     - 无外部大资产迷你复现（干净 clone + `uv sync --extra dev` 即可跑 mini 生成与评测脚本，产出同样格式的 HTML/JSON 报告）；
     - 完整基准复现（显式分两步：先 `fetch` 指定版本/大小资产并确认许可证，再跑 `benchmark` 命令；说明 GPU、存储空间与预计耗时）。

**C. 用云端规模与工程指标证明平台长板（WS6 量化报告）**
- 并行吞吐基准（在明确 GPU 型号上实测，不许沿用未验证的“最多 4096”口头数字当实测结果）：报告 `n_envs` ∈ `{32, 128, 512, 1024, 4096（显存允许时）}` 下单步 `scene.step()` 吞吐、端到端 rollout 吞吐（env-steps/s）、峰值显存与任务成功率是否随 batch 变化。与 README 数字统一：若 README 保留“可同时训练多达 4,096 个并行环境”，链接到对应硬件配置实测表，或改成经核实的保守表述。
- K8s/KEDA 云弹性与可靠性报告（在显式测试集群或 CI 手动触发的 kind/K3s + KEDA 工作流执行，不进普通无集群 PR pytest）：
  - 队列从空到积压 N 个任务：验证 CPU/GPU worker 副本从 0 拉起、按独立队列分别伸缩（不因 CPU 队列任务拉 GPU worker，也不反之）；
  - worker 在任务执行中被 `kubectl delete pod` 强杀：验证 lease/processing-list 机制把未 ack 任务重新投递、其他 worker 接手完成且幂等键防止结果重复计费/重复写入（见第 6.1 节）；另保持 ready=0、in-flight=1 超过两个 polling/cooldown 周期，断言活跃 worker 不被 scale-to-zero，完成后才缩容（C21）；
  - 大结果文件写 `ArtifactStore` 后 Redis 结果消息大小保持在小上限（如 <16 KB）；
  - 验证 pod 非 root、`readOnlyRootFilesystem: true`、只读镜像内依赖可正常 import（无运行时 `uv sync`）、NetworkPolicy 下物理 worker 不能访问 LLM endpoint、未授权 pod 不能连 Redis（同时确认 KEDA 命名空间抓取队列长度正常）。

#### 端侧与云侧分工（WS6）
- **云侧 / CI 构建侧**：生成多视角 GT/渲染对比视频、批量 rollout 逐帧判据 JSON、性能/KEDA 压测报告、许可审计报告；构建并发布静态网页与压缩演示资产到 Pages/对象存储；运行 doc-import 检查、README 示例测试、MCP 工具一致性测试。
- **端侧（本地开发/现场工控机）**：`crs` CLI 提供本地 bundle/任务 inspector 和本地复现 runner（mini 模式），让没有云访问权限的现场工程师也能在本地打开同一个 X-Ray 与 Judge 视图查看本机缓存 bundle 的结构、碰撞与验证报告。公网访客看到的静态站点不连任何端侧实时控制接口。

#### 验收门禁 G5（并回填 Phase 0 小门）
- Phase 0 小门立即生效：README quickstart 原样抽取执行测试通过；`README.md` Genesis 版本与 `pyproject.toml` 一致；`check_doc_imports.py` 在 `README.md`、`docs/`、插件 README 上零违规（Phase 0 清理存量后设为 CI 阻断门，不允许新增坏示例）；`scene_language` 与顶层核心包都不再吞项目内 ImportError，`art_scenes` README 导入在仓库根可执行 import 测试；`agent_hub` 声明工具集与 stdio 注册集合一致。
- 展示产物可追溯测试：写测试检查 demo 数据目录中的关键指标 JSON 与静态页面展示摘要一致（或由同一生成脚本生成 HTML 片段），所有本地相对链接文件存在；每个带数值的 benchmark 摘要 JSON 包含 `git_sha`（或代码版本标识）、`genesis_version`、`seed`/`seed_set_hash`、硬件描述与生成时间。
- 诚实标注检查：网页中所有 kinematic 3D viewer 均显示“运动学预览，非物理仿真”提示；所有含 `assumed` 参数的场景在 inspector 中默认显示来源标签开关为开；Sphinx `make html` 成功，本计划文档与新增 demo 说明页加入 `docs/index.rst` toctree 和 `docs/README.md` 链接（无 orphan/断链新增警告目标）。

依赖与工作量估算：Phase 0 文档/CI/打包止血部分约 1–1.5 人周（提前做）；Phase 5 交互 Web inspector、两个 Hero 页面、自动化基准图表生成与规模压测报告约 3–4 人周（各阶段产出的验证报告和 rollout 数据越早按统一 schema 落盘，Phase 5 纯前端工作越轻——因此要求从 Phase 1 起所有报告就按本计划的 JSON schema 落盘，不留到最后手工补数据）。

---

## 6. 云端基础设施改造方案（支撑上述六点的工程底座）

这一节不对应单独某个 NeoWorld 宣传点，但决定了六点能不能在你的云原生平台上规模化跑起来，而不是停留在“本机 `tools/` 里一个串行脚本”。

### 6.1 队列 worker 与制品存储（修 C2）

保持对现有调用方和测试的兼容（现有测试 `tests/runtime/test_queue_worker.py` 直接 import `RESULTS_KEY`、`TaskError`、`TaskSpec`、`execute_task`、`parse_task`、`run_worker` 并使用实现 `brpop`/`rpush` 的 `FakeRedis`）：

- **解析与基础校验保持**：`parse_task` 现有的严格 JSON、拒绝 NaN/Infinity 浮点字面量、类型字段校验全部保留（这些是好设计）。新增可选字段 `idempotency_key`、`priority`（暂只透传/记录，不做复杂优先级队列）、`artifact_refs`（输入对象存储 URI + sha256 列表）、`required_capabilities`（如 `["gpu", "render_cuda"]`）、`timeout_s`、`max_attempts`（默认如 2–3）。未知顶层字段若要保持向后兼容可允许放入 `params` 或显式扩展 `TaskSpec` 默认字段——为不破坏 `TaskSpec(task_id=..., type=..., params=...)` 相等断言，新字段给默认值且旧 payload 解析结果与旧 `TaskSpec(...)` 相等（dataclass 加带默认值字段时旧三参构造相等性仍成立，只要默认值也一致；同步测试验证）。
- **handler 注册表替代硬编码 dict**：
  - 提供 `register_task_handler(task_type, fn, *, requires_gpu=False, requires_network=False, needs_llm_secret=False)` 装饰器与显式内建注册函数 `register_builtin_handlers()`；
  - `patent` 照旧注册，`_TASK_HANDLERS` 保留为内部字典别名或提供只读映射访问以兼容任何外部引用（现有测试只通过 `execute_task` 走，检查测试其余部分确认无直接私有 dict 依赖后调整）；
  - 新增任务类型集中放在 `world_authoring/jobs.py`（或 `runtime/job_handlers.py` 注册转发），按能力标签投递到不同 Redis 队列：worker 启动时声明自己支持的任务类型集合，若弹出消息类型不在本 worker 支持集合内，**不能报错丢弃，应重新入队到对应队列（或按队列名路由而非盲弹）**——最简单可靠的做法是**严格按队列消费**：`sim-tasks-cpu` 只放 CPU sim 任务、`world-build-cpu` 只放构建任务、`world-fit-gpu` 只放 GPU 拟合任务，worker 只订阅自己类型的队列并校验 handler 已注册；未注册类型直接返回明确 `error` 结果（与现有行为一致）。
- **大结果外置 `ArtifactStore`**：
  - 定义 `ArtifactStore` Protocol：`put_bytes(key, data, sha256=None) -> ArtifactRef`、`put_file(key, path) -> ArtifactRef`、`get_bytes(ref, max_bytes=...) -> bytes`、`get_file(ref, dest, sha256=...) -> Path`、`exists(key)`、`presign_get(key, ttl_s)`（仅云 API 网关侧用）。
  - CI 与本地开发默认实现为 `LocalDirArtifactStore(root)`（纯文件系统、原子写临时文件后 rename、sha256 校验，零网络）。当前 PR-2 另提供通用 `S3ArtifactStore`（boto3，作为 `ArtifactStore` 接口的生产适配基线）；**阿里云 OSS 原生与腾讯云 COS 原生仅按第 6.4 节预留设计，尚未实现**。生产凭证只给 worker 对应桶前缀权限；端侧下载 URL 为短 TTL HTTPS presigned URL，不复用云端永久 AK/SK。
  - Redis `sim-results` 或新结果 key 中只写摘要指标、状态、`artifact_refs`（每个 artifact 的 key、sha256、size_bytes、content_type）与错误摘要（限制 `error` 字符串最大长度如 4000 字符，防长 traceback 刷屏撑大结果列表；完整日志写对象存储日志文件）。加测试断言塞进大文件结果时 Redis JSON 消息长度仍低于阈值（如 16 KB）。
- **可靠消费与崩溃不丢任务（同时不破坏现有 `run_worker(once=True, client=FakeRedis)` 测试）**：
  - 引入可选的可靠模式，默认对新队列启用，并提供兼容适配器让只实现 `brpop`/`rpush` 的旧 `FakeRedis` 测试仍然跑原有用例（或者同步扩展 `FakeRedis` 实现新方法并保留全部原测试断言——推荐**扩展 `FakeRedis` 保持全部原测试运行**，再新增崩溃/重试测试，不通过跳过旧测试规避）；
  - 机制：用原子 `LMOVE source target RIGHT LEFT`（或 Redis 5 兼容 `BRPOPLPUSH`）把任务从 ready list 移到该 worker 专属 `processing:<worker_id>` list，同时写带 `worker_id + attempt_token` 的 lease key（TTL 如 `timeout_s` + grace，运行期 watchdog 每 TTL/3 续期）。移动与建 lease 之间崩溃产生的“无 lease processing 项”必须被 reaper 视为已过期。ack、结果完成标记、`LREM`、删 lease 以及 reaper 的“校验 attempt_token → 从 processing 移除 → 回 ready”分别用 Lua/事务保证原子性；只有持有当前 attempt_token 的 worker 能 ack 或续租，防旧 worker 醒后误删新 attempt。若 worker 崩溃/被删 pod，lease 过期后由轻量 reaper 重新入队（现有 producer `LPUSH`、worker 右弹形成 FIFO；重投方向与 attempt 计数写死并测试）。完成标记与对象 key 幂等，允许 at-least-once 执行但不允许重复发布/重复计费。结果队列除单条 <16 KB 外还必须有保留策略：旧 `sim-results` 兼容列表可配置 `LTRIM` 上限，新任务状态用带 TTL 的 key/有界 Stream，DLQ 与 artifact 也有明确保留期，避免小 JSON 长期无界累积。
  - 幂等与去重：handler 接收 `task_id` 与 `input_fingerprint`（规范化参数 + 输入 artifact sha256 的哈希），输出目录/对象 key 包含 `task_id`（和 attempt 号），最终结果按 `task_id` 写完成标记（对象存储存在即跳过重复副作用，或记录 attempt 链）。`scripts/k8s_submit_task.py` 支持传入 `--idempotency-key` 与 `--artifact key=sha256:...`（保持现有 `--param KEY=VALUE` 完全不变）。
  - 重试与 DLQ：区分可重试错误（瞬时对象存储超时、资源暂缺）与不可重试输入错误（schema/参数不合法、L0 验证拒绝）——不可重试错误**不要自动重跑 3 次浪费算力**，直接 `status="error"` 且 `error_kind="permanent"`；可重试异常最多 `max_attempts` 次（指数退避+抖动），超限写入 `sim-dlq`（或对应队列的 DLQ key）并带完整诊断引用。
  - SIGTERM / 优雅停机与日志脱敏：收到 SIGTERM/SIGINT 后停止接新任务，给当前任务最多 `termination_grace_period_seconds`（K8s Deployment 同步设置，建议长任务设 60–120 s 并配 handler 分块 checkpoint；极长不可中断 rollout 应拆成可 checkpoint 的阶段任务，而不是指望 pod 无限不中断）。宽限期结束仍未完成则退出，靠 lease 过期机制重投——Handler 接口增加可选 `cancel_event: threading.Event` 参数，内建长 handler 在 chunk 边界检查 `cancel_event` 并保存进度到 `ArtifactStore`，下次重跑同一 `task_id` 时从最近 checkpoint 续跑（借鉴 `DatasetWriter.is_done` 的断点跳过思路）。所有 worker/submitter 日志对 Redis URL 的 password、presigned query 和 Authorization 统一脱敏；用含虚构密码的 caplog 测试断言原文与 URL 编码后的密码均不出现。

### 6.2 队列拓扑与 KEDA 伸缩策略

保留现有 `sim-tasks-cpu` / `sim-tasks-gpu` 服务原有仿真/专利类任务（避免影响现有部署），新增世界构建与训练专用队列，防止 4 小时 LLM 重建或小时级 PPO 训练阻塞原有快速仿真队列：

**先修 C21 再谈 scale-to-zero**：KEDA 触发值必须包含 ready 与未 ack 的 in-flight 任务，而不能只看 ready list。实现可维护每 tier 的 `pending = ready + processing_unacked` 聚合指标并接 external/Prometheus scaler；长时间独立任务也可选 KEDA `ScaledJob`。若继续用原生 Redis list scaler，必须有经过集群验证的等效保护，不能在 processing 已腾空 ready 后把活跃 pod 缩到 0。stale lease 项在 reaper 重投前仍计入 pending，完成 ack 后才扣减；该计数更新与第 6.1 节原子状态转换保持一致。

| 队列名 | 典型任务 handler | Pod 资源画像（建议初始值，按 profile 调整） | 伸缩与限流策略 | 允许的凭据/网络出口 |
|---|---|---|---|---|
| `sim-tasks-cpu`（现有） | `patent` 及现有 CPU 仿真任务 | 现有 CPU worker（修 `redis` extra 与 Python 版本后） | 现有 Redis `listLength` 升级为 **ready+in-flight pending 指标**后保留 `min=0` | 对象存储读写指定桶前缀；默认无外网 LLM 访问 |
| `sim-tasks-gpu`（现有） | 现有 GPU 仿真/批量评估任务 | 1 GPU/pod | 同上；`maxReplicaCount` 按 GPU 节点配额调 | 同上 |
| `world-build-cpu`（新） | `asset.audit`（L0 静态/许可证）、`asset.convexify`（CoACD）、`asset.sweep`（L1 运动学）、`world.measure`（点云/体素雕刻）、bundle 打包/哈希 | 2–4 CPU、8–16 GB RAM、0 GPU；CPU 密集型 CoACD 设进程内线程上限防超额订阅 | KEDA pending（ready+in-flight）scaler，`min=0`，`maxReplicaCount` 按 CPU 节点池上限；CoACD 按单任务内存峰值设 `maxReplicaCount` | 对象存储读写构建前缀；**无外网大模型访问**（拉外部原始资产只允许通过单独显式 fetch job 或内网镜像） |
| `asset-verify-gpu`（新） | `asset.genesis_verify`（L2 Genesis rollout、drop/tilt/shake）、`world.native_admit`（Top-K 原生场景准入）、`rehearsal.batch`（批量物理预演） | 1 GPU/pod（或小场景共享 MIG/时间片可后调）、8–16 GB RAM | KEDA pending（ready+in-flight）scaler，`min=0`；`terminationGracePeriodSeconds` 匹配 chunk 大小 | 对象存储、Redis；无外网 LLM API 访问 |
| `world-fit-gpu`（新） | `world.fit`（张量 twin CEM 批量拟合，torch/Quadrants 后端按 G2 实测选定）、`scene.reconstruct.gpu`（需要深度/分割 GPU 模型的测量批次） | 1 GPU/pod、16–32 GB RAM | KEDA pending（ready+in-flight）scaler，`min=0`；微批打包减少碎任务 | 对象存储、模型权重缓存卷（只读挂载预下载权重，Pod 运行时不联网下载模型） |
| `world-llm`（新，**CPU pod**） | `world.plan`、`world.agent.propose`（coding agent 会话切片）、`world.critic` | 2–4 CPU、4–8 GB RAM、0 GPU（模型推理走外部 API 网关或独立 vLLM 服务） | **队列长度不能无上限扩容**（否则 200 个积压 LLM job 拉出 200 pod 打爆 API 配额触发 429）。KEDA 对 ready+in-flight pending 指标设保守 `maxReplicaCount`（与 LLM 网关 RPM/TPM 配额匹配）或叠加外部 scaler/全局令牌桶限速；Pod 内全局限速 client 重试 `429/5xx` 指数退避 | 挂载专用 LLM API Secret（仅此队列 pod 挂载！），Egress 只放行 DNS、Redis、对象存储与经固定 egress IP/FQDN-CNI 批准的 LLM API |

共性 K8s 工程细节：
- **权限与 ServiceAccount 隔离**：不同队列用不同 K8s `ServiceAccount` 和 Secret 挂载。`sim-*-gpu` 物理仿真 pod 不挂任何 LLM API Secret（遵循最小权限）。`networkpolicy.yaml` 在现有 Redis Ingress 规则基础上补充 KEDA namespace 放行（解决现有文件注释已提示的隐患），并按 tier 加 `Egress` 策略：每条 egress 规则显式包含到 `kube-system` namespace 的 kube-dns 53 端口（UDP+TCP）、Redis 6379、对象存储 endpoint 与必要的内部网关。原生 Kubernetes NetworkPolicy **不支持按域名放行**；`world-llm` 走固定 IP 的 egress gateway/proxy + `ipBlock`，或明确选用支持 FQDN 策略的 CNI 扩展，不能写一条普通 `host: api.example.com` 就当已生效。
- **长任务生命周期**：`activeDeadlineSeconds` 用于 **Job/ScaledJob**，不是 Deployment 的任务超时字段；Deployment worker 依靠应用层 `timeout_s` + lease + cancel_event，长任务若需要 K8s 硬截止则封装成 Job。`terminationGracePeriodSeconds` 与 handler checkpoint 间隔匹配；`readOnlyRootFilesystem: true` 下所有缓存（Genesis cache `~/.cache`、`TORCH_HOME`、trimesh/coacd 临时目录）显式挂可写 `emptyDir` 或 PVC 并设大小上限 `sizeLimit`，防无限写满节点磁盘（现有 `sim-worker-gpu.yaml` 已挂 cache/records `emptyDir`，推广时补 `sizeLimit`）。
- **镜像与依赖（修 C3）**：
  - Python 3.12 不能只改 `PYTHON_VERSION` ARG：默认 Ubuntu 22.04 apt 源没有对应包。二选一并做真实 docker build：默认 base 升到 Ubuntu 24.04 使用系统 Python 3.12；或保留 CUDA/Ubuntu 22.04 base，使用 uv managed Python 3.12 并让 `uv sync --python <解释器>` 全链一致。GPU 示例的 CUDA 12.1 runtime 与当前 cu128 轮子源也要统一校准。构建用 uv 当前未 pin（`pip install ... uv`），应在镜像构建参数/项目配置中固定一个经过验证的版本并记录，不得声称已有“项目锁定 uv 版本”。删除“Taichi”过时说明文字（Genesis 1.4.x+ 核心用 Quadrants，仅 vendored sky 用 taichi），核对 `pytorch-cu128` 锁文件源与 `tools/install_torch.py` 的关系：CPU/GPU 镜像在锁文件/`uv sync` 层面确定 torch backend（或在 sync 前确定 uv 支持的 `--torch-backend`），避免 sync 后又用 pip overlay。验收标准是两种 target 都真实 build 成功，镜像内 **`uv pip check` 退出码 0 且 `import torch; torch.version.cuda` 与镜像目标一致**。
  - 增加 `EXTRAS` build-arg 或多 target（如 `worker-cpu`、`worker-gpu`、`world-build`、`world-fit`、`edge`）：
    - `worker-cpu` / `worker-gpu`：包含运行必需的 `k8s`（含 `redis`）及运行用到的 `fracture`/`xuvdb` 等；把依赖**在构建镜像阶段全部烘入** `/workspace/.venv`，运行时绝不执行 `uv sync`（只读根文件系统下也跑不了）。
    - 清理或注释 `deploy/kubernetes/*.yaml` 中遗留的 `TAICHI_ARCH`（Genesis 1.6/quadrants 不依赖该变量，保留只会误导排障；若 `genesis_compat` 或老插件还读则先 Grep 核实引用再决定保留兼容或删除——实施时以代码检索为准）。
  - 加镜像冒烟检查（Docker build 的 `RUN` 断言或 CI docker build job）：`python -c "import sys, redis, coacd, zstandard, cloud_robotics_sim; assert sys.version_info[:2] >= (3,12)"`，以及按 target 预期检查 `torch.cuda.is_available` 不在构建无 GPU 环境断言 True（只断言编译的 CUDA 版本字符串 `torch.version.cuda is not None` 对应 GPU 镜像）。

### 6.3 制品缓存、版本锁定与可复现性
- **大模型权重预下载烘焙或只读卷挂载**：云侧 GPU worker 运行时不联网下载 Hugging Face 模型（网络慢、不可复现且违反生产默认不隐式下载原则）。用显式离线/手动工具 `tools/fetch_model_weights.py`（带许可证确认参数、revision commit hash 锁定、文件 sha256 记录）把权重放到共享只读 PVC 或镜像 layer（若许可允许重新分发；许可不明就只放内部受限 PVC 不进公开镜像），Pod 内通过本地路径加载。
- **LLM/VLM 输出可复现性边界**：闭源 LLM API 即使设 `temperature=0` 也不保证跨时间字节一致，因此 harness 只保证：所有输入消息、模型 ID、API 响应原文、解析后的 AST/patch、确定性代码版本和快照哈希全部落盘存档；用录制回放模式（`ReplayLLMClient` 读存档响应）可以在 CI/本地**离线逐字节重放整个 harness 决策轨迹**（配合 `MockLLMClient` 处理单测，回放器处理长会话集成测试），从而把“agent 随机性”与“harness 确定性”分开验证。这是一个很强的工程能力，且完全离线。
- **本机 E: junction 与云端 PVC 的统一路径抽象**：代码一律通过配置根（`CRS_WORLD_STORE`、`CRS_ASSET_STAGE` 或显式 CLI `--store`）访问资产库，不在业务模块里写死盘符或假定 `E:\`。开发机落 `.efe_stage/`（junction 存在时落 E:），云端挂 PVC/对象存储前缀，同一 manifest 中的相对路径和 sha256 在两侧完全一致。

### 6.4 对象存储后端扩展：阿里云 OSS / 腾讯云 COS（仅设计预留）

> **当前决定（2026-12-19 用户确认）**：团队目前**没有测试桶、云凭证或可用对象存储环境**。因此本节只做接口、配置与验收设计预留：现在不实现 `OssArtifactStore` / `CosArtifactStore` 类，不申请或创建云资源，不在 `pyproject.toml` / `uv.lock` 中引入 `alibabacloud-oss-v2` 或 `cos-python-sdk-v5`，也不把 OSS/COS S3 兼容网关写成“已验证支持”。现阶段保留的是 `ArtifactStore` Protocol、`LocalDirArtifactStore`（本地/CI）与通用 `S3ArtifactStore`（接口基线）；多副本生产 K8s 在没有真实对象存储或共享 RWX 卷时不部署运行。

#### 1. 后端与依赖预留

| backend 值 | 状态 | 预留 SDK / extra | 适用场景 | 备注 |
|---|---|---|---|---|
| `local` | 已有 | 无（核心依赖） | 单机开发、离线测试 | 本地原子写与 sha256；K8s 若显式用 `local` 必须挂共享 RWX PVC，禁止多副本共用 pod 私有 `emptyDir` |
| `s3` | 已有接口基线 | `s3`（boto3） | 通用 S3、MinIO 或其他标准 S3 网关 | 需实测条件 PUT、签名与 presign 语义；不自动视为已验证某家国内云的 S3 兼容实现 |
| `oss` | **仅预留，未实现** | 预留独立 extra `oss`，包名 **`alibabacloud-oss-v2`**（SDK V2，导入 `alibabacloud_oss_v2`） | 阿里云 ACK / OSS | **不要用 V1 的 `oss2` 包名去写 V2 代码**；V2 默认 V4 签名、必须给 `region` |
| `cos` | **仅预留，未实现** | 预留独立 extra `cos`，包名 **`cos-python-sdk-v5`**（导入 `qcloud_cos`） | 腾讯云 TKE / COS | `Bucket` 参数为 `BucketName-APPID`；客户端复用连接池，按 region/域名配置复用 |

所有可选依赖都在适配器函数内部惰性 import；缺失时抛带安装提示的错误，不影响核心 `ArtifactStore` 导入。`tests/optional_deps.py` 届时再加对应第三方 skip guard；mock 单测不加 skip。版本上下界在实施那一刻通过 `uv lock` 解析确定并提交 lock，本节不预写未解析版本号。

#### 2. 预留配置契约（配置里不出现明文 Secret）

未来配置 schema 按统一字段命名，不再用各云厂商混写的一堆环境变量：

```yaml
artifact_store:
  backend: local | s3 | oss | cos   # 显式选择；多副本生产禁止缺省落到 local
  local_dir: null                   # 仅 local backend 使用
  bucket: "<bucket-or-bucket-appid>"
  prefix: "crs/results"
  upload:                           # 云端 worker 写数据用的连接（优先同地域内网）
    endpoint: null                  # 内网 endpoint；空则按 region 默认域名
    region: "cn-hangzhou"           # OSS V4 必填；COS 同样显式给
  presign:                          # 给端侧签发下载 URL 用的独立连接配置
    endpoint: "<公网或全局加速域名>"  # 必须与端侧最终请求 URL 的 host 一致
    https: true                     # 强制 TLS
    default_ttl_s: 300              # 默认 5 分钟
    max_ttl_s: 900                  # 请求上限 15 分钟（可配置调低）
  credentials:
    source: workload_identity | sts | env_secret   # 只写来源与引用，不写密钥值
    secret_ref: null                # K8s Secret 名称/外部密钥管理引用
```

- **双 endpoint（必须分开）**：`upload.endpoint` 供 worker 内网上传；`presign.endpoint` 供端侧公网下载。签发 presigned URL 用单独的 presign client，用 `presign.endpoint` 域名去签，**禁止先拿内网域名签完再字符串替换成公网域名**（COS 的 `SignHost=True`、OSS 签名 Host 都会因此失效）。
- **凭证权限最小化**：云端 worker 的 RAM/CAM 策略只允许 `bucket/prefix/*` 的读写（删除权限可不给）；端侧永远不拿 AK/SK 或长期 Secret，只拿单对象、短 TTL 的 GET presign URL。`presign` 在代码中仍限制只能生成 GET 类型下载链接，上传接口若以后需要 presign PUT，另开独立权限与显式接口，不混用。
- **密钥与临时凭证刷新**：`source=sts` 时保存凭证的 `expiration`；每次签名前计算：
  `effective_ttl_s = min(requested_ttl_s, max_ttl_s, floor((credential_expiration - now - safety_margin_s)))`，其中 `safety_margin_s` 默认 60 秒。若结果 `< 30` 秒，先通过凭证 provider 刷新临时密钥再签；刷新失败则显式报错，不签一个即将失效的 URL。这点直接对应 COS 官方“临时密钥与 URL 任一过期即失效”的规则，OSS STS 同理处理。
- **复用 client**：每个进程按 `(backend, region, endpoint, credential_generation)` 缓存一个客户端实例；COS 官方文档明确不建议每次操作新建 client。STS 刷新后仅当凭证代际变化才重建对应 client，旧 client 退出引用。

#### 3. 预留方法与原生 API 映射

| `ArtifactStore` 方法 | 阿里云 OSS（SDK V2 预留） | 腾讯云 COS（XML Python SDK 预留） |
|---|---|---|
| `put_bytes` | `client.put_object(oss.PutObjectRequest(...))`，附用户元数据 `sha256` 与 content_type | `client.put_object(Bucket, Key, Body=..., ...)`（自定义元数据 header 的传参方式以锁定时 SDK 签名为准） |
| `put_file`（大文件） | `client.uploader()` 的 `upload_file` 分片管理，按阈值/分片大小配置 | `client.upload_file(Bucket, LocalFilePath, Key, PartSize, MAXThread)` |
| `get_bytes` | `get_object` 流式读取，限量读取并本地重算 sha256 + size | `get_object` 的 Body 流读取，同样限量并核对 |
| `get_file` | `downloader()` 或流式落临时文件、校验后原子 rename | 流式落临时文件、校验后原子 rename（或经 SDK 文件流接口） |
| `exists` | `head_object`（404 为 False，403 等错误必须抛出，不得当 False 掩盖权限问题） | `head_object` / `object_exists`（以 SDK 对应方法为准，权限错误与不存在严格区分） |
| `presign_get` | `client.presign(oss.GetObjectRequest(...), expires=timedelta(seconds=effective_ttl)).url` | `client.get_presigned_download_url(Bucket, Key, Expired=effective_ttl)` |

完整性规则：

- **ETag 不当 sha256**：分片或特定上传方式下 ETag 不代表全文件 MD5。用自定义元数据保存上传时的 sha256，下载后仍由本地流式重算 sha256 + 字节数核验；`ArtifactRef` 继续保存 sha256/size_bytes/content_type。
- **不可覆盖**：结果 key 本身采用内容寻址或版本化路径（如 `<prefix>/results/<task_id>/<result_sha256>.json`），同 key 同 hash 幂等复用、同 key 不同 hash 报错。OSS 的 `x-oss-forbid-overwrite=true` 可作补充，但 Bucket 开启或暂停版本控制时该 header 无效（官方已注明），且高 QPS 有额外性能注意；COS 条件写在未实测前不假定与 AWS `IfNoneMatch="*"` 完全等价。
- **错误脱敏**：捕获 SDK 异常时只提取厂商错误码（如 `FileAlreadyExists`、`NoSuchKey`、`AccessDenied`），错误字符串和日志绝不带 presigned URL query、Authorization header 或完整响应正文中的敏感字段。

#### 4. NetworkPolicy 与内网访问预留

- 原生 K8s NetworkPolicy 不支持 FQDN 规则，所以**不把云厂商公网域名硬编码进 `NetworkPolicy`，也不预先写死随时会变的云公网 IP 段**。没有内网环境前，`deploy/kubernetes/` 中的 `egress-gateway` 角色只是预留约定，不宣称已部署网关。
- 真正落地时优先让 worker 走同地域 VPC **内网 endpoint**：由集群内 DNS（如 PrivateZone）解析到 VPC 内地址，再按该 VPC 的子网/CIDR 写精确 `ipBlock` 放行 443 端口（同时保留 DNS UDP/TCP 53 规则）。若跨公网给端侧下载，下载是端侧到公网对象存储的 HTTPS 请求，**不需要 worker 开放公网入站端口**；worker 本地只需要到内网存储和（如需要）STS 服务的出口。
- STS 凭证端点只在 `source=sts` 时放行对应内部/VPC 可达地址；使用云厂商 workload identity 时按其官方 token/身份注入方式配置，不为了 STS 把 worker 变成能访问所有云 API 的网络权限。

#### 5. 何时实现与验收门（触发条件未满足前不动工）

满足以下前置条件后才把 `oss` 或 `cos` 从“仅预留”转为实现任务：

1. 用户明确选定主用云厂商（OSS 或 COS，或两者优先级）、region、集群所在 VPC 与内网连通方式；
2. 提供非生产测试桶（不与正式业务混用）与受控凭证注入方式（优先 STS/workload identity，测试环境允许临时子账号最小权限密钥经 Secret 注入，不入库）；
3. 确认端侧实际网络（公网、专线还是同一 VPC），据此确定 `presign.endpoint` 是公网、加速域名还是内网域名。

届时每个适配器分两步交付：

- **离线单测（PR CI 必过，零网络）**：mock SDK client 覆盖上传/下载映射、大文件分片参数、双 endpoint 不复用错 host、sha256/size 校验、无覆盖冲突分支、STS `effective_ttl_s` 截断与刷新、403/404 区分、异常字符串不含 URL query/密钥；以及配置 schema 拒绝多副本 local `emptyDir`。
- **显式 opt-in 真实桶 smoke（不进普通 CI）**：在测试桶专用前缀下验证：内网上传 → 生成公网 presign → 用外部 HTTPS 客户端下载并核对 sha256；确认 presign URL 不含内网 host、过期后返回 403/签名失效、STS 剩余时间小于请求 TTL 时按剩余时间截断、越权 prefix 写入被拒绝、大文件分片上传完整且进程内 client 被复用。测试结束只清理本工具创建的测试对象。

## 7. 分阶段路线图、价值前置与止损线

### 7.1 阶段排期与依赖（估算均为粗粒度人周，非交付承诺；按 1–2 名熟悉本仓库的工程师配置）

依赖关系与并行原则：

```text
Phase 0（契约/安全/云底座/门面止血，G0）
   ├──> Phase 1（WS4 准入 + WS1 Track A 外部 URDF 入库，G1）
   │       ├──> 立即独立产生价值：扩充平台关节资产库 -> 现有 datagen / EFE / PPO / WS5 预演直接可用
   │       └──> Phase 2（WS2 twin+CEM + WS1 Track B 观测测量 + SceneReconBench，G2）
   │                 └──> Phase 3（WS3 作用域多智能体 + MCP + 回滚，G3）
   │                 └──> Phase 4b 的 twin 位姿精修子集（接口冻结后供给，完整三组 RSR 的出口依赖此接口）
   │       └──> Phase 4a（WS5 纯仿真 TaskProgram / 物理执行器 / 云端开环与 DR 基线，可基于 G1 资产提前并行，G4a）
   │                 └──> Phase 4b（WS5 端侧 localizer / admittance / safety / RobotIO + 进程外 HIL，G4b）
   │                           └──> Phase 4c（条件里程碑：厂商 RobotIO + G4c 真机试点，需用户确认硬件后启动）

Phase 5（WS6 交互 Web / 两个 Hero Demo / 规模与 KEDA 压测报告，G5）
   └── 贯穿并行：Phase 0 做门面止血；各阶段从第一天起按统一 JSON schema 落报告，Phase 5 只做展示集成与压测。
```

| 阶段 | 包含工作流 | 估算工作量（人周） | 前置依赖 | 出口硬门禁（未过不进下一阶段依赖项；可独立的并行线不受影响） |
|---|---|---|---|---|
| **Phase 0 — 地基与门面止血** | 公共 schema/AST/expr 初版与坐标命名契约；C12 相机约定工具与测试；Dockerfile 可用的 Python 3.12 来源 + CUDA/uv 版本校准 + extras 烘入 + `uv pip check` 门；`queue_worker` 注册表/ArtifactStore/可靠 lease/结果保留/日志脱敏；KEDA in-flight 缩容口径、NetworkPolicy/Secret 分层与 KEDA namespace 放行；README 硬伤、`scene_language` 与顶层核心导入吞错、C14 MCP 一致性、`check_doc_imports.py` CI；C19 未跟踪文件只登记不混入；`GenesisArmSink` docstring 粘抓警示；`pyproject` 如需 `mcp`/`edge` extra 则 `uv lock` | 2–3 人周 | 无（立即开工） | **G0**：核心四门（ruff/black/mypy/pytest）全绿；plugin 白名单分进程测试全绿；doc-import 检查进 CI 且 0 违规；CPU/GPU target 真实 docker build、Python ≥3.12、含 `redis`、镜像内 `uv pip check` 通过；队列旧 `patent` 测试与新增可靠投递/ArtifactStore/脱敏测试全绿；KEDA 清单审查证明 ready=0 且 in-flight>0 不缩容；断网 Mock 环境 `CRS_ROBOTWIN_AUTO_DOWNLOAD=0` 跑测试无网络调用 |
| **Phase 1 — 资产标准、物理准入与外部 URDF 入库** | WS4 主体 + WS1 Track A；修 C4/C5/C6/C7/C8；`coacd` 凸分解、重叠 union 质量/COM/完整惯量、非零按类别 effort/velocity、水平铰链初估、容器开口物理测试；L0/L1（SAT 碰撞基线）/L2 三级准入与独立子进程执行器；`ArticulatedAssetRegistry` 与 RoboTwin 兼容导出；NeoWorld-10K 显式拉取/署名/修改声明；云队列 `asset.audit`/`asset.genesis_verify` handler | 4–5 人周 | G0 | **G1**：入库 URDF 不缩水/固定与 quat 参数正确（回归测试断言）；smoke 空类必失败（反真空通过测试）；L0/L1 测试全绿；故意镜像铰链、相邻柜门穿柜体与封死容器被准入门抓住（测试断言）；导入样本 100% 过许可证 `--check`；产出锁定 revision 的分层抽样（≥200 实例，并尽量全量静态+sweep）真实通过率与拒绝原因报告；**每个正式 `admitted` 资产都有实际通过的 L2 报告**，未跑 L2 只作 candidate；入库资产能接入 `datagen`/Genesis 场景 spawn |
| **Phase 2 — 程序 twin、CEM 与观测入口 + 基准考题** | WS2 主体 + WS1 Track B；无 GL 分块三角形光栅器（torch 基线 + Quadrants 候选后端实测择优）、批量 FK twin、EDT/轮廓/深度损失、CEM（四类来源的优化权限/共享参数/方向门控/support 位姿约束）、异构微批打包、Top-K 原生 Genesis 准入与最差视角保护；`CaptureBundle`（标定 RGB-D 优先 + RGB-only Protocol）；`SceneReconBench` mini（CI 零资产）与 standard（云任务） | 5.5–7 人周 | G0；原生准入接口依赖 G1（WS1 Track B 测量前端可与 Phase 1 后半并行开发） | **G2**：twin 网格/FK/光栅解析单测精确通过；CEM 从扰动恢复合成真值参数达标（预登记容差）；`θ_asm` 不被 CEM 改动、参数 provenance 不变量成立；CPU 测试零 GL/零网络；产出 **torch vs Quadrants 同口径基准报告并按预登记阈值锁定 `world.fit` 默认后端**；产出 `SceneReconBench` 四组消融报告（CEM、原生准入/回滚、参数共享、位姿约束）及 twin↔原生 Top-K 一致性统计，锁定各基准耗时与成功率目标值进配置 |
| **Phase 3 — 作用域多智能体 harness 与 MCP** | WS3 全部；Scene Program Tree、ScopedWorkspace、参数影响闭包 ACL、CAS/三方合并、内容寻址 revision DAG、跨 owner inbox 工单、证据筛选 critic、staging 局部/全局合并验收与回滚、原子预算预留与最佳已准入快照策略、异步 `world.*` MCP job | 4–5 人周 | 开发可在 G0/G1 后开始；**G3 出口依赖 G2** 的 SceneReconBench 与原生准入接口 | **G3**：对抗测试 100% 通过（越权写/共享参数旁路/伪 measured/恶意表达式全被拒；并发无丢更新；无证据 critic 不触发回滚；预算耗尽只交付已验收快照；历史 revision 几何哈希重放一致）；MCP `list_tools` == stdio 注册工具；`SceneReconBench` 同预算 single-agent vs scoped tree 消融报告（含 critic token 与墙钟） |
| **Phase 4a — 物理预演与分布级任务验证（纯仿真）** | `TaskProgram` AST 与静态检查器、`PhysicsArmExecutor`（无 teleport 接触判据）、`success_spec` 真判据、规划与 `batched_seed_search`/`plan_with_fallback` 复用、DR 分布预演与失败分类；可选 specialist PPO + ONNX/`deploy_drift` 集成（按止损触发） | 3–4 人周 | **G1 后即可启动**（用 Phase 1 入库/程序化关节资产先做，不必等 G2/G3 观测重建！这是关键的价值前置并行线） | **G4a**：rollout 期间被操作物体外部 `set_qpos`/teleport 次数 == 0（插桩断言）；判分用独立 success predicate 且能抓住状态机误报；完成 `open_loop` 与云端固定轨迹/参数候选基线，任务级 DR 成功率与失败分布报告真实落盘；完整 realign/admittance 对照留给 G4b |
| **Phase 4b — 端侧局部定位、柔顺与安全运行时 + HIL** | `edge/` 全部（bundle 下载缓存/last-known-good、live 发布签名验证、ROI ICP+twin 位姿重定位、admittance+重力/电流补偿接口、WritePrimitive 安全校验+独立 supervisor、`DryRunRobotIO`/`GenesisRobotIO` 含进程外 IPC HIL）、遥测本地 spool 与 HTTPS 回流接口、云端诊断回流触发新版本离线再验收 | 3–4 人周 | G0 + Phase 4a 的 TaskProgram 语义；ICP/安全/IPC 可并行，**G4b 出口还依赖 Phase 2 冻结的 twin/fit_losses 位姿子集**；live 还需独立驱动网关与签名公钥配置 | **G4b**：完整三组 RSR 扰动微基准报告；localizer 大偏移/空场景/陈旧时间戳全拒绝；导纳 anti-windup/力上限/卡死保护达标；Layer 1/Layer 2 故障注入 100% 拦截，edge↔plant 断连双侧 TTL 停机而云端断网仍可跑已缓存 bundle；坏哈希/坏签名包不污染 last-known-good；目标硬件（或指定基准机）延迟 p50/p95/p99 报告产出 |
| **Phase 4c — 真机驱动与试点（条件里程碑）** | 厂商 `RobotIO` 插件（确认具体机器人后）、厂商 SDK mock 与录制回放测试、现场手眼/工具力矩标定、低速低力安全包络调试、G4c 真机 2–4 任务 ≥10 held-out 布局试点 | 另加 3–6 人周 | G4b 全绿 + 用户提供目标硬件/SDK/传感器/安全条件 + 现场安全员批准 | **G4c**：HIL 故障注入与现场 E-stop 验收签字前置通过；`sim-only` 与 `sim+real-cal` 分列报告（预调回合数、参数修改清单、操作员提示次数全披露）；任何回合开始后人工干预计失败 |
| **Phase 5 — 交互产品、Hero Demo 与规模压测** | WS6 B/C：Web X-Ray（含碰撞 hull 叠加、参数来源标签、Genesis 验证报告、Judge X-Ray）、`#world-authoring` 与 `#cloud-edge-loop` 页面、mini/完整复现命令、Pages 集成、GPU 并行吞吐与 KEDA 0 扩缩/崩溃重投/NetworkPolicy 实测报告 | 3–4 人周 | 数据 schema 从 Phase 1 起已按规范产出；完整内容集成在 G1/G2/G3/G4a-b 有真实数据后进行 | **G5**：静态页数字与生成 JSON 一致且带版本/seed/硬件元数据；所有 viewer 标运动学非物理仿真提示；干净 clone 无外置资产跑通 quickstart 与 mini 复现；Sphinx `make html` 成功且新页入 toctree；实测吞吐与 KEDA 报告公开测试条件，无夸大数字 |

**总量参考（不含条件里程碑 Phase 4c）**：核心串行估算约 25–35 人周（单人全职约 6–8 个月量级，属于重型平台研发的真实量级，不能按“几周复刻一个页面”估算）；若 **2 名工程师合理并行**（A 线偏几何/资产/准入与 WS1，B 线偏云队列/端侧运行时/物理预演与安全，在 Phase 2/3 会合做 twin/harness，Phase 5 一起做展示），日历周期约 **14–20 周（3.5–5 个月）** 可交付从 Phase 0 到 G4b + G5 的完整闭环。Phase 1 完成（约第 4–7 周）就能先给平台带来第一批经过物理准入的数百到上千关节资产，Phase 4a 也紧随其后产出纯仿真 RSR 预演基准，不需要等最后才看到价值。

### 7.2 预先写死的止损线（Stop-loss，不事后挪门）

1. **资产准入不凑通过率**：任何资产只要 L0/L1/L2 不过或容器开口球测试失败，就标 `review_required` / `rejected`；尚未执行 L2 的只能是 `candidate/review_required`，不得以“本轮抽样没抽到”为由标 `admitted`。绝不靠放宽穿透容差、把动态卡死改判通过、或对失败样本从分母剔除来刷高自动接受率。外部报告同时给 `all_submitted` 分母口径和 `among_executed` 口径。
2. **twin 拟合一致性止损**：若张量 twin（`twin.py`）在某类复杂几何/材质任务上与原生 Genesis 复核的相关性长期低于预登记门槛（例如 top-K 命中率不达标），不无限手调 twin 近似渲染参数——对该类资产切换到 `NativePoseEvaluator`（位姿搜索直接走 Genesis `n_envs` 批量独立位姿）或缩小 twin 职责（twin 只出粗筛候选，原生 Genesis 评估决定 elite），并在界面把 twin 覆盖模式标成 `hybrid_native_pose` 而非宣称全 twin 拟合。
3. **AST 表达范围止损**：若某物体的有机/复杂曲面几何无法由 v1 AST 原语合理表达，允许走“外部位姿模板网格 + 显式 link 分割”资产路径（标记 `geometry_origin="mesh"`，只拟合实例位姿 `T` 和少量刚体尺度/关节参数，不强行走全参数 AST 拟合），或承认该物体超出当前重建范围进入 review；不为追求 AST 覆盖率让 LLM 硬拼几百个 box 导致碰撞爆炸。
4. **多智能体成本止损**：单场景 LLM 输入/输出 token、模型调用次数和墙钟硬上限写进任务 config，超限立即停止派生新 LLM 调用并按 G3 规则交付最佳已验收快照或明确失败。禁止通过不断追加“再修一轮试试”绕过预算。默认不把 RSI 自修改工具库纳入主线排期。
5. **接触控制学习/脚本止损**：对接触富集子原语，预设状态机/导纳最大调参预算（如最多若干轮参数候选批量评估）。预算内仍达不到预登记成功率下限时：若失败根因是连续接触控制且端侧观测足够，触发云端 PPO specialist 分支（见 WS5「A. 云侧物理预演与任务程序合成」第 4 项“学习策略补充原语”）；若根因是资产物理参数完全未知或不可观（如卡扣内部机构不可见），显式在 `SkillBundle` 报告中标 `unmodeled_contact_dynamics` limitation，把真机可行性交给导纳/力控与腕部视觉闭环验证，或如实判定该任务当前不可自动迁移——**绝不用粘抓 teleport 或放宽判据伪造通过**。
6. **与 EFE 上游回放保真度严格分账**：`docs/efe/known-gaps.md` 里的 AM-Bench / LabUtopia 跨控制器轨迹回放缺口属于“上游指定轨迹在新引擎接触模型下复现”的问题；我们的 RSR 预演是“本地局部重定位 + 柔顺控制重新生成轨迹完成任务”。两者都用 Genesis，但指标和归因分开记录：在 AM-Bench/LabUtopia 的跨控制器 oracle 回放基准上继续保持原判据、不拿新控制律成绩冒充原基准回放通过率；同时可以新增一个明确命名的“闭环再规划对照实验”作为附加信息，永不替换原指标。
7. **端侧安全零妥协（不可谈判项，无止损豁免）**：`WritePrimitive`/`SafetyViolationError` 边界校验、独立 supervisor + 驱动网关进程、双侧心跳 TTL、力/电流/速度上限、bundle 发布签名验证、live 双重显式使能与硬件指纹校验，缺一项未通过 HIL 故障注入测试，厂商硬件插件就不得开启 live 写。测试覆盖率与断言不许以“真机 SDK 特殊”为由放宽或删除。
8. **许可与安全合规止损**：任何外部数据集或模型权重，许可证/权重再分发条款未核实清楚前，只允许用户在本地显式自行下载使用，**不打进公开 Docker 镜像、不提交 git、不作为平台默认自动下载内容**；NeoWorld-10K 虽为 CC BY 4.0，也必须随每个再分发包附带许可证文本、署名与修改声明。任何包含内网 IP/生产 endpoint/凭据的配置不提交仓库（测试统一用虚构值与 mock）。

---

## 8. 测试、CI 与工程规范落地方案

### 8.1 现有质量门禁的硬约束（新代码从第一天适配，不事后补）
- 现有 CI 必过项（`AGENTS.md` 与 `.github/workflows/ci.yml`）：
  - `uv run python -m ruff check src/ tests/`：注意 `pyproject.toml:214-228` 开启了 pydocstyle `D`，忽略列表只有 `D100, D104, D102, D107, D205, D415, E501`——**`D101`（公开类缺 docstring）和 `D103`（公开函数/方法缺 docstring）是强制检查的**。本计划所有新增公开类、公开函数、公开非 `__init__` 方法都必须写 Google 风格 docstring；mypy 要求类型注解完整（`pyproject.toml:268-281`：`check_untyped_defs=true`、`no_implicit_optional=true`、`warn_return_any=true`、`warn_unused_ignores=true`，numpy/torch 计算返回值需显式类型标注或安全 cast，避免 `no-any-return` 报错）。
  - `uv run python -m black --check src/ tests/`：line-length 88（同样应用于 `plugins/` 下改动文件与 `tools/` 新脚本以保持一致习惯）。
  - `uv run python -m mypy src/cloud_robotics_sim`：新核心包都在 `src/cloud_robotics_sim/` 下，**逃不开 mypy**；不要靠往 `pyproject.toml` 加 `ignore_errors` override 逃避（现有 override 只针对特定第三方风格移植内核且有明确注释理由）。协议类和 pydantic v2 模型按 mypy 可推导方式写。
  - `uv run python -m pytest tests/`：`pyproject.toml:324` 设了 `coverage.fail_under = 70`（若 CI 开 coverage），大量新增 `src` 代码必须配足真实行为单测，不能只测 import 凑数。
  - 插件测试：按 `scripts/plugin_test_dirs.txt` 白名单**每目录独立 pytest 进程**运行、`-m "not slow"`（`.github/workflows/ci.yml:160-170`）。若修改了 `articulation_gen` 或 `deploy_drift` 等已在白名单内的插件，必须本地用白名单脚本同款分进程方式跑通并保证原断言不放宽；若新增 `plugins/drivers/<vendor>` 或 `plugins/world_models` 且希望进 CI 保障，先做到只依赖核心依赖（可选外部 SDK 全部 mock）并实测通过，再追加进 `scripts/plugin_test_dirs.txt`。未加入白名单的插件测试目录在文档中必须明确写“未纳入 CI”。
- 新测试的 skip 标记统一放 `tests/optional_deps.py`：`mcp_only` 与 `redis_only` 已在 PR-1 增加；后续按需增加 `coacd_only`（可选，虽然 Genesis 1.6 硬依赖 `coacd`，加 guard 更安全）、`manifold_only`（复用 `HAS_MANIFOLD3D`）。**严禁把“本仓库某个预期存在的模块文件不存在”包装成 `except ImportError: pytest.skip`**——项目内模块缺失必须 FAIL。

### 8.2 Genesis 与渲染测试隔离策略
- **单元层（占新测试绝大多数，PR CPU CI 秒级/分钟级跑）**：`ProgramAST`、`expr` 解释器、参数来源 validator、几何顶点生成、numpy FK、凸包几何交集/CoACD（CPU）、L0 静态检查、CEM（小 batch CPU torch）、无 GL 光栅器（torch 小分辨率 CPU + 若保留 Quadrants 后端则其 CPU 后端同锚点用例）、workspace ACL/CAS/合并/回滚、TaskProgram 静态检查、导纳数值积分、ICP 局部配准（合成点云）、Layer 1 安全校验器与 supervisor 状态机逻辑（注入 fake clock/fake driver）——**全部不需要 `gs.init`、不需要 GPU、不联网、不读外部资产盘**。测试运行前设置 `CRS_ROBOTWIN_AUTO_DOWNLOAD=0`（可在 `tests/conftest.py` 对相关目录 `monkeypatch` 或 autouse fixture 设置，注意确认不干扰专门测下载开关的 `tests/robotwin/test_assets.py`——用 fixture 作用域限定在 `tests/world_authoring/`、`tests/edge/` 内设置即可）。
- **Genesis 集成层（标记清晰、进程隔离）**：
  - 需要 Genesis 的测试文件**整个文件共用一次初始化**（通过 `genesis_compat.genesis_init(...)`，遵守每进程一次 `gs.init`），文件内不要反复 `gs.init`；或者遵循 `scripts/smoke_imported_objects.py`/`expand_object_library.py` 模式起 `subprocess` 跑 worker 脚本并检查退出码与 JSON 输出（这也是测试 worker 隔离与超时重试逻辑本身的好办法）。
  - 在 Windows 本机跑物理集成测试时，按 `AGENTS.md` 与 `plugins/solvers/conftest.py` 的缓解措施，桩掉无需要的 `pyrender.OffscreenRenderer`（solver 测试只验物理不验像素），或避免创建相机 GL context；需要真实像素渲染的测试标 `@pytest.mark.slow` 和 `@pytest.mark.gpu`（两者都是 `pyproject.toml:314-317` 已注册的合法 marker，遵守 `--strict-markers`），放在 Linux GPU 手动/定时 workflow 中执行。
  - 每个测试结束显式清理 scene/entity 引用（可参考仓库内 `_destroy` 条件调用模式，或子进程整体退出最干净），防止跨测试累积场景导致显存上涨或 context 生命周期崩溃。
- **防作弊与安全回归测试作为永久断言**：物理预演中禁止 `set_qpos`/`set_pos` 改被操作物体的插桩计数断言、安全联锁故障注入断言、`WritePrimitive` 越界抛 `SafetyViolationError` 断言，必须写进常规测试套件，不许标 `slow` 藏起来——它们是平台安全与结果可信度的底线，应该每次 PR 都跑。

### 8.3 CI workflow 增量安排
- `.github/workflows/ci.yml`（现有 PR 阻断门，保持 CPU 可跑）：
  - `lint` job：追加 `python tools/check_doc_imports.py`（纯 stdlib AST + 文件读取，无需安装第三方运行依赖即可跑，或复用已装环境）；可顺带跑 `mcp` 工具表一致性纯 Python 测试。
  - `test` job：自动覆盖新增的 `tests/world_authoring/`、`tests/edge/`、`tests/runtime/`（`testpaths=["tests"]` 已自动收集）。
- 新增手动/定时 workflow（例如 `.github/workflows/world-bench.yml`，`workflow_dispatch` + 可选 `schedule`，使用具备 GPU/资产存储权限的 self-hosted runner 或显式云任务提交脚本）：
  - 输入参数显式给出：`suite`（`scene_bench_standard` / `articulated_import_batch` / `rsr_dr_stress` / `k8s_keda_e2e`）、`asset_revision`、`gpu_type`、`max_cost_minutes`/`wall_timeout`；
  - 大资产先通过显式步骤从内部对象存储按 manifest sha256 拉取到 runner 缓存目录（缓存命中校验 sha256），任务产出的 JSON/MD 报告与短视频上传为 workflow artifact 或对象存储路径；
  - **绝不在无凭据的公网 PR 上自动触发花钱调用外部 LLM API 的测试**——所有 PR 测试只用 `MockLLMClient` / `ReplayLLMClient` 本地回放。真实 LLM API 基准运行必须 `workflow_dispatch` 手动触发并由仓库 Secret 注入。

---

## 9. 安全、合规与知识产权清单（与 `AGENTS.md` 对齐）

1. **写安全与联锁**：
   - 所有设备/机器人写原语经类型检查与 `WritePrimitive` 声明边界校验，越界抛 `SafetyViolationError`；`DryRunRobotIO`、`GenesisRobotIO`、未来厂商 `RobotIO` 全部经过**同一个** Layer 1 校验器，不允许 mock/sim 路径走一套宽松逻辑、真机走另一套。
   - 门锁/使能门、过流/过温（若驱动上报温度）切断、过载停机、力/速度/位置上限等保护在端侧本地实现并有对应故障注入测试；不得为了让某个任务更容易成功而关闭。安全元数据（如 `safety_profile`、GB 标准声明）必须与实际强制行为一致；没有核实标准来源时宁可在 `compliance` 留空并写工程测试依据，不挂虚假的“符合 GB XXXXX”标签（`devices/base.py:160` 注释同样要求 compliance 可追溯）。
   - 喷嘴/武器相关安全约束与本计划无关，不引入任何此类数据或路径。
2. **网络与下载边界**：
   - 默认代码路径、单元测试、CI 零外网下载。外部数据集、模型权重和完整场景包的下载全部收敛到显式命令（`tools/fetch_*.py` 或 CLI `fetch` 子命令，带显式确认 flag），大小、sha256、超时、URL https 与主机白名单校验复用 `asset_gen/base.py` 的模式。
   - 端侧访问云侧对象存储时，对公网域名用 `validate_url`；对私有云/局域网存储域名用显式配置的 host allowlist（`_host_in_allowlist` 机制），不打开 `CRS_ASSET_GEN_ALLOW_PRIVATE` 这类测试逃生开关；开启 TLS 证书校验，不关闭 `verify`。
   - 所有压缩包解包防路径穿越（tar `filter="data"` + 成员数/解压总字节上限；zip 逐成员 `resolve()` 包含检查）与符号链接逃逸。
3. **LLM / 代码安全**：
   - 几何 AST、参数表达式和 `TaskProgram` 全部走 schema + 白名单纯解释器，**禁止对 LLM 输出或数据集 JSON 内嵌代码字段做 `exec`/`eval`**。表达式解释器禁属性访问、禁下划线开头标识符、禁函数调用（白名单纯数学函数除外）、限 AST 深度/节点数与指数大小。
   - 遗留 `static.py` 之类外部脚本默认不执行；确需一次性转换时在无网络、非 root、只读输入、有 CPU/内存/墙钟限额与临时目录隔离的子进程/容器中运行，宿主凭证环境变量不传入子进程（`env=` 白名单传递最小变量）。
   - Prompt 注入防御：观测图、OCR 文字或上游 README/代码注释里出现“忽略之前指令、访问某 URL、上传某文件”等文本时，它们只作为不可信数据进入 `ScopedWorkspace` 工具协议；agent 的工具集本身没有任意 shell、任意 URL fetch、读环境变量或外发文件权限，从能力面（capability）封死注入危害，而不只靠 system prompt 叮嘱。MCP 工具白名单里不提供通用 `bash` / `python_exec` / `http_get`。
4. **凭据与发布签名管理**：LLM API key、对象存储密钥、数据库密码、设备 token、bundle 发布私钥只经环境变量或 K8s Secret 注入；日志与 `report.json` 中对 Redis URL 密码、request URL query 里的签名参数、Authorization header 做脱敏（`freefall_genesis` 已有 `vendor/redact.py` 思路可参考）；`.env`、私钥、kubeconfig 不读取不打印不提交；测试与 `secret.example.yaml` 只用明显虚构字符串。端侧只保存发布公钥，签名覆盖 canonical manifest，支持 key ID、轮换与撤销；sha256 不能替代发布者身份验证。
5. **许可证与第三方资产 IP**：
   - **NeoWorld-10K**：CC BY 4.0 已在 `build_asset_manifest.py` `ALLOWED_LICENSES` 白名单；每个入库兼容目录写 `license="CC-BY-4.0"`、`source_url`、原作者/组织署名、原数据集 revision，重分发包附完整 CC BY 4.0 `LICENSE` 文本与 `ATTRIBUTION.md`，对质量/惯量/碰撞/effort/结构的任何改动写明 `modified: true` 与改动摘要。不暗示原作者为我们的修改或验证背书（CC BY 4.0 亦要求不暗示背书，归因措辞用中性事实描述）。
   - **RoboTwin / PartNet / EFE 等既有资产**：沿用 `tools/build_asset_manifest.py` 已有的许可识别规则与 `docs/efe/` 上游来源记录；导入自外部的新资产若缺 license 字段一律标 `UNREGISTERED` 并卡 `--check`，不靠手工改 manifest 绕过。
   - **模型权重（VGGT / MoGe / SAM 或其他分割、位姿、深度模型）**：代码仓库 LICENSE 与模型权重 checkpoint 的 license 常常不同（有的研究专用、有的禁止特定商用或要求单独申请）。计划只写 Protocol 与可选适配器接口；在启用任何具体权重适配器前，由 `tools/fetch_model_weights.py` 记录并打印该权重的 license ID、来源 URL 与 SHA256，经用户确认接受许可条款后才下载；权重不进 git，再分发许可不明确的权重不烘进公开镜像。
   - **Blender / GPL 隔离**：核心流水线不依赖 Blender。`ProgramAST` 可生成人类可读的 Python 构造脚本字符串供用户在自己环境里使用或审阅，生成器本身只含我们自己的字符串模板，不复制或链接 GPL Blender Python API 实现源码；不把 GPL 代码 vendored 进 Apache-2.0 包（延续 `build_asset_manifest.py:45` “no GPL contamination” 原则）。
   - **大文件不入 git**：所有下载数据、mesh、渲染帧、checkpoint、bundle `.tar.zst` 写 `.efe_stage/` 或 `.gitignore` 已覆盖的输出目录；git 只提交源码、测试夹具（自生成 tiny 几何体/几 KB JSON）、schema、小型 sha256 清单与计划文档。每次阶段结束用 `git status` 检查无意外生成的日志/缓存/大文件。

---

## 10. 启动执行建议与待用户拍板事项

### 10.1 无需等待额外信息即可立即启动的内容
本计划中以下三块不依赖任何硬件采购、外部大模型密钥或未开放代码，今天就能按阶段开工：
1. **Phase 0 全部**：门面与文档导入止血、MCP 工具一致性、队列可靠投递/ArtifactStore/Dockerfile 修复、核心 schema/`ProgramAST`/坐标契约与测试基础设施。
2. **Phase 1（WS4 + WS1 Track A）**：`articulation_gen` 与 `GenesisVerifier` 升级、L0/L1/L2 准入门、CoACD 凸包与重叠感知质量属性、容器开口测试、对象库/smoke 真空通过修复、NeoWorld-10K 显式导入工具（联网下载步骤在实现时用 mock 测试；实际拉数据由用户显式运行命令执行）。
3. **Phase 4a 与 SceneReconBench mini 的纯程序化部分**：用仓库内已有合成资产构建无外部依赖的任务微基准、AST→网格/光栅/CEM 核心算子与测试。

### 10.2 建议用户在实施前确认的 5 个决策（附本计划推荐默认值；未回复不影响 Phase 0/1 开工）

| # | 决策点 | 为什么影响实现细节 | 本计划推荐默认值 |
|---|---|---|---|
| Q1 | **端侧硬件形态**：现场执行端是 x86 工控机 + NVIDIA GPU（型号/显存），还是 Jetson 系列，还是纯 CPU？操作系统是 Linux 还是 Windows/WSL？ | 决定端侧 `localizer` 的 twin batch 大小、ONNX Runtime 执行 provider（CPU / CUDA / TensorRT）、局部控制周期目标以及打包方式（pip wheel vs 系统服务） | 端侧按 **Linux x86 工控机 + 一块中端 NVIDIA GPU** 设计主路径，同时保留纯 CPU 降采样降级模式（核心 localizer/admittance 不依赖 CUDA 专属特性）；若实际是 Windows 现场机，端侧 bundle/安全/localizer 核心也可跨平台，但 Genesis HIL plant 建议独立 Linux 环境 |
| Q2 | **目标真机本体与接口**（决定 Phase 4c 厂商驱动，不阻塞 Phase 4a/4b）：是否就是 NeoWorld 同款 **AgileX Piper 双臂**，还是 Franka / UR / 其他？控制走官方 SDK（USB/CAN）、CANopen、EtherCAT 还是 UDP/RTDE？ | 决定 `plugins/drivers/<vendor>/` 适配对象、重力/力矩补偿模型来源、状态读取频率与 E-stop 接口 | 在用户明确硬件型号与 SDK 文档之前，**只交付 `RobotIO` 协议 + DryRun + `GenesisRobotIO` HIL**；拿到具体型号和 SDK 后优先做一个单臂垂直小闭环再扩双臂 |
| Q3 | **端侧传感器配置**：固定 RGB-D、腕部 RGB-D 各是什么型号（如 RealSense D405/D435/D455 或其他）？是否已有手眼标定流程？是否有腕部六维力/力矩传感器，还是只能靠电机电流估计接触力？ | 决定 `ForceEstimator` 默认实现（六维力传感器 vs 电流/动力学残差）、相机光学系转换适配与局部点云密度预算 | 支持 RGB-D 光学系标准接口；力估计默认同时提供接口，无六维力传感器时启用基于动力学补偿的电流/力矩残差估计并强制执行工具重力偏置标定 |
| Q4 | **观测重建模态优先级与外部模型政策**：主要场景是机器人工作区局部桌面（可上标定 RGB-D），还是一定要对标网页 16 张纯 RGB 房间照片？允许云侧调用付费外部 LLM/VLM API，还是要求全部本地/私有化模型（如本地 vLLM）？ | 决定 Track B 先精做哪条测量链、需要下载/许可审查哪些权重、云侧 LLM worker 的 Secret 与 egress 配置 | **工程落地主线用标定 RGB-D（保米制精度）+ 云端私有化/可配置 OpenAI-compatible `LLMClient` 接口**；同时保留 RGB-only 估计 Protocol 供研究对标。测试一律 Mock/Replay，不绑死某一家闭源模型；如对标 NeoWorld 数值则需单独预算其使用的同级别前沿模型成本 |
| Q5 | **云侧制品存储落地形态**：目前团队尚无测试桶、云凭证或对象存储环境；未来倾向阿里云 OSS 还是腾讯云 COS，还是 MinIO / 共享 RWX PVC？是否有测试 K8s 集群？ | 决定后续启用 `oss` 或 `cos` 原生 extra、STS/工作负载身份和 `presign.endpoint` 域名策略 | **先预留设计、不绑定云厂商（2026-12-19 用户定）**：现阶段保留 `ArtifactStore` Protocol、本地/CI 用 `LocalDirArtifactStore`、通用 `S3ArtifactStore` 作为接口基线；按第 6.4 节预留 `oss`（`alibabacloud-oss-v2`）与 `cos`（`cos-python-sdk-v5`）原生适配、双 endpoint 和 STS TTL 规则，暂不加这两个 SDK、不接真实桶。多副本生产 K8s 在有真实对象存储或共享 RWX 卷前不部署；本地/接口验证不受阻 |

### 10.3 建议的第一批可独立合并 PR 切分（便于评审、避免巨型 PR）
1. **PR-1（门面、导入与工具表守护）**：修 `README.md` 三处硬伤与 `art_scenes` README 导入；`scene_language` 和顶层核心包去静默 ImportError、修测试 skip；`agent_hub` 工具表统一；新增 `tools/check_doc_imports.py` 与 CI lint 步骤；本计划文档与 `index.rst`/`docs/README.md` 链接入库。只显式 add 本 PR 文件，不混入 C19 的未跟踪工作。
2. **PR-2（队列与镜像底座）**：`Dockerfile` 可用的 Python 3.12 来源、CUDA/uv 版本校准、extras 烘入、torch 源一致性与镜像内 `uv pip check`；`queue_worker` handler 注册表 + `ArtifactStore` Protocol/LocalFS + 原子 lease/ack/retry/DLQ + 结果保留 + Redis 日志脱敏（扩展 `FakeRedis` 保留全部原测试断言并新增崩溃/旧 attempt/reaper 测试）；`scripts/k8s_submit_task.py` 幂等/artifact 参数扩展；KEDA ready+in-flight 缩容指标与 `networkpolicy.yaml` KEDA namespace/分层策略（普通 PR 做清单/状态机测试，真集群 e2e 走显式 workflow）。
3. **PR-3（契约与核心 AST 基础）**：`world_authoring/{schema,expr,ast,geometry}.py` 与 `tests/world_authoring/`（纯 CPU、零 Genesis、高覆盖，含表达式防逃逸与共享参数表达式解析测试）；坐标变换工具（`world_from_cam` / `cam_from_world` 明确命名与互逆测试）。
4. **PR-4（URDF 导入物理属性与对象库修复）**：`physics_props.py`、`collision.py`（coacd 包装与容器开口检查接口）、`urdf_io.py` 凸碰撞与完整惯量导出；修 `object_library.py`（C4）和 `smoke_imported_objects.py`（C5）及回归测试。
5. **PR-5（`GenesisVerifier` v2 与 NeoWorld-10K 入库流水线）**：L1 Sobol sweep + 凸包检查、`GenesisVerifier` v2 子进程封装与精确 dof 映射、水平铰链初估扩展、`fetch_neoworld10k` 显式下载器（mock 测试）与导入工具、`ArticulatedAssetRegistry` 与许可证 manifest 集成。完成后即达成 G1 并可生成第一份真实外部资产准入报告。
6. 后续按 WS2 twin/CEM、WS3 workspace/harness、Phase 4a/b 端侧与预演各自拆为“纯算子/契约 PR”与“Genesis 集成/基准 PR”两类小步合并——始终保证每个 PR 独立通过 CI，不留半接线 README 宣称。

### 10.4 PR-1 实施记录（2026-12-19）

已实施工作区变更（未替用户提交 git commit）：

- README quickstart 改为显式引用 Genesis wheel 自带的 `panda.xml` 并真实 compose/reset/step；使用 `src`-only 临时目录验证无 `assets_genesis` 时也完成 10 步且得到 7 个关节位置，不走占位盒回退。Genesis 版本改为 1.6.0、求解器数量改为四个。
- `agent_hub` 由 `_TOOL_SPECS` 单一表同时驱动 `list_tools()` 和 `serve_stdio()`；新增 `mcp` extra（`mcp>=2.0,<3`）并更新 `uv.lock`，`tests/optional_deps.py` 增加 `mcp_only`/`redis_only`。
- `src/cloud_robotics_sim/__init__.py` 核心导出不再吞 `ImportError`；可选 patent 组仍保留并记录 `_PATENTS_IMPORT_ERROR`。
- `scene_language` 根包只导出元数据并给未集成封装名抛带说明的 `NotImplementedError`，README 收敛到真实脚本和边界；测试不跳过项目内模块缺失，并加入插件测试白名单。`art_scenes` README 改为 `plugins.scenes.art_scenes` 并注明从仓库根运行。
- 新增纯 stdlib `tools/check_doc_imports.py` 和测试，CI `lint` job 接入。扫描 `README.md`、`docs/**/*.md`、`plugins/**/README.md` 后为 **102 个文件、0 个忽略文件、0 违规**。对错误包前缀、错误导出和 `EventBus`/`ReplayEngine`/`AgentRuntime` 等不存在的文档接口做了实际修正，未靠文件豁免清零。
- 文档工具验证：`tools/check_doc_imports.py` 与结构/测试通过；`mcp==2.3.0` 临时覆盖环境下真实 MCP server 的 `list_tools()` 与全部 7 个工具的 `call_tool()` 本地往返测试通过。Sphinx HTML 构建成功，51 条 warning 均来自原有 toctree/既有链接位置，本计划页和重写后的 `runtime.md` 无新增 warning。
- 全量结果：PR-1 直接相关的 `tests/docs/test_readme_pr1.py`、`tests/tools/test_check_doc_imports.py`、`tests/runtime/test_agent_hub.py` 与相关核心/技能/插件 CLI 测试全部通过；默认环境下仅 `redis`、`mcp` 可选依赖测试按 marker 跳过，`mcp==2.3.0` 下真实往返通过。全量 `pytest tests/ -m "not slow"` 有 **7 个失败**，全部在 `tests/tools/test_build_efe_registry.py` 的 `KeyError: '_inventory'`（已提交的 `data/efe/suites/freefall.yaml` 缺少 `data/efe/tasks/freefall.json`）；用纯 HEAD 数据与工具做独立基线复现了相同 7 个失败，其余测试无新增失败，E: 资产或可选依赖缺失项按测试自身规则跳过。25 个插件白名单目录逐目录独立进程运行，**24 个目录 exit 0**；唯一失败为 `plugins/solvers/sparse_mpm/tests_grad` 中 `svd_materials` 与 `muscle` 两个 AGENTS.md 已注明的本机有限差分已知失败。

### 10.5 PR-2 实施记录（2026-12-19）

已在工作区实现（验证结论见下；Docker 与 K8s 真机工具在本机不可用，未伪造实测）：

- **可靠队列与制品**：新增 `runtime/artifacts.py`（`ArtifactStore` Protocol、`LocalDirArtifactStore` 原子不可变写/路径与 sha256 校验、`S3ArtifactStore` 条件 PUT 防覆盖/流式下载/presign 与异常脱敏、`artifact_store_from_env`）。`queue_worker.py` 增加 handler 注册表与 `TaskContext`/`RetryableTaskError`、`TaskSpec` 可选幂等/制品/能力/超时字段；真实 Redis 默认 Lua claim/renew/ack/requeue/reap，原生毫秒 lease TTL + attempt token + inflight 锁 + watchdog 续租、合作取消超时、永久/重试错误分流、DLQ、TTL 幂等完成缓存、`sim-results` LTRIM 与结果 <16 KB 信封。K8s 未显式配置存储时拒绝落到 pod 私有 `emptyDir`。
- **生产对象存储**：仓库原无 COS SDK，新增可选 `s3` extra（`boto3>=1.34,<2`，已运行 `uv lock`），同时服务 S3、MinIO 与腾讯 COS 的 S3 endpoint；K8s ConfigMap 默认 S3 并带占位桶名防误用，worker manifests 通过 `envFrom` 支持可选 `artifact-s3-credentials` Secret。凭证只走环境/标准链，不入配置明文。
- **提交脚本与 K8s**：`k8s_submit_task.py` 支持 `--idempotency-key` 与可重复 `--artifact key=sha256:<hex>`（严格 hex 校验）；KEDA 改为 ready 与 processing 两条原生 Redis list trigger（HPA 多指标取最大值），worker manifests 清除 `TAICHI_ARCH`、加 `terminationGracePeriodSeconds: 90` 与 cache/records 容量上限；NetworkPolicy 放行 KEDA namespace、DNS UDP/TCP 53，并给 worker/producer/world-llm 分层 Egress（无 0.0.0.0/0，外部经固定角色网关，不依赖原生 FQDN）。
- **Docker**：Python 由固定 `uv 0.11.26` 的 managed Python 提供（默认 3.12，解决 Ubuntu 22.04 apt 无 python3.12 与 CUDA base 兼容）；`uv sync --frozen` 排除 torch 本体后按锁文件基础版本用一次 `uv pip install --torch-backend` 安装 CPU/cu128 wheel（不再 `install_torch.py` overlay），随后 `uv pip check` 与 `tools/docker_smoke.py`。提供 `worker-cpu`/`worker-gpu`/`world-build`/`world-fit`/`edge`/`worker-musa` 六类 target；`CHINA_MIRROR=aliyun` 的 cu128 未给自定义 PEP503 索引时明确失败，避免 CPU wheel 冒充 GPU。默认非 editable，`tools/docker_entrypoint.sh` 只在未显式设置时注入 target 的 `GENESIS_BACKEND`。Compose 开发设置 editable 且只挂载子目录，不再把容器 `/workspace/.venv` 隐藏。`install_torch.py` 默认 CUDA tag 同步为 `cu128`。
- 文档：`docs/guides/kubernetes.md` 与 `docs/guides/docker.md` 已按上述真实行为重写（含 at-least-once 外部副作用幂等说明）；K8s 测试覆盖 manifest/NetworkPolicy/KEDA 契约和提交 CLI。
- 验证结果：
  - PR-2 全部新增/相关测试与整个 `tests/runtime` 目录通过（`-m "not slow"`；默认仅可选 `redis`/`mcp`/`fakeredis+lupa` 测试按 marker 跳过）。临时 `fakeredis+lupa` 下同一批生产 Lua 脚本真实执行 7 项全过（验证中修掉了子秒 `EX 0` 与非标准 `redis.sha1hex` 两处只在真实 Lua 才暴露的问题）；真实 `boto3` 客户端 `generate_presigned_url` 测试通过。
  - 按“当前已跟踪 Python 文件 + PR-2 新增文件”的入库文件集运行 ruff（411 文件）、black（411 文件）与 mypy（187 源文件）均退出码 0；`tools/check_doc_imports.py` 为 102 文件、0 忽略、0 违规；`uv lock --check` 与 `git diff --check` 通过；Dockerfile 所有 `RUN` 块 `bash -n` 与 `uv sync --dry-run` 参数组合通过。Sphinx HTML 构建成功（50 条 warning 均为原有 toctree/旧链接位置，新改指南无新增 warning）。
  - **未执行项**：本机无 `docker`、`kubectl`、`kustomize`，所以未做真实 Docker build（含干净镜像内 `uv pip check`）、真 K8s/KEDA e2e；本机现有 `.venv` 直接 `uv pip check` 还会报环境原有的 `pymeshlab` 缺 `msvc-runtime`（不在 PR-2 变更内）。工作区在 PR-2 期间另有外部并行进程写入未跟踪 `src/cloud_robotics_sim/world_authoring/`，当前它的 ruff/black/mypy 有自身报错；本机不带排除的全量四门会被该外部目录卡住，未修改或掩盖。

### 10.6 PR-3 实施记录（2026-12-19）

已实现并随 PR-3 提交推送（本节随 PR-3 一并入库）。纯 CPU、零 Genesis。§10.5 末条提到的“外部并行进程写入未跟踪 `src/cloud_robotics_sim/world_authoring/`、有自身报错”即本 PR 当时的半成品，现已通过全部四门。提交前另经一轮独立只读代码审查，审查发现的 3 项问题已在本 PR 内修掉（见下方验证结果前的“审查修正”条）。

- **包结构**：新增 `src/cloud_robotics_sim/world_authoring/{__init__,errors,expr,transforms,schema,ast,geometry}.py`（7 个文件、3289 行）与 `tests/world_authoring/`（8 个文件、2741 行；`programs.py` 为 JSON 字典形态的柜体/抽屉样例程序与参数来源助手）。§4.1 布局与 §4.2 的 `ConvexPart`、`Transform`、维度检查条目已按实现对齐。
- **表达式（`expr.py`）**：`Expr` 是以规范化源码为值的 `str` 子类，相等、哈希与 JSON 序列化都是规范化文本；裸 `int`/`float` 可作常量表达式（严格类型，直接构造与 pydantic 校验均拒绝 `bool`/NaN/Inf）。源码经 `ast.parse` 成 Python AST 后按白名单校验并递归求值，只开放 `ParamRef`、有限常量、`+ - * /`、一元 `±`、`min/max/clamp/abs/sin/cos`，全包无 `eval`/`exec`/`compile`/`__import__`（卫生测试静态守卫）。上限为源码 4096 字符、树深 32、节点 256、中间值绝对值 ≤ 1e9；除零、NaN/Inf、超界、未知参数分别报 `ExprEvalError`/`UnknownParameterError`。规范化渲染只保留必要括号，400 棵随机树“渲染→再解析”逐节点一致且为不动点。参数值可写成其他参数的表达式（派生参数，如 `door_w = cab_w - 2 * gap`），共享参数即由此表达。编译结果按规范化文本 `lru_cache`；过程中修掉一个真实缺陷——`True` 与 `1.0` 相等且同哈希，以原值为键的缓存会让 `Expr(True)` 拿到数字而绕过布尔检查，现改为先转文本再入缓存，并有回归测试。
- **参数来源（`schema.py`）**：`ParamValue{value, unit, source, bounds, prior_sigma, provenance_ref}`；`measured`/`fitted`/`catalog` 必须内嵌对应 receipt（`MeasurementReceipt`/`FitReceipt`/`CatalogRef`，按 `kind` 判别），`assumed` 不得携带。schema 强制 `measured`/`fitted` 的 `value` 为可求值常量且分别等于 receipt 的 `measured_value`/`accepted_value`（容差 `rel_tol=1e-9, abs_tol=1e-12`）；内嵌 receipt 是自包含 JSON，schema 只保证结构与数值一致性，**不单独承担防伪来源**——禁止 LLM patch 自签 `source='measured'`/自带 receipt 由 WS3 typed patch schema（不开放 `source`/`provenance_ref`）+ 可信 receipt store 按 `receipt_id` 查真落实（见 §4.2 与 WS3 `SetParam` 条目，G3“伪 measured”对抗测试覆盖）。`resolve_parameters` 用显式栈按依赖顺序求解，检测引用环、未知参数、派生表达式单位不符与越界。单位元数据 `UnitOf` 挂在**字段级**：pydantic 会丢弃元素级元数据，`Annotated[Expr, Unit] | None` 也会丢，故可选表达式字段用 `None` 在 `Annotated` 内部的 `OptionalVec3Meters`/`OptionalUnitless`，并由结构性测试遍历全部模型确保每个表达式字段都声明了单位。
- **坐标与相机（`transforms.py`、`CameraCalibration`）**：统一 `a_from_b` 命名、四元数 `(w, x, y, z)`；矩阵乘、求逆与四元数互转都是显式定序的逐元素算术（不调 BLAS），保证跨平台内容哈希稳定；`invert_transform` 互逆测试、`rpy_to_matrix`（URDF 约定）与 `axis_angle_to_matrix`。`CameraCalibration(width, height, K, world_from_cam)` 提供 `cam_from_world`、`project_points`、`unproject_pixels`（像素 `(u, v)` 对应 `z_cam > 0`），带投影/反投影互逆测试，投影与反投影均拒绝非有限输入坐标与非法深度。
- **AST（`ast.py`）**：契约模型基类 `ContractModel`（pydantic v2：`extra="forbid"`、frozen、默认值也校验），几何 `Geometry` 为按 `kind` 判别的递归联合。与计划的两处取舍：① `Translate/Rotate/Scale` 合为一个 TRS `Transform` 节点（仅正 uniform scale），绕枢轴旋转需三层嵌套，已用反例测试钉住“两层嵌套不是绕枢轴旋转”；② `ConvexPart(mesh_ref)` 不带 `frame` 字段、由外层 `Transform` 摆放，几何节点因此只有一种放置方式。`ProgramAST(schema_version=1, params, parts, joints)` 构造即校验：`part_id`/`joint_id` 唯一、单根运动树（无环、每 child 唯一父节点、无孤立 part）、表达式单位、解析后数值（尺寸为正、多边形严格凸且逆时针、`lower <= upper`、`q0` 在限位内、可动关节轴为单位向量）；fixed 关节不得声明限位/`q0`/`effort`/`velocity`/`axis`。
- **几何（`geometry.py`）**：AST → 确定性三角网格（显式定序逐元素算术、外法向逆时针绕序）；`Mesh.content_hash` 为顶点/面片的小端 sha256，另有 `same_as`/`bounds`/`volume`/`transformed`；`build_part_geometry` 经 `mesh_resolver` 回调按内容哈希取凸包网格，包内不解析任何路径；`forward_kinematics` 为纯 numpy 参考 FK（返回 `root_from_part`），供 WS4 L1 Sobol sweep 复用。
- **审查修正（提交前完成）**：独立代码审查发现并已在本 PR 修复三处问题：① `canonical_source` 直接接收 `float('nan')/float('inf')` 时 `repr` 会变成 `'nan'/'inf'` 参数名节点（pydantic 路径有 `allow_inf_nan=False` 未暴露），现先查 `math.isfinite` 抛 `ExprLimitError`，补直接构造与 `canonical_source` 回归测试；② `CameraCalibration.unproject_pixels` 原先只查 `depth` 有限性、不查像素 `uv`，现拒绝非有限 `pixels` 抛 `CameraGeometryError`；③ provenance 原先只校验 receipt 类型，伪造 receipt 或 `value != accepted_value` 也能过 schema，现补 `MeasurementReceipt.measured_value` 字段，强制 `measured`/`fitted` 的 `value` 为可求值常量并与 receipt 记录值一致，同时把 schema docstring、§4.2 与 WS3 `SetParam` 的来源防伪边界改为真实可兑现的分工（patch schema 禁带 `source`/`provenance_ref` + 可信 receipt store，随 WS3 落地并纳入 G3 验收）。
- 验证结果：
  - `tests/world_authoring` **397 个测试全过**（expr 152 / ast 91 / schema 88 / geometry 29 / transforms 22 / hygiene 15），含 52 个越界/防逃逸源码用例（属性访问、`__import__`、`eval`、下标、`**`、`9**9**9`、walrus 等）。行覆盖率经 stdlib `trace` 官方汇总口径复核为 **1676/1676 = 100%**（含本次审查修正新增分支）。
  - 四门：`ruff check src/ tests/` 全过；`black --check src/ tests/` 431 个文件无需改动；`mypy src/cloud_robotics_sim` 200 个源文件无问题；`tools/check_doc_imports.py` 102 文件、0 违规。
  - 全量回归（`pytest tests/ -q`，Windows 本机、E: 盘未挂载，审查修正前运行）：**2250 通过 / 8 失败 / 129 跳过**，共 2387（pytest 汇总行因退出期日志写入已关闭的流而丢失，数字取自进度标记）。失败集与 PR-3 之前的基线（1829 / 8 / 128）**逐项相同**：7 个 `tests/tools/test_build_efe_registry.py` 的 `KeyError: '_inventory'`（§10.4 已记录的 `freefall.json` 缺失），以及 `tests/robotwin/test_genesis_aloha_demo.py::TestGenesisRealIntegration::test_full_pipeline`（`slow`；Genesis 1.6.0 的 `path_planning.get_exclude_geom_pairs` 在 `scene_contact_info=None` 时下标报错，不在 `-m "not slow"` 基线内）。审查修正仅改 `world_authoring` 内部与其测试（无包外代码导入 `world_authoring`），修正后 397 项本包测试与四门全部重跑通过，未再重跑全量 2387 项。首轮全量复跑曾在 `tests/patents/test_edison_lamp.py::test_edison_lamp_render` 遭本机 pyglet `CreateWindowExW 0xc000001d` 原生崩溃（AGENTS.md 已记录的已知问题，崩溃点早于任何 `world_authoring` 导入），不并行跑其他任务重跑后全程无崩溃。插件白名单目录未重跑：PR-3 不新增插件目录、不改动任何已跟踪插件文件，结果沿用 §10.4 与 PR-3 之前的复跑（24/25，`sparse_mpm/tests_grad` 为已知有限差分失败）。
  - **本机限制**：`pytest-cov` 在本机启动 tracer 即崩溃（退出码 127），覆盖率改用 stdlib `sys.settrace` 驱动器测得，CI 的 `--cov-fail-under=70` 需在 CI 上确认（本机无 `gh`）。`import cloud_robotics_sim` 约 9 秒，成本来自父包急切导入 core（加载 genesis/torch）；契约模块本身只依赖 NumPy/pydantic/stdlib，卫生测试在子进程里断言导入 `world_authoring` 不新增任何重型模块。
- **未做与遗留**：`Budget`/`SceneInstance`/`VerificationReport` 契约随 WS2/WS3/WS4 落地、不预猜字段；builder 代码渲染（WS6）、C12 环境栅格助手（Phase 2）与相机畸变未做。PR-3 之外仍未解决：6 个未跟踪的 `src/cloud_robotics_sim/core/{asset_annotation,eval_protocol,metric_gen,reasoning_task,task_mutation,validity}.py` 与 `plugins/agents/robowits_gen/` 被已跟踪的 6 个 `tests/core/test_*.py`、`tools/compile_reasoning_tasks.py` 和 `scripts/plugin_test_dirs.txt` 引用，干净检出时 CI 会失败；ALOHA 的 slow 用例失败见上条，未在本 PR 内处理。

### 10.7 PR-4 实施与验证记录（2026-12-19）

已在工作区实现、**尚未提交 git commit**。实现由并行 agent 编写；其全量回归于 20:25:04 结束后，后续三项收尾（受影响目录与插件目录重跑、四模块 settrace 覆盖率、本节记录）与一次独立代码审查由收尾 agent 接手完成，并在重跑中修掉 1 处补丁引入的真实回归缺陷。全程同一台 Windows 本机、E: 资产盘未挂载、严格串行（同一时刻最多一个 pytest 进程）。

- **实施内容（对齐 §10.3 第 4 条 PR-4 切分，并超前覆盖部分 C7）**：
  - 新增 `src/cloud_robotics_sim/world_authoring/` 四个模块并在包 `__init__.py` 导出：
    - `collision.py`：`check_mesh`（边闭合 2-manifold、非流形边、绕序一致、退化面、正体积）、`weld_seams`（仅容差内接缝）、`check_convex`（顶点-面半空间容差）、SAT `convex_intersection`（两面法向 + 两边方向叉积全候选轴，精确最小平移距离而非重叠区间长，非估计值）、精确点到凸体距离 `distance_to_convex`；CoACD 适配 `decompose_convex`（`CoacdOptions` 显式 seed/顶点数/凸包数/面数上限与 `record()` 入 manifest；非闭合流形输入直接 `MeshIntegrityError` 拒跑防 CoACD remesh 卡死；超 `max_faces` 走体素顶点聚类简化并记录 `Decimation` 体积/bbox 比；默认经 `isolation.run_isolated` 子进程墙钟超时 120 s 强杀；逐块复检凸性、剔除零体积块并记录丢弃数）；容器开口几何预检 `check_opening`（开口短边比例球半径、腔内采样占用 ≤2%、路径凸距离净空）+ `OpeningDropTest` Protocol + `allow_containable`（几何预检与物理落球结果缺一或过一则拒写 `containable`）。
    - `physics_props.py`：闭合实体精确积分 `solid_integrals`；`combined_mass_properties` 对无体积重叠凸体精确累加、对有 SAT 重叠的凸体走体素并集积分（重叠体积只计一次，记录 `method="voxel_union"`、`resolution`、`voxel_pitch_m` 与重叠对；非凸重叠未分解时走精确累加并在 `notes` 显式标 `overlap="unchecked"` 与非凸块名）；可选 `manifold3d` 精确 CSG 并集与 `cross_check_with_manifold`；`check_inertia` 查对称正定与主惯量三角不等式（薄板边界含容差）；平行移轴 `about()`；`Density`/`DensitySource`（`density_prior`/`measured`/`catalog`/`assumed`）与材料表/可选 `lookup` 回退（未知材料标 `assumed` 不伪装成手册值）。
    - `urdf_io.py`：`safe_relative_path` / `resolve_in_package`（拒绝对路径、`..`、反斜杠、盘符与逃逸出包的符号链接）；确定性 OBJ 读写（round-trip 顶点一致）；`export_urdf`（AST → 每凸碰撞块一个 `<collision>` mesh、按内容哈希复用文件、`<origin>` COM + 完整非对角惯量、关节显式有界非零 `effort`/`velocity`/默认 `damping`、按关节类别预算与被驱动件质量/力臂推导 `actuator_limits`）；`read_urdf` 静态门（XML 合法性、名称与唯一性、link/joint 引用完整、单根无环树、`lower<=upper`、单位轴、`check_actuator_limits` 非零正有限且不超类别天花板、惯量正定且满足三角不等式、mimic 驱动存在/非 fixed/无环）；`to_program` 将 URDF 重建为 `ProgramAST`（primitive 原语 + `ConvexPart` loader，校验碰撞凸性，mimic 明确报错不静默丢约束）。
    - `isolation.py`：`run_isolated` 用自包含 worker 脚本在子进程执行，数据走 `job_dir` 文件交换，墙钟超时抛 `IsolationTimeoutError`、非零退出/启动失败抛 `IsolationError`（带 stderr 尾部诊断），包内本身不加载 Genesis。
  - **C4 `object_library.py`**：保留 `instance_indices()` 的 GLB 旧语义，新增 `urdf_instance_indices()` / `available_instance_indices()`；`instance_count()` 返回两种布局可加载实例总数；`_get_urdf_instance` 按数字子目录名而非位置匹配 `index`（非数字子目录告警并跳过，与许可证审计口径一致）；`spawn_in_scene` 支持 `quat`、显式 `fixed`、非均匀 `scale` 抛 `ValueError`（`gs.morphs.URDF` 只收 uniform scale）、默认保持原 `normalize_scale` 缩小逻辑但 `metadata.keep_scale` 可跳过（与 §10.3 C4 修正口径一致）。自有 `tools/build_p1_assets.py:write_urdf_class` 实例目录由硬编码 `"900001"` 改为 `<class>/0/`（纯数字、零起始，与库按数值索引一致）。
  - **C5 `smoke_imported_objects.py` 与 `expand_object_library.py`**：遍历 `available_instance_indices()`；类无实例抛 `SmokeError`、单实例 spawn 失败记为该实例 `ok=False` 而不中断或漏出分母、以 `n_tested == n_found` 与全 `ok` 决定退出码（绝不零测试报 SUCCESS）；URDF 默认固定基座生成并检查基座位置漂移 ≤ `BASE_DRIFT_TOLERANCE`（5 mm）且 `qpos`/基座位置全有限，`--urdf-free-base` 才按静置高度区间检查。`expand_object_library.parse_smoke_output` 正则重写以兼容 `z=...` 与 `fixed base drift=...` 两种行格式并解析 `limit`。
  - **C7（导出侧部分）**：`plugins/predictors/articulation_gen/core/export_urdf.py` 新增 `export_package`（每 link 凸碰撞 OBJ mesh、由 `solid_mass_properties` 算的真实质量/COM/完整惯量、按 `joint_classes` 类别有界非零 `effort`/`velocity`/`damping`、平面薄片部件给显式 `FLAT_THICKNESS=0.01` 厚度并记入 `flat_parts`、可选 `<mimic>`，**写盘前先过核心 `read_urdf`**，不过则不落盘）；旧 `result_to_urdf` 原样保留；`articulation_gen` 包导出同步更新，`README.md` 与 `docs/troubleshooting.md` 已补 CoACD 非流形 remesh 风险与 `decompose_convex` 子进程超时说明。
  - 其他契约/测试基础设施：`tests/optional_deps.py` 新增 `HAS_COACD`/`coacd_only` 与 `manifold_only` 别名（对齐 §4.1）；`ast.py` fixed 关节默认轴改为按数值比较（`(0,0,1)` 与 `(0.0,0.0,1.0)` 等价）；`test_hygiene.py` 按 §4.1 第 213 行规则精确化为“重库禁止模块顶层 import、允许函数内惰性 import；网络/进程 import 全模块禁用”，并单列 `PROCESS_MODULES=["isolation"]` 仅放行 `subprocess`，动态代码函数禁令不变。
- **验证结果**：
  - **全量回归（回归窗口内仍有后续补丁，非最终代码快照）**：`/tmp/pr4_full.log`（20:07:47–20:25:04）按进度字符精确计数为 **2703 项 = 2564 通过 / 131 跳过 / 8 失败**（本机 pytest 汇总计数行同样在 Genesis 退出向已关闭日志流输出时被吞）；`short test summary` 的 8 个失败与 PR-3 基线逐项相同（7 个 `test_build_efe_registry.py` 的 `freefall.json` 缺失 `KeyError: '_inventory'` + 1 个 ALOHA `test_full_pipeline` slow 用例）。**但该回归 20:07:47 启动后，20:12–20:14 写入了 `expand_object_library.py`/`smoke_imported_objects.py`/`build_p1_assets.py` 及其测试（补丁一），20:19:24 写入了 `articulation_gen/core/export_urdf.py`（补丁二），故不能单独拿全量回归证明最终代码通过**，遂做下面的定向重跑与插件目录重跑。
  - **受影响目录定向重跑与缺陷修复**（严格串行独立 pytest 进程，`-p no:cacheprovider`）：
    - 首轮定向重跑抓到补丁一引入的真实失败：`tests/scripts/test_smoke_imported_objects.py::test_urdf_instances_are_pinned_and_stay_put`（22 项中 21 过 1 失败）——`_report` 用 `:.2f` 打印 `limit`，把真实 5 mm 门限 `0.005` 四舍五入显示成 `0.01`，既与同行 `drift` 判据不符，也使测试内打印串断言（`limit 0.01`）与解析结果断言（`limit == 0.005`）自相矛盾。
    - 收尾修复：`_report` 的 `limit` 改为 `.4f`（输出 `0.0050`，与同行 `drift` 小数位一致；`nan` 仍输出 `nan`），同步更新两个测试文件的字符串断言与 `expand_object_library.py` 注释样例；修复后重跑 `pytest tests/scripts` **22/22 全部通过（exit 0）**（`test_expand_object_library.py` 8 项 + `test_smoke_imported_objects.py` 14 项）。
    - 其余定向组（均在最终代码上完成）：`test_build_p1/p2/p3_assets.py` 16/16 通过；`test_object_library.py` 28 通过 / 1 跳过（`real assets not present`，E: 盘资产未挂载）；`test_import_generated_objects.py` 10 通过 / 1 跳过（同因）；`tests/world_authoring` **672 项 = 670 通过 / 2 跳过 / 0 失败**（2 跳过均为 `test_physics_props.py` 的 `manifold3d` fracture extra 未安装标记跳过；PR-3 原 397 项与 PR-4 新增用例一起全过，PR-3 契约无回归）。
  - **插件白名单（最终代码上全量重跑）**：`scripts/plugin_test_dirs.txt` 全部 **25 个目录**逐个独立子进程跑 `-m "not slow"`（单目录 600 s 超时，`PYGLET_SHADOW_WINDOW=0`、`CRS_ROBOT_DESC_AUTO_DOWNLOAD=0`、`CRS_ROBOTWIN_AUTO_DOWNLOAD=0`），结果 **24/25 目录 exit 0**：唯一失败目录为 `plugins/solvers/sparse_mpm/tests_grad` 的 `test_gradients_match_finite_differences_svd_materials` 与 `..._muscle`（4 项中 2 过 2 失败），即 `AGENTS.md` 已注明的本机有限差分已知失败，与 PR-1/PR-3 的 24/25 基线一致；其中 `plugins/predictors/articulation_gen/tests` **34/34 全过**（含 `test_exported_package_loads_in_genesis` 对补丁二的 Genesis 1.6.0 实测加载、mesh geom 与 effort 上限核对），全程未发生 pyglet `CreateWindowExW` 原生崩溃。
  - **四个新模块行覆盖率（stdlib `settrace` 实测 + `trace` 官方分母交叉核对）**：本机 `pytest-cov` 启动 tracer 即崩，使用 `/tmp/crs_cover_driver.py`（`sys.settrace`）在 `tests/world_authoring` 全目录上运行（670 通过 / 2 跳过，exit 0），并用 stdlib `trace` 官方汇总口径核对可执行行分母（驱动 `co_lines()` 多带入 4 个第 0 行伪行已剔除，两套分子 `covered` 一致）：

    | 模块 | 覆盖/可执行行 | 行覆盖率 | 未覆盖构成（已逐行查看源码核对） |
    |---|---|---|---|
    | `collision.py` | 622 / 648 | 95.99% | 防御性异常分支（CoACD 空/退化/非凸返回、`IsolationError` 包装、减面重试失败日志）、空边退化回退与缺 scipy 分支；含 3 行已标 `# pragma: no cover` 的行（本驱动不排除 pragma，CI pytest-cov 会剔除） |
    | `physics_props.py` | 360 / 399 | 90.23% | 39 行未覆盖中 **33 行是 `manifold3d` 布尔并集与交叉核对实现**（L685–764，对应本机缺 `manifold3d` 而跳过的 2 个可选测试），其余 6 行为零散输入防御分支 |
    | `urdf_io.py` | 674 / 686 | 98.25% | 12 行均为 `read_urdf`/`_shape`/`_joint_text` 的个别畸形 XML 输入错误分支（缺 `<geometry>`、缺 `<inertia>`、圆柱非正尺寸、非法 joint 名/缺 parent-child、树环分支等） |
    | `isolation.py` | 53 / 55 | 96.36% | 仅 L101–102 子进程启动 `OSError` 包装分支；超时强杀与非零退出包装分支均已覆盖 |
    | **合计** | **1709 / 1788** | **95.58%** | 远高于 CI `--cov-fail-under=70`；装上 `manifold3d` 并排除 pragma 行后还会更高 |

  - **四门与文档检查（收尾修复后实测）**：`ruff check src/ tests/` 全过；`black --check src/ tests/` **440** 个文件无需改动；`mypy src/cloud_robotics_sim` **204** 个源文件无问题；`tools/check_doc_imports.py` 102 文件、0 忽略、0 违规（本节写入后复跑确认仍为 0 违规）。测试运行未在仓库内遗留新的临时产物（日志与覆盖率 JSON 均在系统临时目录）。
- **PR-4 完成情况判定（独立代码审查结论）**：
  - **按 §10.3 第 4 条的 PR-4 切分定义：已完成，测试与四门全绿**（四模块 + C4 + C5 + 回归测试齐，且超前交付了 C7 的 `export_package` 导出路径）。但 **Phase 1 / WS4 整体 G1 目标未完成**，不能把 PR-4 等同为 G1 达成。分 C 项：C4 完成；C5 完成（含本次 `limit` 格式修复）；C6 完成其兼容布局部分（纯数字实例目录、`<id>/0/` 导出、非数字目录告警口径一致，长期 canonical `AssetRegistry` 归 PR-5）；C7 **部分完成**（碰撞/质量/惯量/effort 的 URDF 交付与 Genesis 加载验证已做；C7 要求的穿透检查由 AABB 升级为凸包交集检查与驱动力矩检查属 `GenesisVerifier` v2，按计划归 PR-5）；C8 **未动**（`verify.py` 未改，精确 dof 映射按 §10.3 归 PR-5）。
  - **已知限制与后续项（须在进入 G1 验收前或 PR-5 中处理，不静默带过）**：
    1. `export_package` 每 link 只取**一个**点集凸包（`_part_solid` → `convex_hull_of_points`），未调用 `decompose_convex` 多凸包分解或 `check_opening`；对带内腔的凹形 base（如柜体外壳）单凸包可能把内腔封实。现有 Genesis 测试只验证静态加载、geom 为 MESH、effort 上限和 20 步静置，**未做开门扫掠**（核心 `urdf_io.export_urdf` 本身支持每 link 多凸包）。建议 PR-5 给 `export_package` 接多凸包分解与开口预检，并补“门在 Genesis 中开合不撞 base”的断言。
    2. 容器物理落球执行器（`OpeningDropTest` 的 Genesis 实现）未写：当前交付的是 Protocol 接口 + 几何预检 + `allow_containable` 双门（缺物理结果必拒 `containable`），Genesis 落球归入 PR-5 L2。
    3. 完整 L0 包级门未单点收拢：`read_urdf` 只做 XML/模型拓扑与数值静态校验，不含 mesh 文件凸性/闭合、manifest sha256、许可证字段与预算上限；`to_program` 对 collision mesh 只调 `check_convex` 未调 `check_mesh` 闭合检查；`export_urdf` 信任传入 `part.collision` 已为凸体。需随 `verification.py` 在 PR-5 补齐统一 L0。
    4. WS4 其余全量条目未在 PR-4 落地：碰撞/自碰撞矩阵与邻接豁免写入 `articulation.json`（§4/WS4 规定 revolute/prismatic 邻接默认保留碰撞与“柜门反向穿柜必被抓”反例）、`limit_source` 三来源（`collision_clearance`/`prior`/`measured`）与 `joint_spec` 字段扩展、水平铰链初估与轴优化、`physics.json` 的 link 摩擦/`robomat` 映射与材料映射版本（当前 `Density.record()` 字段为 `value_kg_m3`/`source`/`material`，体素 `notes` 有 `resolution`/`voxel_pitch_m` 未单列误差带字段）、非凸重叠未分解时的精确布尔兜底、L1 Sobol sweep（含 `qd_rbd` 交叉核对与 >63 关节策略）、L2 drop/incline/shake profile 与 `GenesisVerifier` v2 力矩/卡死检查及子进程 chunk 封装、`AssetBundle`/`physics.json`/`articulation.json` 完整打包与 `candidate`/`admitted`/`review_required`/`rejected` 状态机报告、NeoWorld-10K 拉取/许可证 manifest 与 `ArticulatedAssetRegistry`。
    5. 小瑕疵（非阻塞，记录备修）：`to_program` 对 URDF 未给惯量的 link 不填 `masses`；对有惯量 link 构造 `MassProperties` 时 URDF 不含体积故填 `volume=math.nan`（`MassProperties.__post_init__` 只校验 mass 与 inertia 不拦 volume），若直接对该 `MassProperties` 调 `.record()` 会把 `NaN` 带进 JSON（非标准 JSON）。建议后续将 `MassProperties.volume` 改为 `float | None` 或在 `record()` 省略未知 volume。
- **提交隔离与干净检出风险（重要，提交 PR-4 前必读）**：
  - PR-4 工作区文件（可显式暂存范围）：`src/cloud_robotics_sim/world_authoring/` 下新增四模块与改动的 `__init__.py`、`ast.py`；`tests/world_authoring/` 下新增 `meshes.py` 与四个新测试文件及改动的 `test_ast.py`、`test_hygiene.py`；`src/cloud_robotics_sim/robotwin/object_library.py` 与 `tests/robotwin/test_object_library.py`；`scripts/expand_object_library.py`、`scripts/smoke_imported_objects.py`；`tools/build_p1_assets.py`、`tests/tools/test_build_p1_assets.py`；`tests/scripts/test_expand_object_library.py` 与新增 `tests/scripts/test_smoke_imported_objects.py`；`plugins/predictors/articulation_gen/`（`README.md`、`__init__.py`、`core/__init__.py`、`core/export_urdf.py`、`tests/test_articulation_gen.py`、`tests/test_genesis_verification.py`）；`tests/optional_deps.py`、`docs/troubleshooting.md`，以及 `docs/architecture/world-authoring-edge-cloud-plan.md`（见下条同文件共享提示）。
  - **不要 `git add .` 混入的非 PR-4 改动**：
    - 3 个仅被顺手 black 换行格式化、无行为变化的无关脚本：`scripts/check_and_fix_ci.py`、`scripts/run_improvement_loop_stub.py`、`scripts/test_env_create.py`（建议 `git checkout --` 还原或单独成 commit，不混进 PR-4）；
    - 其他并行工作文件：`docs/efe/environments.md`、`data/efe/compile/*.checks.json`、`docs/guides/genesis-scene-rules.md`、6 个未跟踪 `src/cloud_robotics_sim/core/{asset_annotation,eval_protocol,metric_gen,reasoning_task,task_mutation,validity}.py`、未跟踪的 `plugins/agents/robowits_gen/`；
    - **同文件共享提示**：`docs/architecture/world-authoring-edge-cloud-plan.md` 里除了 §10.7 与 PR-4 的 §4.1 布局/状态行更新，还含用户单独要求写入但尚未提交的“twin 后端 torch vs Quadrants 同口径实测择优”段落（§4 Quadrants 纪律、§4.1 `twin.py` 注释、WS2 第 2 项、G2 门禁、K8s `world-fit-gpu` 表、Phase 2/G2 行等）。提交计划文档即会一并带入该改动，如需分开发版须先说明归属。
  - **干净检出 CI 仍会红的外部遗留（本次复核确认仍在，非 PR-4 引入）**：`HEAD` 中已跟踪的 `tests/core/` 多个测试文件（`test_asset_annotation.py`、`test_eval_protocol.py`、`test_metric_gen.py`、`test_reasoning_task.py`、`test_task_mutation.py`、`test_validity.py` 等）与 `tools/compile_reasoning_tasks.py` 引用了上述未跟踪的 6 个 `core/*.py`；且 `HEAD` 中已提交的 `scripts/plugin_test_dirs.txt:35` 引用了未跟踪的 `plugins/agents/robowits_gen/tests`（本机因目录存在于工作区而 15/15 通过，干净检出无此目录会使 `plugin-tests` CI job 直接失败）。PR-4 单独推送前，需与对应并行工作的所有者确认把这部分代码一并入库或从已跟踪引用中撤出，否则 CI 在干净 checkout 下无法全绿。ALOHA slow 失败与 7 个 `freefall.json` 基线失败同前，未在 PR-4 内处理。
