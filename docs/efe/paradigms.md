# 迁移范式

EFE 的 31 个已编译套件不是 31 套互不相干的移植脚本，而是同一套“事实源 → 世界包 → 判据 → schema v1 配置 → 门禁”流水线在不同上游栈上的实例化。本文把实际代码里反复出现的做法归纳成四组范式：世界怎么来、判据怎么判、机器人怎么接、测试怎么分层。各套件在这四组范式上的取值台账见 `data/efe/census.json`（`tools/efe_census.py --check` 对账）。

## 1. 世界构造

世界包的统一契约是：`assets/<suite>/worlds/<task>.xml` 是 Genesis 可直接加载的 MJCF；`<task>.qpos.npy` / `<task>.qvel.npy` 是冻结初态（没有自由体或静态场景可以缺省）；`<task>.meta.json` 记录 DOF 名表、状态哈希、机器人/物体表、判据所需常量。运行时只读这三类产物，不导入上游包。

| 范式 | 适用条件 | 代表套件 | 关键产物 | 主要风险 |
|---|---|---|---|---|
| A. 冻结模型直取 | 上游本身就是可独立加载的 MJCF，冻结实例只改模型数组/初态 | ABC Sim、DexJoCo、RoboARC、RoboCasa 系 | 原 XML + `model__*` 覆盖 + qpos/qvel | 覆盖顺序、mesh 路径、执行器参数 |
| B. 上游栈转储 | 场景必须由上游 Python 栈组合，无法只靠静态 MJCF 还原 | AutoBio、BiGym 2.0、DexHand、ESE、Olympics、HumanoidBench、KinDER、MoLMoSpaces；PandaDyn / RoboTwin-2 为 SAPIEN 枚举 | 组合后的 whole-world MJCF + 冻结状态 + meta | 上游 reset 顺序、运行时 hook 丢失 |
| C. 规格重建 / 状态恢复 | 上游只给冻结状态、布局参数或资产组合，需要按规格重建 | AM-Bench、RoboLab、ManiGuard、YAMLab、RoboDojo、RoboPaint、RoboWits、EmbodiedSWE | 规格原语 + 冻结 qpos/qvel + 资产表 | 几何近似、跨控制器保真度 |
| D. 表 top 原语 | 任务本质是桌面上的少量刚体，上游场景没有不可替代的机构 | MetaWorld+、LIBERO-MAX、VLABench | `efe_tabletop` 场景 + 原语资产 + 布局采样 | 机构语义、初始态是否已满足判据 |

### A. 冻结模型直取

代表实现是 `tools/abc_worlds.py`、`tools/djx_worlds.py`、`tools/ra_worlds.py` 和 `tools/robocasa_worlds.py`。做法是：

1. 从镜像里找到上游 family 的 MJCF；
2. 按上游 restorer 的顺序把 `model__*` 数组覆盖到编译后的 `MjModel`；
3. `mj_saveLastXML` 或直接改写 XML，得到 Genesis 可加载的世界；
4. 把 `physics` 拆成冻结 `qpos`/`qvel`，把关节名、actuator 范围、物体表写进 meta。

ABC 还额外用 `tools/abc_probe.py` 复算上游状态哈希，证明镜像 XML 与冻结实例逐位一致；DexJoCo 则把 `mjSTATE_INTEGRATION` 和 mocap 目标一起恢复。这个范式的保真度最高，但只适用于上游模型本身没有 Linux-only 插件、没有运行时自定义力的场景。

### B. 上游栈转储

当上游把模型组合写在 `Session._episode_reset`、`Task.load`、`MjSpec.compile` 或 SAPIEN `Scene` 构建过程里时，静态复制 XML 会漏掉机器人 attach、材质/碰撞替换、reset 后的 warm-up 和脚本化初态。导出器因此直接启动上游栈，在组合完成后抓取边界：

- MuJoCo 系：`tools/autobio_worlds.py`、`tools/bigym2_worlds.py`、`tools/dexhand_worlds.py`、`tools/ese_worlds.py`、`tools/olympics_worlds.py`、`tools/hb_worlds.py`、`tools/kinder_worlds.py`、`tools/molmospaces_worlds.py` 在 `MjSpec.compile()` / `mj_saveLastXML` / session model 边界导出；
- SAPIEN/PhysX 系：`tools/pandadyn_worlds.py`、`tools/robotwin2_worlds.py` 逐实体枚举场景，凸网格提取为 STL，动态体转 free body，冻结 DOF 向量写 meta。

这个范式的代价是上游的逐步 hook 不会自动进入 MJCF。例如 Olympics 的滑雪摩擦/空气动力、ESE 的工具调用协议、PandaDyn 的分阶段事件账本，都必须在判据层或 Phase 2 桥里重新实现；世界本身只能保证“初态 + 几何 + 刚体动力学”可复现。

### C. 规格重建 / 状态恢复

有三种常见子型：

- **状态恢复**：`tools/robolab_worlds.py` 的 `instance.json` 直接带 13 个机器人关节和每个物体的 root pose/velocity，世界按冻结状态逐项恢复；`tools/maniguard_worlds.py` 同样是 instance 位姿表 + 类别原语。
- **oracle 反推布局**：`tools/ambench_layout.py` 从上游参考轨迹反推墙/机构位姿，`tools/ambench_worlds.py` 再用柱塞、滑轨、阀、铰链、抽屉等规格原语重建机制。不可观测维度写进 `unknowns`。
- **资产组合**：`tools/robodojo_worlds.py` 按冻结 layout 组合双臂、桌子、刚体、clutter；`tools/yamlab_worlds.py` 用 USD 机器人模板 + HF 物体组合；`tools/robopaint_worlds.py` 从 `instance.json` 参数直接生成画笔/介质世界；`tools/rw_worlds.py` 把 RoboWits 的 URDF 转 MJCF 并加桌面/拼图物体。
- **USD 场景恢复**：`tools/embodiedswe_usd.py` 按 robobench 场景类 cfg + 冻结实例把 USD 资产恢复成 MJCF（EmbodiedSWE）；冻结位姿直接烘进 body，关节零点即冻结态（口径见 [known-gaps.md](known-gaps.md) §4）。

这个范式的核心不是“像上游一样跑”，而是“把上游冻结实例的可观测几何和状态恢复出来”，因此必须把近似项显式写进 meta 和 `unknowns`，并用 nop 门 + 引擎冒烟证明没有伪造成功。

### D. 表 top 原语

`efe_static` / `efe_tabletop` 这一路把任务降维成“桌子 + 机器人 + 少量原语物体 + 布局采样”。MetaWorld+ 的 49 个任务由 `data/efe/compile/metaworldplus.predicates.yaml` 驱动 `tools/compile_efe_suite.py --resolve`；LIBERO-MAX 的 BDDL goal 由 `tools/liberomax_probe.py` 在上游栈里重建冻结初态后逐字转写；VLABench 用类级合成补足场景对象。

它适合刚体桌面任务，但不适合机构语义强的任务：MetaWorld+ 的 `button-press-topdown` 就是因为滑轨全行程仍差 3.4 cm，被判定为结构性不可达而保持 pending。

## 2. 判据移植

判据层有五种落地方式。选择顺序通常是：能用 YAML DSL 就不写代码；必须复用上游语义时才 vendor 或开子进程。

| 范式 | 实现位置 | 代表套件 | 适用条件 |
|---|---|---|---|
| YAML 谓词 DSL | `data/efe/compile/<suite>.predicates.yaml` → `compile_efe_suite.py --resolve` → `core/success.py` | MetaWorld+、LIBERO-MAX、RoboCasa 系、VLABench | 判据是少量位姿/距离/包含/关节谓词的组合 |
| 套件专用 condition | `src/cloud_robotics_sim/core/success.py` 中的 `Abc*`、`Djx*`、`Dtb*`、`Hb*`、`Pg*`、`Ra*`、`Rw*` | ABC、DexJoCo、DexToolBench、HumanoidBench、Playground、RoboARC、RoboWits | 判据依赖上游探针常量、几何构造或专用状态机 |
| 原生 judge 重实现 | `src/cloud_robotics_sim/runtime/<suite>_judge/` | AM-Bench、LabUtopia、ManiGuard、RoboLab、YAMLab | 上游判据是逐步状态机、LTLf、接触/关节组合，YAML 表达不了 |
| 上游 vendor | `src/cloud_robotics_sim/runtime/robodojo_judge/` + `tools/robodojo_checks.py` | RoboDojo | 上游判据可逐字复用，但耦合 Isaac Lab 数据结构 |
| 子进程裁判桥 | `src/cloud_robotics_sim/runtime/efe_judge.py` + `tools/efe_judge/*_server.py` | Olympics-Fun（`.ofovenv`）、DexHand（`.dhxvenv`）、ESE（`.esevenv`，工具/测试侧） | 上游裁判必须跑在自己的 MuJoCo/Python 栈里，无法在进程内共存 |

### 2.1 YAML 谓词 DSL

`predicates.yaml` 是人工策划的唯一事实来源；`compile_efe_suite.py --resolve` 把它和上游模型/探针常量合成 `data/efe/compile/<suite>.yaml`，再渲染成任务配置里的 `success` 块。运行时 `core/task_loader.py` 把它实例化成 `SuccessCondition`。LIBERO-MAX 的 `libero_on` / `libero_in` / `libero_joint_state`、RoboCasa 的 `rc_*` 都是 DSL 之上的套件扩展。

### 2.2 套件专用 condition

当判据需要“上游 evaluator 的常量”而不是简单阈值时，直接把逻辑写成 condition 类。例如 ABC 的 `AbcCountBoxCondition`、`AbcPourCondition` 等 17 个家族条件；DexJoCo 的 `DjxSuccessCondition`；DexToolBench 的 `DtbAllGoalsCondition`；HumanoidBench 的回报阈值；Playground 的 joystick/getup 分段；RoboARC 的软体/刚体家族条件。它们仍然只读场景和 `info`，不依赖上游 import。

### 2.3 原生 judge 重实现

`runtime/ambench_judge/`、`runtime/labutopia_judge/`、`runtime/maniguard_judge/`、`runtime/robolab_judge/`、`runtime/yamlab_judge/` 都采用同一个结构：

- `WorldState`：从 Genesis 实体读位姿、AABB、凸包、接触、关节；
- `predicates.py`：把上游 conditionals / LTLf / 分阶段状态机转成标量判断；
- `Judge.step()` / `Judge.evaluate()`：在 reset 建判官，在 step 发布 `<suite>_verdict_pass`。

这层的测试全部可以用 fake world state 离线跑，不需要引擎；引擎冒烟只验证“判官接上了真实场景”。

Olympics 的发散判定已经先落到 Genesis 侧：`runtime/genesis_instability.py` 从 `RigidEntity` 读 `qacc`/`qpos`/`qvel`，复刻 `rfo.world` 的三个条件（`mjWARN_BADQACC` 等价的坏值、`qpos` 非有限、自由基座线速度超过 150 m/s），并按 episode 闩锁首个原因。`EfeOlympicsFunTask` 每步写入 `info['rfo_genesis_unstable']`（命中时附带 reason/index），与官方桥的 `rfo_verdict_pass` 并行，未来的原生判据可以直接消费这个信号。

### 2.4 上游 vendor

RoboDojo 的 `reward_manager/func_parser/transformer` 是逐字 vendor 的，文件头记录上游 commit 和 MIT 许可，只改 import 行（`transforms3d` → `vendor_t3d` numpy shim）并做 black 格式化。`tools/robodojo_checks.py` 离线逐字执行上游 `run_reward` 生成 `data/efe/compile/robodojo.checks.json`，运行时 `RobodojoJudge` 按动作边界评估。改动必须保持与上游可 diff，ruff/mypy 对三个 vendor 文件有明确豁免。

### 2.5 子进程裁判桥

`runtime/efe_judge.py` 把上游裁判放在 pin 住的 venv 子进程里，用 stdio JSON 行流式传动作/轨迹：

- Olympics-Fun：79 任务，动作空间就是上游 sim row，裁判是官方 rfo referee；
- DexHand：29 任务，回放 actuator row，裁判是 family checker；
- ESE：72 任务，裁判读工具调用记录，不读关节行，所以桥是工具/测试侧，运行时任务保持 nop-safe。

桥是 opt-in 的：只有 `CLOUD_ROBOTICS_SIM_EFE_JUDGE=1` 且本机存在对应 venv 时才启用；否则任务退回 nop-safe `False`，CI 行为不变。

### 2.6 nop-safe 基线

nop-safe 不是“假判据”，而是明确的状态：世界、配置、判据接口都已就绪，但上游判据还没桥接，运行时恒返回 `False`。它保证“什么都不做不会得分”，并把缺口显式暴露在 [known-gaps.md](known-gaps.md) 里，而不是用一个近似判据把缺口藏起来。

所有 `<suite>_verdict` 成功类型共用一个机制（2026-12-03 统一）：`core/success.py` 的 `EfeVerdictCondition` 按模式分发读取 `info['<suite>_verdict_pass']`——nop-safe 占位与原生/vendor judge 发布的是同一个键，桥接落地时无需改配置；新套件接判据不再需要新写 condition 类。

## 3. 机器人接入

| 范式 | 做法 | 代表套件 | 注意点 |
|---|---|---|---|
| 世界内嵌 | 机器人直接烘进 whole-world MJCF，运行时只按 DOF 名表驱动 | ABC、AutoBio、BiGym、DexHand、ESE、Olympics、HumanoidBench、KinDER、MoLMoSpaces、RoboCasa | 关节顺序/执行器范围必须由 meta 固定 |
| 独立 embodiment | 机器人是独立 MJCF/URDF，`assets_task_relevant` 只声明世界和物体 | MetaWorld+、LIBERO-MAX、VLABench、RoboTwin-2、LabUtopia、AM-Bench、ManiGuard | 机器人资产必须登记 `data/efe/robots.yaml` |
| 烘焙 + 钉 ctrl | 世界内已经含机器人，reset 时把冻结 qpos 和 ctrl 钉住，再用 `<position>`/PD 保持 | RoboDojo、RoboLab、YAMLab、PandaDyn | Genesis 关节 stiffness 比标称弱约两个量级；MJCF `<position>` 没有 ctrl 属性，必须走 `control_dofs_position` |
| 任务驱动 OSC | 独立 embodiment（`apply_action` 置空避免与力矩打架），任务在 `on_stabilization_step` 逐子步写 OSC 力矩；冻结基座位姿来自实例 | EmbodiedSWE | 引擎 Jacobian 必须 `calibrate()` 对 FK 扰动标定，失准拒跑；物理 1/240 s、控制 1/15 s 晶格由配置携带 |
| 运行时 shim | 用桩/替代实现绕开 Linux-only 或缺失依赖 | AutoBio `tools/autobio_stubs`、RoboTwin `tools/robotwin2_stubs`、PandaDyn `tools/pandadyn_mini_pin.py`、USD 解析 `tools/robodojo_usd.py` | shim 只补 import/运动学接口，不改变判据或安全边界 |

`data/efe/embodiment_gate.json` 与 `docs/EFE_EMBODIMENT_GATE.md` 负责五类本体门；`tools/audit_efe_embodiments.py --check` 保证每个编译任务用的机器人都能在 `robots.yaml` 找到来源，且 kind 在允许集合内。

## 4. 测试金字塔

EFE 的测试按“能否在无引擎/无资产/无网络下跑”分层，越往下越慢、越接近真实引擎：

| 层 | 代表测试 | 作用 | CI |
|---|---|---|---|
| 0. 编译物门 | `tools/compile_efe_suite.py --check`、`tools/efe_census.py --check`、`tests/efe/test_compiled_configs.py` | 配置可解析、suite 与 config 一一对应、台账/命名/计数对账、nop 初态不成立 | 必跑 |
| 1. 离线 nop | `tests/efe/test_<suite>_nop.py` | 用 stub 世界/资产表复算初始态，什么都不做必须 `False` | 必跑（有资产时更完整） |
| 2. 引擎冒烟 | `tests/efe/test_<suite>_smoke.py`（`slow`） | Genesis 组场景、reset、应用冻结状态、nop 仍 `False` | 本地/资产 job |
| 3. 判据单测 | `tests/efe/test_<suite>_unit.py`、`test_<suite>_judge.py` | fake world state 覆盖状态机/谓词/接触语义 | 必跑 |
| 4. oracle 回放 | `tests/efe/test_ambench_oracle.py`、`test_labutopia_oracle.py`、`test_judge_phase2.py` | 上游参考解/官方裁判必须判过，nop 必须判不过 | 本地、慢 |
| 5. Phase 2 桥 | `tests/efe/test_judge_phase2.py` | 在 pin 住的 venv 里跑官方裁判，验证桥接语义 | 本地、默认 skip |

CI 的默认做法是只跑 0/1/3；资产 job 通过 `tools/fetch_suite_assets.py` 拉 COS 包后把 1 变成真检查；2/4/5 用 `slow` 和本地 venv 显式开启。Genesis 插件遵守每进程一次 `gs.init`，所以 smoke 测试按套件分进程跑。

## 5. 评测语义

- EFE 是**最终状态布尔判据**，不是 reward shaping。`EfeBaseTask` 不奖励、不终止；`ConfigurableTask` 只负责在每步评估 `SuccessCondition`。
- 任务配置有两种 scene：`efe_world`（whole-world MJCF，机器人/场景一起加载）和 `efe_tabletop`（原语桌面，机器人独立加载）。`efe_static` 是表 top 系列的静态变体。
- `reset` 必须应用冻结 `qpos`/`qvel`，必要时做 settle；`nop` 门要求这个初态不满足判据。引擎冒烟如果发现初态就成功，直接失败。
- 判据发布约定是 `info['<suite>_verdict_pass']`；读取方在缺字段时按 `False` 处理，所以桥缺失、venv 缺失、上游裁判没启动都不会被误判为成功。
- 保真度标签以 `spec` 为主（无位精确冻结的套件占多数）；EmbodiedSWE 为 `frozen_state`（start_state 逐字、冻结基座，世界关节零点口径见 [known-gaps.md](known-gaps.md) §4）。状态哈希、跨平台差异、类别近似、控制器差异都记录在 meta / suite note / 本文档，而不是隐式放宽判据。

## 6. 一句话选择指南

- 上游 MJCF 能独立加载 → 冻结直取。
- 上游必须跑 Python 组合/reset → 上游栈转储。
- 上游只给冻结状态或布局参数 → 规格重建 / 状态恢复。
- 任务只是桌面刚体 → 表 top 原语。
- 判据是少量谓词 → YAML DSL；是状态机/接触语义 → 原生 judge；必须跑官方裁判 → 子进程桥或 vendor。
- 上游是程序判分（`solve(env)`，无 oracle 轨迹）→ 冻结基座 + 控制器逐字移植（OSC/QP）+ verdict nop-safe，grader 逐字移植跟进（EmbodiedSWE 路径）。
