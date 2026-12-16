# 已知缺口与漂移

本文记录“已经编译但还不是最终形态”的部分：nop-safe 套件、pending 任务、引擎/保真度阻塞、登记册与文档漂移，以及本轮清理的孤立配置。目标是把缺口说清楚，而不是用近似判据掩盖。

## 1. 判据状态快照

| 状态 | 套件 | 任务 | 说明 |
|---|---:|---:|---|
| 真判据（进程内） | 19 | 556 | YAML DSL / 套件 condition / 原生 judge / vendor judge |
| 子进程桥 | 2 | 108 | Olympics-Fun 79 + DexHand 29；需要 `CLOUD_ROBOTICS_SIM_EFE_JUDGE=1` 和本机可选 venv（`.ofovenv` / `.dhxvenv`，缺失时回退 nop-safe，可按 `environments.md` 重建） |
| nop-safe 占位 | 10 | 249 | 世界/配置已就绪，判据恒 `False`，等 Phase 2 |
| 合计 | 31 | 913 | 与 `data/suites/efe_*.yaml` 的 913 条引用一致（2026-12-03） |

## 2. nop-safe 套件（249）

nop-safe 的含义是：任务能编译、能过 nop 门、能过引擎冒烟，但上游判据还没桥接，运行时 `<suite>_verdict_pass` 恒 `False`。这不是“静默跳过”，而是显式状态；桥接后同一个字段自然变成真判据。

| 套件 | 任务 | 为什么还是 nop | 解锁条件 |
|---|---:|---|---|
| AutoBio | 9 | 上游 `check()` 未桥接；mjlab 插件物理回调在 Windows 是近似 | 逐 family 转写 `check()`，或桥接上游判据 |
| BiGym 2.0 | 13 | 上游 `bigym.loco.eval.is_success` 未桥接 | 移植成功判据/阶段状态机 |
| ESE | 72 | 裁判读工具调用记录，不读关节行；运行时等 ESE-skill agent 说工具协议 | 实现 agent 工具协议；官方 verdict 在 Debian 外 replay hash 会 invalid，可用 semantic 判据 |
| EmbodiedSWE | 13 | 24 个 robobench grader 未逐字移植（程序判分套件，无 oracle 轨迹） | 移植 grader 到 `runtime/embodiedswe_judge` + program-grading 运行器 |
| KinDER | 5 | kindergarden task-family 谓词未桥接 | 逐 family 转写谓词 |
| MoLMoSpaces | 8 | 上游 `judge_success()` 未桥接 | 移植 judge_success |
| Olympics-Match | 14 | 对抗裁判/脚本对手未桥接 | 移植 tennis/badminton/soccer 等裁判 |
| PandaDyn | 25 | 分阶段事件账本未桥接 | 移植 per-phase predicate |
| RoboPaint | 43 | 画笔介质物理 + 目标图评分未桥接 | 实现介质/图像评分 |
| RoboTwin-2 | 47 | 上游成功子句未桥接 | 逐任务转写 success clause |

> ESE 的 72 条在运行时保持 nop-safe；`.esevenv` 只用于 `judge_strategy` / `verify_record` 工具和测试，删掉它不会改变这 72 条的状态。

## 3. Pending 任务（11）

pending 是“有意不编译”：任务配置不存在，或存在于上游清单但不进入 `data/suites/efe_*.yaml`。原因记录在 `data/efe/compile/<suite>.yaml` 的 `pending_reasons`。

| 套件 | 数量 | 原因 |
|---|---:|---|
| RoboARC | 8 | IKEA 套件独立工具链（`rcb_ikea.py`），另行排期 |
| VLABench | 2 | 上游冻结实例缺陷（2026-12-03 公式级核实：上游 `contain()` = keypoint AABB，select-drink 的 juice 初始即在 bbox 外 9 cm，nop 即成功；非我方映射问题），待上报上游 |
| MetaWorld+ | 1 | `button-press-topdown` 滑轨全行程距目标恒 3.4 cm > 2.4 cm 阈值，按 EFE 判据物理不可达（见 `docs/EFE_MWPLUS_BUTTON_PRESS_TOPDOWN_NOTES.md`） |

### 已决策永久排除（2026-12-03 用户决策）

以下任务/套件不再是 pending，而是**永久排除**；任务保留在 compile KB 的 `pending_tasks` 仅为论文对账，决策以本节与 resolver 文案为准：

| 对象 | 数量 | 决策 |
|---|---:|---|
| RoboARC 软体/引擎族 | 44 | **不做 flex/软体 solver**：28 flex（blanket 13 + knot/rope 15）+ cord 1 + fiber-bundling 10 + slotted-post-ring 5（后两族为 Newton 复位稳定化 NaN 的引擎侧问题） |
| DexHand paper-half-fold | 1 | 同上：flex equality（genesis 1.5.0 `EQUALITY_TYPE` 无 FLEX），世界包已导出 |
| RoboWits BlenderKit 族 | 12 | **不购买 BlenderKit**（~$9.9/月或加密研究包）；已编译 3 族（dominos/stand_pages/stack_cubes）不受影响 |
| BEHAVIOR-1K（套件） | 100 | **不拉取 OmniGibson**：32GB 数据集 + 许可门；ManiGuard 的类别近似原语因此成为终态（见 §4） |
| iSpatialGym（套件） | 12 | 同上（依赖 BEHAVIOR-1K 数据集与 OmniGibson 场景；BlenderKit 模型亦不购买） |

2026-12-03 翻案出库 3 条：RoboCasa 水槽 2 任务（上游夹具 model.xml 实有 `int_p*` 站点，冻结管线丢失；resolver 新增 `_model_int_regions` 回退从镜像 model.xml 注入 region）与 RoboCasa365 `turn-on-toaster-oven`（`get_state()["time"]` 即 `knob_time_joint` 归一化值，移植为 `rc_joint_state ≥ 0.1`）。

## 4. 引擎 / 保真度阻塞

这些不是 pending，但会影响“能不能完全像上游一样跑”：

- **RoboDojo 的 3 个 pour 任务**：`pour-by-language`、`pour-liquid-into-cup`、`pour-liquid-into-cup-random` 在 PBD 液体 + 动态薄壳耦合下，reset 会间歇性出现 `Invalid constraint forces` / NaN；CUDA reduction 的非确定性会翻转临界配置。`tests/efe/test_robodojo_smoke.py` 把这三个记为已知 blocker，其余任务必须干净通过。修复方向是引擎耦合，不是放宽判据。
- **AM-Bench oracle 回放 3/9**：`open_door`（55 行）、`press_button`（768）、`ndt`（1228）能判过；slider/valve/lever/peg/cabinet/lemon 是接触富交互的跨控制器保真度缺口（单步 DLS 位形选择 + 工具垫 0.14/0.19 标定不确定）。布局/判据/资产都已就位，解锁靠伺服保真度或逐家族接触策略。
- **LabUtopia oracle 回放 6/9**（2026-12-02 引擎冒烟）：`heat_liquid`、`open_door`、`pick`、`place`、`press`、`shake` 能在预算内翻转 verdict；`open_close`（1341 行）、`open_drawer`（641 行）、`pour`（985 行）回放完仍为 False，属关节门/抽屉与倒液的接触保真度缺口。nop 门与整场冒烟仍通过；修复方向是驱动/接触标定，不是放宽判据。
- **RoboLab Robotiq 被动关节漂移**：左内连杆被动关节在冻结态约漂移 1.5 rad；判据只读任务相关关节/接触，当前不受影响，但属于资产保真度项。
- **RoboCasa365 toaster 定时器无衰减**：上游 `TurnOnToasterOven` 在 `time>0` 后按 1/3000 每秒衰减 `knob_time_joint`（realtime 计时器）；本运行时关节保持，判据 `rc_joint_state ≥ 0.1` 的偏差上界 = 回合秒数/3000（9000 步约 0.15）。判据口径本身逐字（归一化关节 ≥ 0.1）。
- **EmbodiedSWE 世界关节零点是冻结位**：P1b 世界构建把关节冻结偏移烘进 body 位姿（如 tool_packing 抽屉），MJCF 关节 qpos=0 即冻结态；判据移植（P2 后续）读关节行时需按 meta 注明该零点口径，勿直接对照上游关节绝对值。
- **YAMLab 世界暂无执行器**：世界/判据/冒烟已通，但还没有策略动作通路（执行器）——下一阶段事项。
- **ManiGuard 物体几何是类别近似**：BEHAVIOR-1K 的 32 GB 许可数据集未取；2026-12-03 用户决策不拉取 OmniGibson，64 类尺寸表 spec 级原语成为终态。
- **PandaDyn / RoboTwin-2 是结构保真**：PhysX-CPU 状态哈希跨构建/主机不稳定，`initial_sha` 不会位精确匹配；meta 记录了 frozen-vs-rebuilt 偏差，判据不依赖该哈希。
- **RoboDojo / RoboWits 等 spec 级资产**：质量/摩擦/惯量按冻结 layout 或 bbox 近似，Room/Background 视觉不重建；这些都在 suite note / meta 里标注。

## 5. 登记册与文档漂移

以下漂移已确认，但本轮只归档、不擅自改策划状态：

- **LabUtopia**：`data/efe/suites/labutopia.yaml` 与 `data/efe/registry.json` 仍是 `status: planned`，但实际已 9/9 编译、有 `runtime/labutopia_judge` 原生判据、`test_labutopia_nop/smoke/oracle`。应以实际产物为准，后续把状态改为 `partial` 并重跑 `tools/build_efe_registry.py`。
- **RoboDojo suite note 过期**：`data/efe/suites/robodojo.yaml` 仍写“49/54 已编译，Garment 2 / Fluid 3 待 Phase 3”，但 `data/efe/compile/robodojo.yaml` 已是 54/54、判据已 vendor 并桥接。当前事实以 compile/registry 为准；Fluid 3 的 reset NaN 仍在，但任务已编译。
- **Playground 四足排除描述过期**：`docs/EFE_MIGRATION_PLAN.md` 仍有“四足永久排除”的旧段落，`tools/check_efe_execution_scope.py` 的模块 docstring 也保留旧描述。权威决定是 `data/efe/exclusions.yaml`：用户 2026-11-20 指令“Playground 27 全迁”，四足已进入 `efe_pg`，只有 MyoSuite 整套排除。
- **README 统计已更新**：`docs/efe/README.md` 的世界包引用从删除前的 2,980 改为当前 897 条配置对应的 **2,913** 个唯一引用。
- **RoboDojo 目录数 warning**：`build_efe_registry.py --check` 会打印 `paper tests=102, inventory dirs=108`；这是 54 任务 × 2 模式（standard/privileged）与论文测试数的差异，工具按 warning 处理、exit 0，不影响登记门。

## 6. 本轮清理：8 条孤立配置

历史生成目录里有 8 条属于 pending 任务、但不在任何 `data/suites/efe_*.yaml` 汇总里的任务配置。它们会让人误以为任务已编译，且 `compile --check` 会把“多余文件”当失败；确认均为 git 跟踪文件后删除：

- `configs/tasks/efe/roboarc/roboarc-slotted-post-ring-01-i01.yaml` … `-05-i01.yaml`（5 条，slotted-post-ring 整族 pending）
- `configs/tasks/efe/vlabench/vlabench-select-drink-i00.yaml`（pending：nop 门拦截）
- `configs/tasks/efe/vlabench/vlabench-take-out-cool-drink-i00.yaml`（pending：nop 门拦截）
- `configs/tasks/efe/metaworldplus/metaworldplus-button-press-topdown-i00.yaml`（pending：结构性不可达）

清理后的对账：

| 项 | 数值 |
|---|---:|
| 已编译套件 | 30 |
| suite 引用的任务配置 | 897 |
| 实际任务配置 | 897 |
| 未被引用的配置 | 0 |
| suite 引用但缺失的配置 | 0 |
| 唯一世界包文件引用 | 2,913 |
| 缺失世界包文件 | 0 |

2,913 的唯一引用拆分为：750 个 MJCF、711 个 qpos、702 个 qvel、750 个 meta。qpos/qvel 数量少于 MJCF，是因为 MetaWorld+ / VLABench 等表 top 任务只声明原语资产，不需要冻结状态文件。

## 7. 验证记录

2026-12-03（长尾翻案 + EmbodiedSWE 运行时）已跑：

- `compile_efe_suite.py --suite robocasa --resolve && --check`：29 任务 `files=30 errors=0`；
- `compile_efe_suite.py --suite robocasa365 --resolve && --check`：50 任务 `files=51 errors=0`；
- `compile_efe_suite.py --suite embodiedswe --resolve && --check`：13 任务 `files=14 errors=0`；
- `pytest tests/efe -m 'not slow' -q`：全部通过（含新 `test_embodiedswe_nop` 2 条）；
- `pytest tests/efe/test_embodiedswe_smoke.py -m slow`：13 任务引擎冒烟通过（冻结基座/关节复位 + OSC 标定 + 32 子步零动作保持 + nop）；
- `pytest tests/core/test_embodiment.py test_composer.py test_success.py test_task_loader.py`：全部通过；
- `build_efe_registry.py --check` / `audit_efe_embodiments.py --check` / `check_efe_execution_scope.py --check`：exit 0；
- `tools/efe_census.py --check`：31 套件 / 913 任务 / 0 errors（新增度量衡门，含 suite-matrix 数字对账）；
- `ruff check` / `black --check` / `mypy src/cloud_robotics_sim`：干净。

2026-11-27 清理后已跑：

- `compile_efe_suite.py --suite roboarc --check`：`files=55 errors=0`；
- `compile_efe_suite.py --suite vlabench --check`：`files=35 errors=0`；
- `compile_efe_suite.py --suite metaworldplus --check`：`files=50 errors=0`；
- `pytest tests/efe -m 'not slow' -q`：146 个测试通过（exit 0）；
- `build_efe_registry.py --check`：36 套 / 1,211 任务 / 2,398 测试，exit 0；
- `audit_efe_embodiments.py --check`：exit 0；
- `check_efe_execution_scope.py --check`：exit 0。

本文的计数来自对 30 个 suite 与 897 个配置的直接解析；验证命令只读，不修改生成物。
