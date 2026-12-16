# 套件矩阵

本文列出 32 个已编译套件的覆盖情况。`编译/上游` 是套件汇总实际引用的任务数 / 上游清单任务数；差额全部是 `pending`（见文末）。所有计数由 `tools/efe_census.py --check` 对账（机器台账 `data/efe/census.json`），suite 显示名以 `data/efe/suites/*.yaml` 的 `name` 为准。

## 覆盖与判据

| 套件 | Tier | 上游 | 世界主路径 | 判据机制 | 机器人接入 | 编译/上游 | 判据 |
|---|---|---|---|---|---|---|---|
| ABC Sim | T1 | MuJoCo | 冻结直取 | 内置 `abc_*` 谓词 | 世界内嵌 | 29/29 | 真 |
| AM-Bench | T3 | Isaac Lab | 规格重建（oracle 反推） | 原生 judge | 独立 URDF | 9/9 | 真 |
| AutoBio | T1 | MuJoCo | 上游栈转储 | nop-safe | 世界内嵌 | 9/9 | nop |
| BiGym 2.0 | T1 | MuJoCo | 上游栈转储 | nop-safe | 世界内嵌 | 13/13 | nop |
| DexHandExam | T1 | MuJoCo | 上游栈转储 | 子进程桥 | 世界内嵌 | 29/30 | 桥 |
| DexJoCo | T1 | MuJoCo | 冻结直取（模型数组回放） | 内置 `djx_success` | 世界内嵌 | 11/11 | 真 |
| DexToolBench | T1 | MuJoCo | 规格重建（SimToolReal 配方） | 内置 `dtb_all_goals` | 世界内嵌 | 21/21 | 真 |
| Embodied Olympics - Fun | T1 | MuJoCo | 上游栈转储 | 子进程桥 | 世界内嵌 | 79/79 | 桥 |
| Embodied Olympics - Match | T1 | MuJoCo | 上游栈转储 | nop-safe | 世界内嵌 | 14/14 | nop |
| Embodied Safety Exam | T1 | MuJoCo | 上游栈转储 | nop-safe（工具侧桥） | 世界内嵌 | 72/72 | nop |
| EmbodiedSWE | T3 | Isaac Lab | USD→MJCF 场景恢复（冻结实例） | nop-safe（grader 移植中） | 冻结基座 Franka + OSC | 13/24 | nop |
| FreefallGen | T3 | —（自有语料） | 程序化图元（efe_tabletop） | nop-safe（`freefall_verdict`） | 独立 MJCF | 1/1 | 真 |
| HumanoidBench | T1 | MuJoCo | 上游栈转储 + dm_control | 内置 `hb_success`（回报阈值） | 世界内嵌 | 10/10 | 真 |
| KinDER | T1 | MuJoCo | 上游栈转储 | nop-safe | 世界内嵌 | 5/5 | nop |
| LabUtopia | T3 | Isaac Sim | USD 舞台 → MJCF | 原生 judge | 独立 URDF | 9/9 | 真 |
| LIBERO-MAX | T1 | robosuite | 表top 原语 + probe KB | 通用 DSL（`libero_*`） | 独立 MJCF | 64/64 | 真 |
| ManiGuard | T3 | OmniGibson | 状态恢复 + 类别原语 | 原生 judge（LTLf） | 独立 USDA | 30/30 | 真 |
| MetaWorld+ | T1 | MuJoCo | 表top 原语 | 通用 DSL | 独立 MJCF | 49/50 | 真 |
| MolmoSpaces | T1 | MuJoCo | 上游栈转储 | nop-safe | 世界内嵌 | 8/8 | nop |
| MuJoCo Playground | T1 | MuJoCo | 上游重建（rcb Session） | 内置 `pg_success` | 世界内嵌 | 13/13 | 真 |
| RoboDynamicExam | T2 | ManiSkill | SAPIEN 场景转储 | nop-safe | 烘焙 | 25/25 | nop |
| RoboARC | T1 | MuJoCo | 冻结直取 | 内置 `ra_success` | 世界内嵌 | 54/106 | 真 |
| RoboCasa | T1 | robosuite | 冻结直取 | 通用 DSL（`rc_*`） | 世界内嵌 | 29/29 | 真 |
| RoboCasa365 | T1 | robosuite | 冻结直取 | 通用 DSL | 世界内嵌 | 50/50 | 真 |
| RoboCasa-GR1 | T1 | robosuite | 冻结直取 | 通用 DSL | 世界内嵌 | 24/24 | 真 |
| RoboDojo | T3 | Isaac Lab | 资产组合 + USD 关节 | vendor judge | 烘焙 + PD | 54/54 | 真 |
| RoboLab | T3 | Isaac Lab | 冻结状态恢复 | 原生 judge（标量谓词） | 烘焙 + PD | 53/53 | 真 |
| RoboPaint | T2 | ManiSkill | `instance.json` 参数生成 | nop-safe | 独立 MJCF | 43/43 | nop |
| RoboTwin 2.0 | T2 | SAPIEN | SAPIEN 场景转储 | nop-safe | 独立 URDF | 47/47 | nop |
| RoboWits | T0 | Genesis | URDF → MJCF 重建 | 内置 `rw_success` | 独立 | 3/15 | 真 |
| VLABench | T1 | dm_control | 表top 原语 + 类级合成 | 通用 DSL | 独立 MJCF | 34/36 | 真 |
| YAMLab | T3 | Isaac Lab | USD 资产组合 | 原生 judge（分阶段） | 烘焙 + PD | 10/10 | 真 |

## 实现入口

| 套件 | 世界导出 / 探针 | Resolver | Task 类型 | 测试 |
|---|---|---|---|---|
| ABC Sim | `tools/abc_worlds.py`, `abc_probe.py` | `abc_resolver.py` | `efe_abc` | `test_abc_nop/smoke` |
| AM-Bench | `ambench_layout.py`, `ambench_worlds.py` | `ambench_resolver.py` | `efe_ambench` | `test_ambench_nop/smoke/oracle` |
| AutoBio | `autobio_worlds.py` | `autobio_resolver.py` | `efe_autobio` | `test_autobio_nop/smoke` |
| BiGym 2.0 | `bigym2_worlds.py` | `bigym2_resolver.py` | `efe_bigym2` | `test_bigym2_nop/smoke` |
| DexHandExam | `dexhand_worlds.py` | `dexhand_resolver.py` | `efe_dexhand` | `test_dexhand_nop/smoke` |
| DexJoCo | `djx_worlds.py` | `djx_resolver.py` | `efe_djx` | `test_djx_nop/smoke` |
| DexToolBench | `dtb_worlds.py` | `dtb_resolver.py` | `efe_dtb` | `test_dtb_nop/smoke` |
| FreefallGen | —（程序化，无导出） | — | `efe_freefall` | `test_freefall_nop/smoke` |
| Embodied Olympics - Fun | `olympics_worlds.py` | `olympics_resolver.py` | `efe_olympics_fun` | `test_olympics_nop/smoke` |
| Embodied Olympics - Match | `match_worlds.py` | `match_resolver.py` | `efe_olympics_match` | `test_match_nop/smoke` |
| Embodied Safety Exam | `ese_worlds.py` | `ese_resolver.py` | `efe_ese` | `test_ese_nop/smoke` |
| HumanoidBench | `hb_worlds.py` | `hb_resolver.py` | `efe_hb` | `test_hb_nop/smoke/unit/unit2` |
| KinDER | `kinder_worlds.py` | `kinder_resolver.py` | `efe_kinder` | `test_kinder_nop/smoke` |
| LabUtopia | `labutopia_usd.py`, `labutopia_worlds.py` | `labutopia_resolver.py` | `efe_labutopia` | `test_labutopia_nop/smoke/oracle` |
| LIBERO-MAX | `liberomax_probe.py` | `compile_efe_suite.py` 内联 | `efe_liberomax` | `test_liberomax_event/smoke` |
| ManiGuard | `maniguard_robot.py`, `maniguard_worlds.py` | `maniguard_resolver.py` | `efe_maniguard` | `test_maniguard_nop/smoke` |
| MetaWorld+ | —（表top 原语） | `compile_efe_suite.py` 内联 | `efe_static` | `test_metaworldplus_smoke` |
| MolmoSpaces | `molmospaces_worlds.py` | `molmospaces_resolver.py` | `efe_molmospaces` | `test_molmo_nop/smoke` |
| MuJoCo Playground | `pg_worlds.py` | `pg_resolver.py` | `efe_pg` | `test_pg_nop/smoke/unit` |
| RoboDynamicExam | `pandadyn_worlds.py` | `pandadyn_resolver.py` | `efe_pandadyn` | `test_pandadyn_nop/smoke` |
| RoboARC | `ra_worlds.py` | `ra_resolver.py` | `efe_ra` | `test_ra_nop/smoke/unit` |
| RoboCasa | `robocasa_worlds.py` | `robocasa_resolver.py` | `efe_robocasa` | `test_robocasa_nop/smoke` |
| RoboCasa365 | `robocasa_worlds.py` | `robocasa_resolver.py` | `efe_robocasa` | `test_robocasa_nop/smoke` |
| RoboCasa-GR1 | `robocasa_worlds.py` | `robocasa_resolver.py` | `efe_robocasa` | `test_robocasa_nop/smoke` |
| RoboDojo | `robodojo_usd.py`, `robodojo_arm.py`, `robodojo_worlds.py` | `robodojo_resolver.py` | `efe_robodojo` | `test_robodojo_nop/smoke/judge` |
| RoboLab | `robolab_robot.py`, `robolab_worlds.py` | `robolab_resolver.py` | `efe_robolab` | `test_robolab_nop/smoke/judge` |
| RoboPaint | `robopaint_worlds.py` | `robopaint_resolver.py` | `efe_robopaint` | `test_robopaint_nop/smoke` |
| RoboTwin 2.0 | `robotwin2_worlds.py` | `robotwin2_resolver.py` | `efe_robotwin2` | `test_robotwin2_nop/smoke` |
| RoboWits | `rw_worlds.py` | `rw_resolver.py` | `efe_rw` | `test_rw_nop/smoke/unit` |
| VLABench | —（表top 原语 + 类级合成） | `compile_efe_suite.py` 内联 | `efe_static` | `test_vlabench_smoke` |
| YAMLab | `yamlab_usd.py`, `yamlab_arm.py`, `yamlab_worlds.py` | `yamlab_resolver.py` | `efe_yamlab` | `test_yamlab_nop/smoke/judge` |
| EmbodiedSWE | `embodiedswe_usd.py`（+`runtime/embodiedswe_osc.py`） | `embodiedswe_resolver.py` | `efe_embodiedswe` | `test_embodiedswe_nop/smoke` |

## Tier 分布

| Tier | 套件数 | 含义 |
|---|---|---|
| T0 | 1 | EFE 内已是 Genesis（RoboWits） |
| T1 | 20 | MuJoCo / robosuite / dm_control，MJCF 可直接迁移 |
| T2 | 3 | SAPIEN / ManiSkill，需要转储或参数重建 |
| T3 | 9 | Isaac Lab / Isaac Sim / OmniGibson，USD + 复杂运行时 |
| TX | 3 | 决策项：MyoSuite、HumanCLAW（排除）与 RoboEngineer（planned） |

## Pending 任务（11）

| 套件 | 数量 | 原因 |
|---|---:|---|
| RoboARC | 8 | IKEA 套件独立工具链（`rcb_ikea.py`），另行排期 |
| VLABench | 2 | 上游冻结实例缺陷（2026-12-03 公式级核实：上游 `contain()`=keypoint AABB，目标物初始即在 bbox 外，nop 即成功），待上报上游 |
| MetaWorld+ | 1 | button-press-topdown 几何结构性不可达（滑轨全行程距目标恒 3.4cm） |

已决策永久排除（2026-12-03，详见 known-gaps §3）：RoboARC 软体/引擎族 44 + DexHand 1（不做 flex/软体 solver）、RoboWits BlenderKit 族 12（不购买）、BEHAVIOR-1K 100 与 iSpatialGym 12（不拉 OmniGibson，两套件 status=excluded）。

## 登记册与实际产物的差异

- `labutopia` 在 `data/efe/registry.json` 中仍是 `planned`，但实际已 9/9 编译、有原生 judge 与 oracle 测试；应以实际产物为准并更新登记。
- `data/efe/suites/robodojo.yaml` 的 note 仍写“49/54 已编译、Garment/Fluid 待 Phase 3”，但 `data/efe/compile/robodojo.yaml` 已是 54/54；Fluid 3 的 reset NaN 仍是已知 blocker。
- `docs/EFE_MIGRATION_PLAN.md` 的 P× 节仍写“Playground 四足永久排除”，但 `data/efe/exclusions.yaml` 记录 2026-11-20 已改为 27 全迁；实际 Playground 13/13 已编译。
- `tools/check_efe_execution_scope.py` 的模块 docstring 也仍保留旧的四足排除描述；判定以 `exclusions.yaml` 为准。
