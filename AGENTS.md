# Agent Development Notes

## 当前阶段方向（2026-12-03 用户定调，先于一切细节）

- **北极星：EFE 是手段，平台才是目的。** 项目本体是 README 承诺的云原生仿真平台（K8s/KEDA、大规模并行训练、学习链路、sim2real、多物理场 solver）；EFE 迁移为平台提供评测语料，不为满编而满编。
- **EFE 迁移劳动阶段已收官**（913/1211，75%；论文范围 79%）。剩余项已全部定谳：**永久排除**——BEHAVIOR-1K 100 + iSpatialGym 12（不拉 OmniGibson）、RoboWits BlenderKit 族 12（不购买）、RoboARC 软体/引擎族 44 + DexHand 1（不做 flex/软体 solver）、MyoSuite 22、HumanCLAW 55、RoboEngineer 30（以上 2026-12-03 用户决策，详见 `docs/efe/known-gaps.md` §3）；**仍 pending 仅 11**：RoboARC IKEA 8（独立工具链）、VLABench 2（上游实例缺陷，待上报）、MetaWorld+ 1（物理不可达）；**EmbodiedSWE 后续轨**（grader 移植、双臂、G1 pink-ik/loco）按套件 note 另行立项。
- **套件完成定义**：编译 + nop 门 + 引擎冒烟 + 判据抽样对齐即完成；引擎级保真度深挖（流体耦合、布料、单任务攻坚）一律记 known limitation，不开无底洞。判据成色以 `docs/efe/suite-matrix.md` 为准（nop-safe ≠ 可评测）。
- **度量衡已统一**：所有 `<suite>_verdict` 共用一个 `EfeVerdictCondition`（新套件免写判据类）；任务台账以 `tools/efe_census.py --check` 为准（`data/efe/census.json` 生成物），suite 命名以 `data/efe/suites/*.yaml` 的 `name` 为唯一口径。
- 每个 session 开始先读本节与 `docs/efe/known-gaps.md`，不要从最近的提交线程推断方向。

## 环境与依赖

- 使用 `uv` 管理依赖，锁文件为 `uv.lock`；修改 `pyproject.toml` 中的依赖后必须运行 `uv lock`。
- 使用项目虚拟环境，避免使用系统 Python 或外部虚拟环境。Windows 解释器路径为 `.venv/Scripts/python.exe`。
- 支持 Python `>=3.12,<3.15`（3.10/3.11 已随 genesis-world 1.4.6 移除，1.4.6 起支持 3.14）；CI 覆盖 3.12 与 3.14。
- 项目使用 `genesis-world==1.6.0`（quadrants 1.5.0），不要引入 Genesis 0.4.x API，也不要从核心代码导入 `plugins/envs/sky/core/genesis/` 中 vendored 的旧版本。
- genesis-world 1.6.0 要点（2026-12-17 升级）：GPU 刚体凸体碰撞（GJK/MPR）与宽相位加速（#4080/#4077），GJK scratch 每 worker 由 27.9 KB 降至 13.8 KB（-50.4%），multicontact worker 数翻倍至 `2 * gpu_cores`，总碰撞 scratch 显存净降；修复 grazing offset GJK 假深穿透（#4080）、平面接触梯度（#4084）、可微刚体/FEM 梯度（#4086）、hibernation getter/wake（#4072/#4100/#4102）、部分 reset 串环境（#4091）；`get_contacts` 新增 `envs_idx` 且 link 净接触力改惰性计算（#4089）；新增 `DiffuseSurface`（#4097）。**API 变更**：`genesis.grad.bridge.custom_backward` 上下文管理器已移除，改用 `LaunchRecorder.entry(backward)`（以 `isinstance(impl.get_runtime().target_tape, LaunchRecorder)` 守卫，非录制时 `nullcontext`）；`thermal`/`acoustics` 插件已迁移。
- **不轻易使用 `use_deterministic_algorithms=True`**：1.4.7 起该模式使所有 solver 完全确定，代价约 15% 速度损失；仅在复现性要求高干吞吐的场景显式开启，并在配置中注明理由。升级 1.4.7 另需注意 SAP 接触刚度改为与网格分辨率无关（#3785），已调过的接触参数必须重新标定。
- genesis-world 1.5.1 要点（2026-12-12 升级，quadrants 1.4.0→1.5.0）：地形/地面接触重做（#3998/#4015/#4036/#4038，修 geom 在 terrain 上漂移/抖动/下沉），凡基于 terrain/地面的接触行为与调参需重新标定；rasterizer 视觉大改（金属/玻璃/水/透明阴影 #3943、聚光灯/法线/遮挡贴图 #3954、鱼眼相机 #3957），走 rasterizer 的视觉回归会有像素级差异；可微刚体 backward 提速约 1.8x（#3926）；摩擦 accessor 统一（#4065）——solver 侧单点 `set_geom_friction*` 与 per-geom kernel 移除，实体/link/geom 的 `set_friction*` 改走批量 `set_geoms_friction*`；实体层 getter 从未存在（`get_friction` 一直在 `RigidGeom`，1.5.0/1.5.1 一致），`set_friction_ratio` 不受影响；`get_contacts` 修复+提速（#3994 非刷新 getter 查未修改环境曾返回 None、#4021/#4053 padded 查询）；同进程可动态切 performance mode（#4062）；quadrants 1.5.0 编译提速最高 30%。**插件 options 类不得用 `@dataclass`（除非字段全为 float/int/bool）**：1.5.0 起编译 `@qd.data_oriented` 的 kernel 会扫描 `vars(self)`，把 dataclass 实例属性（含嵌套 dataclass）逐字段 cook 成核标量参数，`float | None`/`tuple`/`str`/`np.ndarray | Callable` 字段注解直接 `ValueError: Invalid data type`；genesis 自带 options 是 pydantic 模型故不受影响。本项目 5 个 solver 插件的 Options 已改为显式 `__init__` 普通类（构造签名不变），新增插件务必遵守。另：1.5.1 在本机（Windows）暴露 pyglet 生命周期崩溃（场景多 context 累积时 `CreateWindowExW` 0xc000001d、退出时 `__del__` 销毁 access violation），1.5.0 同代码不崩——测试侧缓解=桩掉离屏 GL context（`plugins/solvers/conftest.py` 把 `pyrender.OffscreenRenderer` 换成无 OpenGL 的桩，solver 插件测试只验物理不验像素，渲染调用会显式 raise）；上游 issue 待报。已知与升级无关：`sparse_mpm/tests_grad` 的 FD 对照断言（svd_materials/muscle）在本机 1.5.0 上同样失败（边缘容差，禁放宽断言）。1.5.0 遗留要点仍然有效：setter 跨步开销大降——派生量惰性刷新（#3863，读后重算），solver getter 可请求返回 view 减少拷贝（#3909）；**URDF 未设置或为 0 的 effort 视为无界**（#3503，导入行为变化）；debug view + 视觉几何动态顶点（#3849）使 `scene.sim.render_context` 成为视觉数据唯一持有者；固定根 link 位姿与派生 link 位姿分离（#3862）。moviepy 依赖已移除（#3858）。
- genesis-world 1.4.x 使用 quadrants 编译器（taichi 已移除）：核心依赖不含 taichi，仅 vendored 的 sky 插件需要（其 plugin.yaml 自行声明）。
- genesis-world 1.4.7 把 solver 迁到声明式数据结构（#3756），`Solver.__init__(sim, options)` 不再收 scene（#3756），`build(n_envs)` 收并行环境数且每个 active system 必须用 `register_errors` 声明 errno（构造期 `_B` 更名 `n_envs_`，#3831）；`substep_pre/post_coupling` 不再传帧参（本地子步 = `sim.cur_substep_global % sim.substeps`），`has_frames`/`n_frames` 框架级滚动已移除，帧窗口由 solver 自管。plugins/solvers/{thermal,acoustics,joule_heating,cfd_coupling,nozzle_coupling} 的 1.4.7 深度迁移已完成（2026-11-21）：帧滚动协议为 non-grad 每子步 read0→write1 后在 `substep_post_coupling` 滚回（roll 必须在 post 钩子等所有系统写完写帧，joule 的跨 solver Q 注入依赖此顺序）、grad 逐子步一帧且末子步滚回 frame 0；可微 solver 另需 `is_checkpointable=True` + `data` 产出全部 STATE 数组（边界检查点供 LaunchRecorder 回放）；纯主机核 solver 用无帧参 `get_state/set_state` 让 build 热起步被 reset 撤销。5 个 solver 目录已恢复 CI 白名单。1.4.5 的 `process_input*`/`substep_*_grad`/`save_ckpt`/`load_ckpt` 钩子已删除；帧化场布局 batch-last `(frames, *grid, B)`。
- `genesis-world 1.4.5` 移除了自定义的 `gs.Tensor`（1.4.5 #3592），宿主侧张量注解用 `torch.Tensor`；`gs.tc_float`/`gs.tc_int` 仍存在，但仅在 `gs.init()` 之后才有值（即原生 `torch.dtype`）。
- CUDA 版 torch/torchvision 经 `pyproject.toml` 中的 `pytorch-cu128` 显式索引解析（默认镜像只有 CPU 轮）；Windows 上 cu128 最高为 torch 2.11.x（2.12+ 不发 Windows CUDA 轮）。
- Genesis 后端选择、光源创建和外力施加应使用 `src/cloud_robotics_sim/utils/genesis_compat.py` 中的兼容接口。
- **Quadrants SDF 接触桥（`src/cloud_robotics_sim/vdb/sdf_bridge.py`）**：`SdfContactBridge` 将 xuvdb 稀疏叶表（`keys/values/mask`）一次性放入常驻 `qd.tensor`，融合距离+边界感知法向采样（寄存器缓存复用叶查找）、球体代理接触查询、Genesis link 球代理外力（经 `genesis_compat.apply_entity_links_wrench` 保持设备张量）及 `XpbdRope` 零拷贝 `SdfField`。烘焙静态场景时窄带半宽需 `band * voxel_size >= max_proxy_radius + margin`（或设 `extend`/`normal_extend`），否则大半径球心在进入窄带前无法向。Quadrants 语法约束：`@qd.func` 不支持非 static 分支内提前 `return`（须单出口），函数体内不能写 `import`。
- 可选依赖必须延迟导入或加保护，缺失时明确降级或报错，不得破坏基础包的导入。新增测试的跳过标记统一放在 `tests/optional_deps.py`。
- 大尺寸资产放 E: 盘：仓库内 `assets/`、`.efe_stage/` 与 `data/efe/upstream/` 是 Windows junction，指向 `E:\genesis-cloud-sim-assets\{assets,efe-stage,efe-upstream}`（assets/efe-stage 为 2026-11-22 迁移，upstream 15GB 为 2026-12-03 迁移，D: 盘空间紧张时执行）。所有工具/测试按原相对路径访问，junction 透明；`data/efe/upstream/` 已加入 .gitignore（本地事实源，永不入库）。新的大体积产物（镜像根、pack、导出缓存）直接写 `.efe_stage/` 即可落到 E:。重建机器时：先 `robocopy` 目录到 E: 对应位置，再用 `New-Item -ItemType Junction` 建链接。
- SAPIEN 导出宿主（robotwin-2/pandadyn 用）：`.rwvenv`（SAPIEN 3.0.0b1 Windows 轮，与镜像同版）+ `tools/robotwin2_stubs`（mplib/curobo 存根）。**必须设 `VR_PATHREG_OVERRIDE` 指向不存在路径**（已内建 `robotwin2_worlds.py:boot()`）：svulkan2 静态链接 OpenVR 客户端，`sapien.SapienRenderer()` 每次都会经 SteamVR 路径注册表拉起 vrserver/vrmonitor，杀进程会触发看门狗报错弹窗中断批量任务。产物运行侧零 SAPIEN 依赖（`src/` 无引用，世界=转储 MJCF+STL，机器人=镜像 URDF）。
- RoboDojo 判据栈（`src/cloud_robotics_sim/runtime/robodojo_judge/`）：上游 reward_manager/func_parser/transformer 逐字 vendor（RoboDojo-Benchmark/RoboDojo @ cb2a37d，MIT，文件头有出处），仅补丁 import 行（transforms3d→vendor_t3d numpy shim）+ 项目 black 格式化；ruff/mypy 对 vendor_* 三文件豁免（pyproject 有注释），改动务必保持与上游可 diff。判据生成链：`tools/robodojo_checks.py`（逐字执行上游 run_reward → `data/efe/compile/robodojo.checks.json`，生成物不入库）→ resolver 内嵌 config `robodojo.judge` → `EfeRobodojoTask` 运行时评估；支撑臂轨迹 pkl 镜像在 `assets/robodojo/traj/`（imitate/make_kong/tic_tac_toe 三个 interact 任务需要，运行时经 `<position>` 执行器回放，tic_tac_toe 为反应式对手）。世界执行器（臂 PD 保持/弹簧驱动/支撑臂）的 ctrl 由 `EfeRobodojoTask.reset` 经 `control_dofs_position` 钉入——MJCF `<position>` 无 ctrl 属性，Genesis 关节 stiffness 比标称弱约两个量级，勿回退这两条。
- 安装开发依赖：`uv sync --extra dev`。

## 质量要求

所有变更必须保持以下 CI 门禁通过：

```bash
uv run python -m ruff check src/ tests/
uv run python -m black --check src/ tests/
uv run python -m mypy src/cloud_robotics_sim
uv run python -m pytest tests/
```

- 遵循现有代码结构、命名和接口约定；修复问题时同步更新失效的注释、文档和测试。
- 不得通过删除测试、放宽断言或静默跳过失败来规避问题。可选依赖缺失导致的跳过必须与无关测试失败区分。
- 测试不得访问网络；下载、HTTP API 和外部服务必须 mock。慢速测试使用 `slow` 标记。
- 插件测试按 `scripts/plugin_test_dirs.txt` 的白名单分目录、分进程运行，并使用 `-m "not slow"`；Genesis 插件需遵守每进程一次 `gs.init` 的约束。
- 测试和实现不得依赖本机 CUDA overlay、特定 GPU、历史基准结果或未纳入版本控制的资产。
- 验证应覆盖实际行为，而不只是导入或编译；无法执行的检查必须明确说明。

## 安全要求

- 不得读取、打印、提交或外传密钥、令牌、`.env`、私钥及其他凭据。凭据只能通过受支持的环境变量或安全配置注入，测试使用虚构值。
- 不得让测试、示例或默认代码路径隐式访问生产服务、提交云端任务或下载大型资产；网络与下载行为必须显式、可禁用并可 mock。
- 不得将凭据、生成的大型资产、缓存、仿真输出或实验结果提交到版本控制。
- 模拟设备的写操作必须经过类型检查和 `WritePrimitive` 安全边界验证，越界必须抛出 `SafetyViolationError`，不得绕过。
- 修改设备或故障模型时，不得削弱门锁、过温切断、过载/断裂停机、力限制等保护；安全联锁与故障注入逻辑必须有对应测试。
- 安全相关元数据和 GB 标准合规信息必须与实际行为一致，不得用元数据代替运行时保护。
- 喷嘴耦合插件只接受用户提供的仿真参数；不得加入推进剂配方、发动机制造数据或其他操作性武器设计资料。

历史排障与性能测量记录见 [`docs/troubleshooting.md`](docs/troubleshooting.md)。
