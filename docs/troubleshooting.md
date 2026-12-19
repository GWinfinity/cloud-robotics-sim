# 排障与工程记录

本文保存从 `AGENTS.md` 移出的历史排障、性能测量和版本适配记录。路径均相对于仓库根目录；具体实现以当前代码为准。

## Genesis 1.4.0

- 后端 wrapper 暴露 `set_dofs_gains`，不暴露 `set_dofs_kp/kv`。实体在 spawn 时尚未 build，PD gains 和资产默认 qpos 必须在首次 `reset()` 时设置，不能在 `spawn()` 时设置。
- OMPL `plan_path` 在 RRT 静默失败时可能返回全零轨迹，使用 `plan_with_fallback` 防护。
- GPU 场景的 `get_pos/get_quat` 返回 CUDA tensor，通过 `backends/genesis_backend.py` 的 `_to_numpy_f64` 转换。
- Genesis build 时会合并 fixed-joint 链。Panda 的 `panda_hand` 会消失，EE link 是 `panda_link7`；合并后的手指碰撞体延伸到 link7 原点下方数厘米，descend goal 需要额外间隙。
- Rigid body 使用 `control_dofs_force([Fx,Fy,Fz,Tx,Ty,Tz])`（世界坐标系）；外力通过兼容层的 `apply_entity_force`，底层是 `RigidLink.apply_external_force/apply_external_wrench`。`gs.materials.Rigid` 使用 `rho=` 而非 `density=`，camera 必须在 `scene.build()` 前添加。
- 网格刚体质量来自凸分解后的碰撞体积；非水密扫描且 `collision=False` 时来自凸包。Wright Flyer 扫描曾因此从 340 kg 膨胀到 8.4–17.4 t，需在 `scene.build()` 后调用 `entity.set_mass()`，其惯性张量会按相同比例缩放。
- 297k-face Flyer STL 的 CoACD 分解约需 2.5 分钟，之后缓存于 `~/.cache/genesis/cvx/`。
- 角速度使用 `entity.get_ang()`（世界坐标系）；`get_angular_velocity()` 不存在。对该方法做 `hasattr` 防护会静默禁用依赖它的阻尼。

## 向量化吞吐与性能测量

### 实现注意事项

`core/vec_tasks.py::FrankaPickCubeVecTask` 使用 `core/vectorized.py` 的 batched-scene 路径。关键约束：

- PD gains 和资产默认 qpos 在首次 `reset()` 设置。
- 原始 Genesis entity 暴露 `set_dofs_kp/set_dofs_kv`，项目后端 wrapper 则暴露 `set_dofs_gains`，注意所在层级。
- Batched getter 可能返回 subset-width tensor，reshape 使用 `-1`，不要直接用 `num_envs`。
- `gs.init(backend=cuda)` 会把 torch 默认设备进程级设为 CUDA；CPU generator 的 `torch.rand/randn` 必须显式指定 `device="cpu"`。

### 2026-10-02 基线

本机 GTX 1650 4GB，默认配置从 1 到 256 envs 约 50 steps/s（20 ms/step）。`scene.step()` 占约 17 ms，obs/control/reward tensor 操作合计约 1.1 ms。

保持 solver rate 不变，将 dt 0.02×2 substeps 调为 0.01×1，并启用 `gs.init(performance_mode=True)`（`VecEnvConfig.performance_mode`），在 256 envs 达到约 187 steps/s、0.7 GB VRAM，约 3.7×。静态数组模式下无运行时场景编辑，确定性不受影响。

测量工具为 `tools/bench_vec_throughput.py`，完整数据在 `outputs/benchmarks/vec_throughput_20261002/`。

### 2026-10-04 ManiSkill3 对比

同机 ManiSkill3 3.0.1 / SAPIEN 3.0.3 / PickCube-v1 为 13–24 steps/s；本项目 batched pick-cube 为 88–119 steps/s。ManiSkill3 从 1 到 256 envs 时单步耗时由 45 增至 77 ms。

该机 Windows 环境下，ManiSkill3 sim+render 在 Vulkan GPU 和 CPU render backend 下均出现段错误。其公开 `peak_vram` 只统计 torch allocation，不含 PhysX/renderer pool，因此公开高端 GPU/Linux 指标不能直接外推到本机。数据位于 `outputs/benchmarks/ms3_rebench_20261004/`。

仍存在的结构性差距：Genesis single-scene batching 是同质的，异构场景需要多进程 sharding；batched rendering 仍需 Madrona。

### 2026-10-04 profiler 与 A/B

`torch.profiler` 显示该 GPU 上是 launch/host-bound：wall time 约 7–12 ms/step，CUDA busy 约 2 ms。项目当时默认 `noslip_iterations=5` 时，`kernel_noslip` 占 CUDA busy 约 80%，但 GPU 在 launch 间空闲，因此减少 kernel busy 对 wall-clock 帮助很小。

将默认改为 Genesis 自身的 `noslip_iterations=0` 后，在 1/16/64/256 envs 的配对 A/B 中吞吐变化处于 ±10% 噪声范围；scene build/init 则提速 1.5–3.5×，因为每个进程需要 JIT 的 solver kernel 更少。

`Newton iterations=15`、`enable_self_collision=False`、`use_hibernation=True` 未带来可靠 wall-clock 收益，保留原默认值和可调参数。数据中心 GPU 可能转为 kernel-bound，需要重新测量。

该桌面 GPU 相隔 30 分钟的批次可有 ±60% 漂移，只信任背靠背配对比较；跨天绝对值仅作数量级参考。数据位于 `outputs/benchmarks/vec_throughput_20261004_ab/` 和 `outputs/benchmarks/profile_vec_step_20261004/`。

## 本机 CUDA overlay

本机执行 `uv sync` 或未加 `--no-sync` 的 `uv run` 后，需要重新应用 CUDA wheel overlay，否则 lockfile 中的 CPU torch 会覆盖 CUDA 版本。

当前可用方式是直接安装 Aliyun wheel URL：

```bash
uv pip install \
  "https://mirrors.aliyun.com/pytorch-wheels/cu128/torch-2.11.0%2Bcu128-cp313-cp313-win_amd64.whl" \
  "https://mirrors.aliyun.com/pytorch-wheels/cu128/torchvision-0.26.0%2Bcu128-cp313-cp313-win_amd64.whl"
```

该 mirror 的 cu128 index 没有 torch 2.13.0，按 index 解析会回落到 `+cpu`。`tools/install_torch.py` 在该 venv 上受无 pip module 和依赖混淆保护影响而不可用。安装后用 `torch.cuda.is_available()` 验证。

xuvdb 自 1.3.3 起直接从 PyPI 安装，不再需要 editable `../xuvdb` overlay。

## WFC 场景

- 坐标旋转必须一致：tile 的 `rotated_sockets` / `ROT_ARROWS` 为顺时针，`PrimBuilder._to_world` 也必须顺时针。曾错误翻转后者，导致 rot 90/270 时家具与 socket 不对齐；per-tile fit tests 用于回归。
- `counters_ok` 和 entry-flow presets 依赖 `neighbors_inside` 返回 `(direction, cell)` pairs，修改时保持该契约。
- `assets/furniture_cn.py::prim_mesh` 曾未应用 `prim.pos`，导致 GLB 和 `bake_layout` 的网格全部堆在原点；仅做数量测试无法发现。修复位置后同时覆盖 bake_layout 和 GLB。
- 小尺寸 cell 重装扮时，低于 `TileSpec.min_edge` 应告警；未知 tile 应报错，不能静默接受。

## ReplicaCAD / ManiSkill

### Batching 与资源限制

`ReplicaCADEnv` 的 `num_envs=1` 是保守限制。`build()` 本身未使用 num_envs，entity 也无 `envs_idx`；batched scene 会复制整套公寓。32 个同质 env 曾在 4GB GPU 上 OOM，单个 apt_0 的凸分解构建曾超过 15 分钟。解除限制之外，还需要构建缓存和每 GPU env 数上限。

Genesis single-scene batch 无法承载每个 env 不同的场景，异构需求使用多进程 sharding。插件 `datasets` 子包采用绝对导入，只在 `plugins/envs/maniskill/core` 加入 `sys.path` 后可按顶层 `genesis_maniskill` 导入，因此 `scenes/replica_cad_scene.py` 使用延迟导入。

### SDF 模式

`ReplicaCADSceneBuilder(config={...})` 支持 `static_mode="mesh"|"sdf"`、`sdf_voxel_size`、`sdf_band`、`sdf_cache_dir`、`sdf_ground="box"|"none"` 和 `sdf_visual`。

SDF 模式中 stage 和 STATIC mesh 离开碰撞场景并 bake 到 query-only `builder.static_sdf`，绝不进入 Newton contact path；DYNAMIC 对象和关节家具不变。地面 box 是 30×30×0.1 m、顶面 z=0 的 slab，不能复现楼梯，楼梯任务必须使用 mesh 模式。示例为 `plugins/envs/maniskill/examples/replica_cad_scene_sdf.py`。

### 2026-10-16 验收

apt_0、CPU、dt=0.01×1 substep：

- Mesh 冷构建 1251.7 s，主要耗时为 stage/statics 的 CoACD。
- Mesh 热构建 96–99 s，使用 `~/.cache/genesis/cvx/` 缓存。
- SDF 构建 92.3 s，包含 0.05 m SDF bake，约 830k active voxels。

当时 mesh 模式支撑异常：510 个 object-episodes 中 345 个穿过 non-convex stage 自由下落，final z 均值 −22.1，最差 −49.7。SDF 模式恢复到 slab 上的合理支撑，final z 均值 +0.16，5/510 次穿透。

### 2026-10-18 双重旋转根因

穿透不是缺 contact，而是坐标系双重旋转：

- Genesis glTF import 后的 mesh geometry 已经是 Z-up，GLB node transform 包含 habitat→Z-up 归一化。
- `habitat_pose_to_genesis` 当时从 ManiSkill 移植了左乘 RotX(+90°)，即 `S⊗q`。
- 该姿态与已旋转几何组合后，整套公寓再绕世界 x 轴倾斜 90°，13 m 轴变为竖直方向，3 m 高度轴变为水平方向。
- 对象按共轭平移生成，却处于倾斜壳体内；重力沿水平 habitat 轴作用，对象从 stage 末端滑出。Broadphase AABB 不重叠，因此 literally 0 contacts；曾探到 box-bottom SDF 穿透 −5 cm 仍无 contact。

修复：Genesis 加载实体使用共轭 `S⊗q⊗S⁻¹`，平移仍为 `S·t`。SDF bake 路径处理的是 RAW trimesh habitat-frame vertices，继续通过 `habitat_pose_to_bake` 左乘，原路径一直正确。

修复后，box 从 apt_0 地板上方 0.3 m 落下，稳定于 z=0.030，有 4 个向上法向的稳定 contact。

### 修复后验收与残留问题

相同 harness，broad-phase `multiplier_collision_broad_phase=64`、`max_collision_pairs=1024`：

- Mesh @ substeps=1：两阶段分别 5/510、6/510 穿透，final z 均值 −0.21/−0.05。
- 剩余 faller 是约 1 cm 厚的 `frl_apartment_choppingboard_02-54`。下落约 0.25 m 后以约 2 m/s 到达，每个 0.01 s step 走 2 cm；impact contacts 会触发（探到 8 contacts、penetration 约 1.5 cm、stored normal `[0,0,−1]`），但未使其减速。这是 impact-handling 边界情况，不是 missing-contact。
- 新增 `ReplicaCADEnv(sim_substeps=N)`，不改变 control dt。
- Mesh @ substeps=4：两个阶段均 0/510 穿透，final z 均值 +0.36/+0.38，无 NaN/runaway。
- SDF @ substeps=4 曾在每回合约产生 1 对 spawn-overlap movable pair，导致 xy_runaways 5/5、z 最高 11 m；与坐标修复无关，SDF 模式保持 substeps=1。
- SDF 的 slab 语义与 mesh 的家具支撑语义不同，final z 不应直接视为等价。

诊断脚本：`outputs/repro_v3.py`、`outputs/probe_board.py`、`outputs/probe_board_s4.py`、`outputs/which_fall.py`。约 120-entity 公寓会超过默认 broad/narrow phase 预算；全强度随机动作即使提高预算也会淹没 broad-phase buffer，扰动应保持温和。

`PickPlaceTask` 指向 `env.objects[0]`，而该对象是 STATIC furniture，因此 ReplicaCAD 上其 success flag 无意义；抓取成功率仍需 OMPL/RL 策略评估。

## Sparse VDB / xuvdb

- torch↔xuvdb 转换经过 dense numpy。xuvdb `to_dense` 返回 tight ACTIVE bbox `(dense, ijk_min)`，原点可能为负；`from_xuvdb` 将 torch domain 向上取整到 block 倍数。
- `xuvdb.read_vdb` 返回 grid list，不是单个 grid。
- 薄墙只有 1–2 voxel 厚时，trilinear sampling 可能把负内部插值掉；符号检查应 census leaf values，不能依赖随机线性采样。
- xuvdb host `VdbGrid.sample_linear/nearest/quadratic` 曾将 batched input 截断到第一个点。项目的 `XuvdbVolume.sample_*` 已改为 batch-aware：单点走 host path，批量走 kernel-side `GpuVolume.sample`，无法 pack 的 grid（例如 f64 ShapeKernel bridge）使用 per-point host fallback。不要直接用原始 host API 处理 batch。
- `RandomizedRoomSDF` 通过同一 kernel-side 路径查询；回归测试位于 `tests/vdb/test_xuvdb_interop.py`。
- ShapeKernel 在 mm world 中构造，union 后 `rescale_grid(1e-3)`；values、voxel_size、origin、background 均线性缩放。
- 绳缆（`rope_xpbd.py`）：`XuvdbSdfField` 每子步经 numpy 进出 xuvdb kernel（host 往返）；碰撞 margin 应保持在窄带半宽（band×voxel）内，带外点法向为零向量、投影自动跳过。初始形状不得与场相交——深埋粒子会被单步投影猛烈弹出。

### XPBD 绳缆性能（2026-11，本机 GTX 1650）

50 粒子绳、8 substeps × 4 Jacobi 迭代、含逐步诊断采样：

| 后端 | 设备 | 每步耗时 |
|---|---|---|
| 解析场 | CPU | ~11 ms |
| 解析场 | CUDA | ~45 ms |
| xuvdb 烘场 (voxel 4mm, 1.3M active voxels) | CPU + quadrants x64 | ~19 ms |

CUDA 慢于 CPU 的原因：每步 ~700 个小 kernel 发射、GTX 1650 + WDDM 每次 ~60–100µs，launch 开销主导；xuvdb 采样本身在 host 侧（numpy API），CPU 绳零拷贝衔接。规模上 CUDA 的路径：批量绳（B×N 摊薄开销）或把整个子步循环融合成 quadrants kernel + kernel graph（genesis 1.4.x solver 的做法）。

## Grid solver / CFD / nozzle

### Quadrants 1.3

- Kernel 内不接受 field alias，例如先 `x = self._field` 再 `x[i]`；直接引用 field。
- 不能 autodiff host-precomputed constant fields，材料参数需 inline 到 kernel，参考 `joule_heating._heat_step_*`。
- Runtime `if` 中不要使用 return。
- Source-coupling backward path 仍受上游 quadrants AD 问题阻塞，见 `scripts/quadrants_issue_thermal_source_autodiff.md`。

### CFD coupling

- 压力方程使用比压 `p/ρ`，压头是 `p/g`，不是 `p/(ρg)`。
- 两个 backend 的 autodiff hooks 都是 no-op。
- Immersed obstacle 必须避开 `x=0/x=Lx` 面。
- `add_obstacle(..., track=pose_fn)` 每个 substep 重新 rasterize，属于单向耦合。
- Genesis 测试保持每进程一次 `gs.init`；同一文件中的 Genesis 测试应放在同模块运行。

### Nozzle coupling

准稳态 nozzle 在 `p_back>=p_c` 时 mdot 可突降到零，接口必须双向 slew-limit：`backpressure_max_rate_pa_s` 和 `inlet_mdot_slew_kg_s2`，否则会在 blocked/choked 间 limit-cycle。

高温超声速射流由动量主导且出口压力匹配，冷流或低压力比配置更容易产生明显 3D→1D backpressure 信号。3D step 受出口射流速度 CFL 限制，通常要求 `u_e*dt/h ≲ 0.5`。

## 模拟设备与资产

- SharpaHand 的 vendored URDF 需要先将 `package://` mesh path 改写为绝对路径。
- Genesis 合并后，指尖 link 位于 `*_DP` distal-phalanx link，不再使用原独立 fingertip 名称。
- Articulation 自动标注中，低置信度、验证失败和 verifier 异常分别进入 review/quarantine，不能静默接受。Genesis 相邻 link 默认无 self-collision，因此镜像 hinge-side 错误需要显式几何穿透检查才能发现。
- `result_to_urdf` 输出 placeholder masses，需在 `scene.build()` 后调用 `set_mass()`；要交付进对象库改用 `export_package`（凸包碰撞 + 凸包体积×密度的真实 COM/完整惯量 + 按关节类别有界的非零 effort/velocity，写盘前自检过核心 `read_urdf` 静态门）。
- CoACD（coacd 1.0.14）拿到非流形/非闭合网格会先 remesh（实测一个杯子被拆到 16 万三角形，跑数分钟不出结果且无超时参数）：调用前必须过 `check_mesh`，并经 `world_authoring.isolation.run_isolated` 放到子进程加墙钟硬超时（`decompose_convex` 默认 120 s，超时杀子进程并抛 `DecompositionError`）。

## 非凸 mesh 接触排查（2026-10-20）

探针 `outputs/probe_nonconvex_contact.py`（CPU、genesis-world 1.4.5）：box/sphere 落到 `convexify=False` 的支撑 mesh 上，追踪 z/速度/接触。结论：非凸接触在两类场景会"从底部穿出"，凸碰撞体（box primitive 拼装）对照全部正常。

> 记录基于 genesis-world 1.4.5；1.4.6 changelog 提到「非凸碰撞检测提速」与多项接触修复
> （#3604 对称支撑面接触剪枝、#3612/#3539/#3541 MPR/GJK 接触放置），未重跑本探针，
> 结论在 1.4.6 上可能变化。

### 机制一：薄板 + 冲击步长 > 板厚 → tunneling

box 以 v 落到厚度 T 的非凸薄板上，若 `v*dt > T`，box 顶点一步从板上方跳到板下方外部，SDF 读数为正、接触永久丢失，直接穿透。2 cm 桌面、3 m/s、dt=0.01（每步 3 cm）必穿；4 cm 板同速度不穿；2 cm 板速度降到 2.1 m/s 不穿；**substeps=4 修复**（每步 0.75 cm）。凸 box-box 路径（EPA 形状级穿透）同条件能拉回。与 ReplicaCAD choppingboard 记录一致（1 cm 板、2 m/s、normal `[0,0,-1]` 不减速；substeps=4 后 0/510 穿透）。

### 机制二：vertex-SDF 采样 miss 窄支撑

非凸接触只生成"A 的顶点 vs B 的 SDF"，没有面-面/边-面路径。box 底面比支撑特征窄棱/薄壁顶/齿顶宽时，底面顶点全部悬空在支撑外 → 零向上接触 → 穿透（trace 里法向只剩刮侧棱的水平分量 `(+1,0,0)`）。壁厚扫描 2–10 cm 同样坠落；同样几何换 box primitive 拼装的凸碰撞体，box 稳定停在 2 cm 壁顶上。厚平板、坑底、凸台边缘、球在坑缘不受影响（顶点能命中支撑面）。

### 稳定性问题：concave groove 内法向全水平

box 卡入细齿谷（谷宽 4 cm）后 4 个接触法向 z 分量全为 0（两侧齿壁），垂直支撑完全靠摩擦，`|v|≈0.2` 持续振荡不衰减。粗 SDF（谷被糊平）反而稳定停在齿顶。

### 缓解

- 控制 `v*dt ≲ 板厚/2`（加 substeps，与 ReplicaCAD `sim_substeps=4` 一致）；
- 薄板/窄棱场景不要用非凸 mesh 做碰撞体（凸分解、加厚，或改用凸 primitive 拼装）；
- 避免让物体静止在凹谷/窄棱上（摩擦极限环抖动）。

## AM-Bench 移植排障（2026-11-26，genesis-world 1.5.0）

FA-Hexa（ambench hex_scorpion URDF）+ 全原语世界包移植中实测：

- **URDF 惯性三角不等式**：上游 base_link `ixx=iyy=0.198, izz=0.46`
  违反 `A+B>=C`，Genesis 编译直接拒绝（"use balanceinertia"）。
  底座运动学钉住时惯性无行为语义，镜像期 isotropic 修正即可
  （`tools/ambench_assets.py::_balance_base_inertia`）。
- **Genesis freejoint qpos 四元组 = wxyz**（set/get 同序，
  `.tmp/probe_quat.py` 实测）：与 MuJoCo 文档序不同，写冻结 qpos 时
  四元组务必 `[w,x,y,z]`；`[0,0,0,1]` 会被读成 180° z 旋。
- **URDF 参考 FK 与 Genesis legacy 解析器约定不一致**：同一组关节角，
  自实现 URDF FK（axis/origin 复合）与引擎实际 tcp 在 x 向差可达
  0.5 m（z 向一致）——推测轴符号/复合序差异，逐假设（翻转各轴符号
  全组合）拟合仍残差 0.8 m。**对策**：运行时在零位姿用引擎自身
  读数标定 6x4 雅可比（每关节 ±0.02 rad 扰动读 tcp），DLS 伺服
  完全绕开约定问题（`EfeAmbenchTask._calibrate_jacobian`）。
- **`float32` 关节位形存储**：set_qpos(0.45) 读回 0.44999999，
  阈值判据需留 1e-6 余量，否则 `>=` 边界永不满足。
- **世界实体缓冲就绪时序**：reset 稳定化阶段（composer 前 10 步）内
  世界实体 get_qpos 可能返回空向量（bind 延后），逐步机构操作
  （钉住/附着/判据自由体读取）需长度守卫，首个 backend step 后恢复。
- **wrapped entity 能力差异**：`GenesisEntityBackend` 无 `get_link`/
  `get_qvel`；判据读自由体走 qpos/qvel 切片（qvel 经原生实体
  `get_dofs_velocity` 回退），静态体（socket/wall）直接读 meta 冻结位姿。

## PhysX↔Genesis 保真桥接手册（2026-12-02，LabUtopia 收官整理）

Isaac Sim/Lab 系套件（PhysX）迁 Genesis 的通用桥接知识。每条都有实测出处；
新套件先查此表，避免重复交"首次发现税"。

### 驱动刚度拟合（PhysX 约束式驱动 → Genesis 软约束 PD）

- PhysX 关节驱动是约束式求解，**有效刚度远高于标称 kp**：同取 USD 标称
  kp400/kv80 时 Genesis 静态下垂 joint2 约 0.1 rad、TCP 偏 4 cm，oracle 抓取
  全落空。拟合值：臂 kp3000/kv200（FK 已与 NVIDIA franka.usd 逐点核对一致，
  拟合只针对跟踪刚度）。
- **手指不要随臂加硬**：夹持力"刚度×宽度误差"语义是 oracle 抓取的一部分，
  保持 USD 标称 400/80。kp1200 实测在抓取瞬间把锥形瓶/烧杯挤出（锥面把
  法向力转成排出分量），比 400 更差。
- 代价与边界：线性 PD 无法复现 PhysX"静态硬、受载柔"的非线性——kp3000 的
  臂拉动比 Isaac 暴力约一个量级，持续握持类任务（倾倒保持、抽屉/把手拉动）
  因此系统性偏难；这是该类失败的背景条件，不是判据/世界错误。
- `gravity_compensation` 挂在 material 上，而 `gs.morphs.URDF` 不收
  `material=`（1.5.0 实测拒绝）——URDF 机器人**无法开重力补偿**；需要
  "低 kp + 重力补偿"路线时只能换 MJCF 机器人。

### 碰撞近似映射（USD MeshCollisionAPI → MJCF）

按 USD 逐 mesh 忠实映射，不要一刀切：

- `convexDecomposition` → coacd 分解。参数：threshold 0.05、max_hull 12、
  `preprocess_resolution=25`（默认 50 会把薄壁玻璃器重网格化成 14 万三角形、
  MCTS 跑死），先合并重复顶点（STL 逐面存顶点且非水密）。烧杯 3408 面约
  2.5 min/个，结果按 `__col*.stl` 缓存。**单凸包会填平烧杯杯口**，夹爪无法
  钩住杯沿、保持段沿斜面滑脱（shake 实测）——可抓取凹腔体必须分解。
- `convexHull`/缺省 → 单凸包。
- **无 `CollisionAPI` → 视觉专用**（contype=0），不是"默认碰撞"。Isaac 资产
  大量外壳板（instrument 8 块、DryingBox 面板、lab_015 楼壳 698 网格、
  lab_003 桌子 108/109 块）都是纯视觉；给它们碰撞会把按钮/烧杯顶飞（press
  实测）。提取器需逐 mesh 记录该标志（`mesh_collides`）。
- 薄板静态件（厚度 <1 mm）凸包退化：用薄盒近似。注意 trimesh 5.2.0
  `creation.box(extents=...)`——`extent=` 被静默吞掉返回 1 m³ 单位盒
  （曾造出 33 个幻影碰撞盒，顶 0.82 m 罩住工作区）。
- 环境外壳（整栋楼/房间壳）即使 USD 有碰撞也列视觉专用，凸包化会填实
  工作区（`_VISUAL_ONLY_STATICS`）。

### 接触模型：已知引擎极限

- Genesis 刚体接触=点接触+**无扭转摩擦**（geom friction 扭转分量 0.05→0.1
  轨迹逐字节不变）+默认软 solref（约 20 ms 时间常数）；PhysX=多点流形+
  扭转摩擦+约束刚性。
- 失败模式：**持续握持在重力矩下旋转滑脱**。20 g 烧杯倾倒 124° 后保持段，
  6 个触点仍在约 20 步内从指间旋出（turned 124°→160° 后跌落）；抽屉把手
  拉动中滑脱（手达把手 1.2 cm 仍 moved=0）。静力学估算摩擦裕量充足但
  接触微弹跳使摩擦间歇失效——软接触+刚性臂的组合固有。
- 已证无效：指尖 kp↑（抓取瞬间弹出锥面物体）、扭转摩擦系数（不实现）、
  质量钳制（与 authored 质量无关）、solref 0.004 硬化（仅多撑约 100 步）。
- **分诊规则**：判据要求 >1 s 持续握持且负载有重力矩/拉动分量时，预期
  引擎极限，早记录 partial（AM-Bench 3/9、LabUtopia 6/9 先例），不要在
  增益/摩擦参数上消耗超过一轮对照实验。

### USD 离线解析陷阱

- **payload 引用离线不可解析**（omniverse-content-production S3）时
  `ComputeLocalToWorldTransform` 退化为单位阵，但本地 xform ops 仍在——
  用本地 ops 逐 op 组合（`_compose_local_ops`）；Cabinet 曾因此落在
  11.5 m 外（delta 数学混了两种"authored"约定）。
- Gf 矩阵行主序、平移在第 3 行；提取器统一转置为列向量约定，手写读取时
  极易拿错（`m[3][:3]` vs `m[:3,3]`）。
- 刚性子树下的孤儿网格（heat_device 的 plat、按钮底座的 Cube、DryingBox
  的 panel）不随 body 走，要逐 prim 补静态件，否则按钮悬空跌落。
- 摆放写自由关节时：Genesis freejoint qpos=**质心（CoM）位姿**，
  `get_links_pos`=body 原点（xpos），两者差 `R@com_body`；写 prim 原点
  必须加 CoM 偏移，否则物体弹飞。
- URDF fixed 连杆被合并（panda_hand/link8 并入 panda_link7）：判据 bbox
  需补 merged body 条目；TCP=link7+0.2104（0.107 link8+0.1034 tool_center）。
- `gs.init` 每进程一次；slow 测试一进程一套件、多 load_task 共进程可行
  （后端逐个 destroy）。

### oracle 失败分诊流程（按序排查，每层都有实测签名）

1. **尽早跑 oracle 门**（世界糙也要跑），先把失败分类：系统性 bug vs
   引擎极限；后者直接记录，不进入参数试验。
2. 逐 family 探针：回放 oracle 行，每 N 步打印 tcp/物体位姿/规则值
   （`.tmp/probe_labutopia_replay.py` 模式）。
3. 按序定位：摆放位姿 → 碰撞几何（幻影/缺失/近似错误）→ 控制跟踪
   （TCP vs FK）→ 接触保持（`entity.get_contacts()` dump 触点/法向）→
   判据语义（与上游逐字核对）。
4. 签名速查：**settle 期弹飞**=穿透弹出（碰撞重叠）；**缓慢旋出/滑脱**=
   接触保持极限；**从未到达**=控制/摆放；**到达但 verdict 不变**=判据语义
   或阈值（含 float32 存储余量，见 AM-Bench 节）。
5. pytest `-q` 会捕获 print（失败才回吐）；管道 `| tail` 的退出码是 tail
   的——判结果看退出码要用 `${PIPESTATUS[0]}` 或直接写日志文件。Genesis
   在 Windows 关闭时的 logging error 是噪声，不是测试失败。

### 工具链陷阱

- coacd 前必须合并重复顶点；薄壁非流形网格在 res 50 下病态耗时。
- 大资产在 E: 盘（junction 透明）；`.usdvenv`（usd-core）被清理后需重建：
  `uv venv .usdvenv && uv pip install -p .usdvenv/Scripts/python.exe usd-core trimesh scipy`。
- 并行会话可能重构目录（tools→packages/efe-import）：动手前先
  `git status`+确认文件真实位置；shim 文件（如 tools/labutopia_worlds.py）
  只是入口，真身在 packages。

## quadrants 1.4.0 每场景内存累积（2026-12-03，sparse_mpm 测试分目录的起因）

症状：win32 上同一进程内反复 `gs.Scene()` + `build()` + `destroy()` 后，
pyglet 建窗在 `CreateWindowExW` 里访问违例 / 0xc000001d，崩溃点不固定
（14~35 个场景不等）。探针（psutil RSS + GetGuiResources）显示 GDI/USER
句柄为 0，RSS 随场景数单调上涨不回落——不是 GL 句柄泄漏，是内存耗尽
导致窗口创建失败。

实测（GTX 1650 机，CPU 后端，f64）：

- 裸 `gs.Scene`（无实体）create/destroy 循环：RSS 平稳（约 +0 MB/场景）。
- genesis 自带 rigid 实体场景：平稳；genesis 密集 MPM 场景：约 +10 MB/场景。
- thermal 插件（data_oriented 方法 kernel，kernel 较小）：约 +5 MB/场景。
- sparse_mpm 插件（21 个含 SVD 内联的大型 data_oriented 方法 kernel）：
  约 +85 MB/场景，与 `max_leaves_per_env` 无关（叶池 14.7 MB 降到 3.7 MB
  泄漏不变）；`fastcache=True` 不能跨 solver 实例去重。
- 纯 `qd.field` 分配（无场景）：`del` + `gc.collect()` 后 RSS 仍按字段
  字节数精确上涨——quadrants 1.4.0 的字段内存不随对象回收。

结论：每场景编译/字段内存在进程内累积，体量随 kernel 规模 × 实例数
增长；genesis 的模块级 kernel + 冻结结构体参数（MPMState/MPMInfo）能跨
实例共享编译产物，data_oriented 方法 kernel 不能。崩溃阈值约为进程 RSS
2.5 GB 量级（随机器余量漂移）。

应对（sparse_mpm 测试即按此组织）：

- 每个测试目录的场景总数压到 ~15 个稀疏场景以下（RSS 预算 ~2 GB）；
  场景数多的套件拆成多个白名单目录，分进程运行
  （tests / tests_parity / tests_grad）。
- 同一测试内的多次前向 rollout 复用同一场景（set_state -> step -> 读），
  不要每次新建场景。
- 测试场景的求解器字段按需取小（叶池、网格密度、MPMOptions 域收紧），
  但注意这对 kernel 编译内存无效，只省字段部分。
- 根治方向：sparse_mpm 的 kernel 迁移为 genesis MPM 的模块级 + 冻结
  结构体参数架构（未做，见插件 README Roadmap）。
