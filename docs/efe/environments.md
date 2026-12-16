# 探针环境归档

本文归档 EFE 迁移期间使用的 Python 环境：每个 venv 的用途、关键版本、使用它的工具、现在是否还需要、以及如何从上游镜像重建。这里只记录**关键 pin 和重建入口**，不做 `pip freeze`；完整传递依赖以镜像 `requirements.txt` / 轮包为准。

> **2026-11-27 已执行清理**：删除 11 个纯导出探针（abc/ab/bg/djx/hb/kg/lmx/ms/pd/rw/usd），回收 **8.17 GB**。当前保留 `.venv`、`.ofovenv`、`.dhxvenv`、`.esevenv` 和与 EFE 无关的 `.pdfvenv`。下表保留删除前的归档信息，供以后按需重建。

## 1. 总览

仓库里有两类环境：

- 运行时/构建环境：`.venv`，Python 3.13，`genesis-world==1.5.1`、`quadrants==1.5.0`、`mujoco==3.10.0`。这是唯一需要长期保留的项目环境。
- 迁移探针环境：14 个，合计约 **10.5 GB**。它们在编译期复现上游栈、导出世界包，或在 Phase 2 跑官方裁判；运行编译后的任务不需要它们。

另有 `.pdfvenv`（约 0.10 GB，文档 PDF 构建，和 EFE 无关）。

| venv | Python | 大小 | 关键 pin | 用途 | 现在是否必需 |
|---|---:|---:|---|---|---|
| `.venv` | 3.13 | — | genesis-world 1.5.1 / quadrants 1.5.0 / mujoco 3.10.0 | 项目运行时、测试、编译工具 | **必需** |
| `.abcvenv` | 3.12 | 0.08 GB | mujoco 3.6.0 / numpy 2.5.5 / trimesh 5.2.1 | 通用 MuJoCo 探针：ABC probe、RoboWits/RoboARC/Playground/DexToolBench 世界导出 | 仅重导世界时 |
| `.abvenv` | 3.11 | 0.70 GB | mujoco 3.3.0 / numpy 2.4.6 / scipy 1.17.1 / trimesh 5.1.1 | AutoBio 世界导出 | 仅重导世界时 |
| `.bgvenv` | 3.12 | 0.24 GB | mujoco 3.8.1 / numpy 2.2.6 / scipy 1.17.1 / onnxruntime 1.28 | BiGym 2.0 世界导出 | 仅重导世界时 |
| `.dhxvenv` | 3.12 | 0.18 GB | mujoco 3.4.0 / numpy 2.3.5 / scipy 1.16.3 | DexHand 世界导出 + **Phase 2 官方裁判** | **可选**：仅官方裁判/重导时需要（29 条真判据；缺失回退 nop-safe） |
| `.djxvenv` | 3.12 | 0.44 GB | mujoco 3.4.0 / numpy 1.26.4 / gymnasium 1.4.0 | DexJoCo 世界导出 | 仅重导世界时 |
| `.esevenv` | 3.12 | 0.76 GB | mujoco 3.8.1 / numpy 2.2.6 / embodied_safety_exam 0.5.6 | ESE 世界导出 + 工具/测试侧官方裁判 | **可选**：仅用 ESE 工具桥时 |
| `.hbvenv` | 3.11 | 0.42 GB | mujoco 3.3.7 / dm_control 1.0.34 / humanoid_bench 0.2 / numpy 1.26.4 / gymnasium 0.29.1 | HumanoidBench 世界导出 | 仅重导世界时 |
| `.kgvenv` | 3.12 | 0.49 GB | mujoco 3.3.7 / numpy 1.26.4 / gymnasium / opencv-headless | KinDER 世界导出 | 仅重导世界时 |
| `.lmxvenv` | 3.10 | 1.19 GB | mujoco 3.2.6 / robosuite 1.4.0 / numpy 1.22.4 / scipy 1.10.1 / gym 0.25.2 | LIBERO-MAX 编译期 BDDL/初态探针 | 仅重跑 probe 时 |
| `.msvenv` | 3.11 | 1.35 GB | mujoco 3.5.0 / torch 2.15.0 / numpy 2.4.6 | MoLMoSpaces 世界导出 | 仅重导世界时 |
| `.ofovenv` | 3.12 | 1.32 GB | mujoco 3.3.7 / torch 2.8.0 / numpy 2.2.6 | Olympics-Fun 世界导出 + **Phase 2 官方裁判** | **可选**：仅官方裁判/重导时需要（79 条真判据；缺失回退 nop-safe） |
| `.pdvenv` | 3.12 | 1.72 GB | mani_skill 3.0.1 / sapien 3.0.3 / mujoco 3.5.0 / torch 2.15.0 / numpy 2.0.2 | PandaDyn 场景转储 | 仅重导世界时 |
| `.rwvenv` | 3.11 | 1.31 GB | sapien 3.0.0b1 / torch 2.15.0 / numpy 2.0.2 | RoboTwin-2 场景转储 | 仅重导世界时 |
| `.usdvenv` | 3.12 | 0.25 GB | usd-core 26.11 / numpy 2.5.5 / scipy 1.18.1 / trimesh 5.2.2 | USD 解析：LabUtopia / ManiGuard / RoboLab / RoboDojo / YAMLab | 仅重导世界/补 USD 资产时 |

## 2. 为什么每个环境里几乎都有 MuJoCo

不是“每个环境都有”，而是“每个 **MuJoCo 系上游探针**都有”：

- 12 个迁移 venv 带 `mujoco`，版本从 3.2.6 到 3.8.1 不等；`.rwvenv`、`.usdvenv` 没有 MuJoCo（前者是 SAPIEN，后者只做 USD）。
- 主 `.venv` 的 `mujoco==3.10.0` 是 `genesis-world==1.5.1` 的依赖，和探针版本不是一回事，不能删。
- 上游套件把 MuJoCo 版本当作事实源的一部分：状态哈希、`MjModel` 数组布局、执行器参数、`MjSpec` 行为都会随版本变化。探针 venv 的目的就是“用上游当时的 MuJoCo 复现上游当时的模型”。
- MuJoCo 轮本身不是主要磁盘开销；大的是 `torch`、SAPIEN、USD、onnxruntime。`.abcvenv` 只有 80 MB，`.pdvenv`/`.rwvenv` 才是 1.3–1.7 GB。

版本分布如下，这也直接解释了为什么不能合并成一个环境：

| MuJoCo | venv |
|---|---|
| 3.2.6 | `.lmxvenv` |
| 3.3.0 | `.abvenv` |
| 3.3.7 | `.hbvenv`、`.kgvenv`、`.ofovenv` |
| 3.4.0 | `.dhxvenv`、`.djxvenv` |
| 3.5.0 | `.msvenv`、`.pdvenv` |
| 3.6.0 | `.abcvenv` |
| 3.8.1 | `.bgvenv`、`.esevenv` |
| 3.10.0 | `.venv`（genesis-world 依赖） |
| 无 | `.rwvenv`、`.usdvenv` |

## 3. 能不能合成一个环境

**不能把 14 个探针合成一个可用的上游复现环境。** 不是磁盘或安装量的问题，而是硬冲突：

- **Python**：`.lmxvenv` 是 3.10（robosuite 1.4.0 / LIBERO-PRO 的上游栈），`.abvenv`/`.hbvenv`/`.msvenv`/`.rwvenv` 是 3.11，其余是 3.12。一个 venv 只能有一个 Python 小版本。
- **MuJoCo**：7 个探针版本 + 主环境的 3.10；上游状态哈希和模型数组按版本计算，不能拿 3.8 去复现 3.2 的冻结实例。
- **NumPy ABI**：1.22.4 / 1.26.4 / 2.0.2 / 2.2.6 / 2.3.5 / 2.4.6 / 2.5.5 混用；带编译扩展的包（onnxruntime、opencv、torch、SAPIEN）对 NumPy ABI 很敏感。
- **SAPIEN**：`.rwvenv` 必须用 3.0.0b1（与镜像同版），`.pdvenv` 用 3.0.3；Windows 轮不能在同一环境里并存。
- **Gym / Gymnasium**：HumanoidBench 固定 `gymnasium==0.29.1`，BiGym/KinDER 用 1.x；API 和 reset 语义不同。
- **robosuite**：`.lmxvenv` 的 robosuite 1.4.0 需要就地改 `macros.py`（`MUJOCO_GPU_RENDERING=False`）和复制 `mujoco.dll`，这部分不能靠 hardlink 共享。

即使按 Python 版本分组也合不干净：3.11 组里 `.abvenv`（mujoco 3.3.0 / numpy 2.4.6）、`.hbvenv`（mujoco 3.3.7 / numpy 1.26.4 / gym 0.29）、`.msvenv`（mujoco 3.5 / torch 2.15）、`.rwvenv`（SAPIEN 3.0.0b1）仍然互相冲突；3.12 组里 MuJoCo 3.3.7/3.4/3.5/3.6/3.8 与 NumPy 1.26/2.0/2.2/2.3/2.5 也无法统一。

### 正确的心智模型

- **运行编译后的 EFE 任务**：只需要 `.venv`。世界包已经是 MJCF + qpos/qvel + meta，运行时不需要任何上游探针。
- **重导世界 / 重跑上游 probe**：按套件临时建一个 pin 住的探针 venv，导出完就删；这是“构建工具”，不是“运行依赖”。
- **想要官方裁判**：按需保留或重建 `.ofovenv` / `.dhxvenv`（可选）；这两个是运行时会由 `runtime/efe_judge.py` 拉起的 venv。`.esevenv` 只服务 ESE 工具/测试侧，不影响运行时任务。

如果只是嫌目录多，推荐保留：

1. `.venv`（唯一必需）；
2. `.ofovenv` + `.dhxvenv`（**可选**：仅当需要 108 条 Phase 2 官方 verdict 时保留；删除后任务自动回退 nop-safe False 并在每进程首次 reset 告警一次，不会报错，需要时按 §4 重建）；
3. `.esevenv`（**可选**：仅 ESE 工具/测试桥需要）；
4. 其余纯导出探针（含 `.usdvenv`）按需重建，不长期保留。

2026-11-27 已删除 11 个纯导出探针；2026-12-16 起 `.ofovenv` / `.dhxvenv` 也明确降为可选：`tests/efe/test_judge_phase2.py` 按套件独立 skip（互不连带），缺失回退由 `tests/efe/test_frozen_state_unit.py` 锁定。

`.esevenv` 只影响 ESE 工具/测试侧（`judge_strategy` / `verify_record`），不影响运行时 72 条 ESE 任务——它们本来就是 nop-safe。若不做 ESE 工具桥，可以一并删除。

### 可回收空间

| 方案 | 删除 | 回收 |
|---|---|---:|
| 只保留运行时 | 14 个迁移 venv | 约 10.5 GB |
| 保留官方裁判 / ESE 工具 | 11 个纯导出探针（abc/ab/bg/djx/hb/kg/lmx/ms/pd/rw/usd；不含 `.esevenv`） | 约 8.2 GB |
| 只清理文档 PDF | `.pdfvenv` | 约 0.10 GB |

上表第二行已于 2026-11-27 执行，实测回收 8.17 GB；`.pdfvenv` 未动。

实际删除前建议先确认没有正在跑的导出/裁判任务；删除后世界包仍在 `assets/`，不会影响已编译任务的 nop/smoke 测试（它们只依赖资产，不依赖探针 venv）。

## 4. 重建入口

通用做法：

```powershell
uv venv --python 3.12 .abcvenv
uv pip install --python .abcvenv\Scripts\python.exe mujoco==3.6.0 numpy==2.5.5 trimesh==5.2.1
.\abcvenv\Scripts\python.exe tools\abc_probe.py --all
```

每个探针的重建事实源如下。**优先使用镜像里的 `requirements.txt` 和对应工具头注释**；下表只列关键 pin 和入口，不复制完整依赖树。

| venv | 上游事实源 | 重建 / 使用入口 |
|---|---|---|
| `.abcvenv` | ABC Sim 镜像 + `tools/abc_probe.py` 头注释 | `tools/abc_probe.py`、`tools/rw_worlds.py`、`tools/ra_worlds.py`、`tools/pg_worlds.py`、`tools/dtb_worlds.py` |
| `.abvenv` | `images/autobio/requirements.txt` + AutoBio 检出 | `tools/autobio_worlds.py --all` |
| `.bgvenv` | `images/bigym2/requirements.txt` + `img_parts_bigym2-*` | `tools/bigym2_worlds.py --all` |
| `.dhxvenv` | `images/dexhand/requirements.txt` | `tools/dexhand_worlds.py --all`；`tools/efe_judge/dexhand_server.py` |
| `.djxvenv` | `images/dexjoco/requirements.txt` | `tools/djx_worlds.py --all` |
| `.esevenv` | `images/ese/requirements.txt` + 镜像内 `embodied_safety_exam-0.5.6` 轮 | `tools/ese_worlds.py --all`；`tools/efe_judge/ese_server.py` |
| `.hbvenv` | patched `humanoid-bench-git` + `mujoco/dm_control` pin | `tools/hb_worlds.py --all` |
| `.kgvenv` | `img_parts_kinder-0.1.6` / `kinder_base_root` | `tools/kinder_worlds.py --all` |
| `.lmxvenv` | `images/libero-max/requirements.txt` + `tools/setup_lmx_probe_venv.py` | `uv venv --python 3.10 .lmxvenv` → `uv pip install -r ...` → `uv run python tools/setup_lmx_probe_venv.py` → `tools/liberomax_probe.py --all` |
| `.msvenv` | `img_parts_molmospaces-0.2.5` + molmo-spaces 0.2.9 | `tools/molmospaces_worlds.py --all` |
| `.ofovenv` | `images/embodied-olympics-fun/requirements.txt` + 两个 olympics 镜像根 | `tools/olympics_worlds.py --all`；`tools/efe_judge/olympics_server.py` |
| `.pdvenv` | `img_parts_pandadyn-0.2.0` + ManiSkill 3.0.1 / SAPIEN 3.0.3 | `tools/pandadyn_worlds.py --all` |
| `.rwvenv` | `img_parts_robotwin-0.1.2` + SAPIEN 3.0.0b1 + `tools/robotwin2_stubs` | `tools/robotwin2_worlds.py --all`；运行前设 `VR_PATHREG_OVERRIDE` |
| `.usdvenv` | `usd-core==26.11` + numpy/scipy/trimesh/fast_simplification | `tools/labutopia_worlds.py`、`tools/maniguard_robot.py`、`tools/robolab_worlds.py`、`tools/robodojo_worlds.py`、`tools/yamlab_worlds.py` |

### 重建注意事项

- **不要把 `uv` 缓存放在 C 盘**。默认缓存目录会导致跨盘复制；建议：

  ```powershell
  $env:UV_CACHE_DIR = 'D:\uv-cache'
  $env:UV_LINK_MODE = 'hardlink'
  ```

  `.lmxvenv` 例外：`tools/setup_lmx_probe_venv.py` 会就地改 `robosuite/macros.py`，共享 hardlink 会污染缓存，保留 copy 模式。
- **SAPIEN 导出前设 `VR_PATHREG_OVERRIDE`**（`tools/robotwin2_worlds.py:boot()` 已内建）。svulkan2 静态链接 OpenVR，`SapienRenderer()` 会经 SteamVR 路径注册表拉起 `vrserver`/`vrmonitor`，批量任务会被看门狗弹窗打断。
- **裁判子进程要清掉 `PYTHONHOME`/`PYTHONPATH`**。`uv run` 会把项目解释器的变量导出给子进程，跨 Python 版本会报 `SRE module mismatch`；`runtime/efe_judge.py` 已在 spawn 时清理。
- **重建后先跑 `--check-assets`**（有该子命令的导出器），再跑对应 `tests/efe/test_<suite>_nop.py`，确认导出没有丢文件。

## 5. 归档结论

- 迁移已完成：**运行侧只需要 `.venv`**，探针 venv 不再是完成任务的必要条件。
- Phase 2 官方 verdict 所需的 `.ofovenv`（79）和 `.dhxvenv`（29）也是**可选环境**：需要官方裁判时保留或按 §4 重建，不需要时可删除（运行时自动回退 nop-safe）；`.esevenv` 只服务工具/测试侧。
- 其余 11 个纯导出探针可以删除，约回收 8.2 GB；世界包已经在 `assets/`，nop/smoke 不依赖它们。
- 不建议合并成一个环境；如果未来需要重导某个套件，按本文的 pin 和入口临时重建，导出完再删。
- 删除后已复跑 `tests/efe -m 'not slow'`：146 个测试通过；`.venv` 的 genesis-world 1.5.0 / mujoco 3.10.0 导入正常。
