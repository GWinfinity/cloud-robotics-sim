# EFE 操作手册

本文是迁移完成后的日常操作入口：跑评测、校编译物、过三层门禁、拉资产包、重导世界、重建探针环境、开 Phase 2 裁判。命令默认在仓库根目录、Windows PowerShell 下执行。

## 1. 前提

- 使用项目 `.venv`：`uv run python ...` 或 `.venv\Scripts\python.exe ...`，不要用系统 Python。
- 大资产在 E: junction：`assets/`、`.efe_stage/` 透明指向 `E:\genesis-cloud-sim-assets\{assets,efe-stage}`；新生成物直接写 `.efe_stage/`。
- 运行编译后的任务不需要任何探针 venv；只有重导世界、重跑 probe、开 Phase 2 裁判才需要。
- 可选环境变量：

  ```powershell
  $env:UV_CACHE_DIR = 'D:\uv-cache'
  $env:UV_LINK_MODE = 'hardlink'
  $env:CLOUD_ROBOTICS_SIM_EFE_JUDGE = '1'   # 只有要跑官方裁判时
  ```

## 2. 健康检查

```powershell
uv sync --extra dev
uv run python -m pytest tests/efe -m 'not slow' -q
uv run python tools/compile_efe_suite.py --suite robodojo --check
uv run python tools/build_efe_registry.py --check
uv run python tools/audit_efe_embodiments.py --check
uv run python tools/check_efe_execution_scope.py --check
```

离线测试会解析全部 897 条配置；如果资产包缺失，带资产的 nop 测试会 skip，这是预期行为。要把它变成真检查，先按第 3 节拉包。

## 3. 资产包（COS）

```powershell
# 拉一个套件（幂等：本地完整时是 no-op）
uv run python tools/fetch_suite_assets.py --suite kinder

# 拉全部 EFE 资产
uv run python tools/fetch_suite_assets.py --all-efe

# 打包并写 manifest（tarball 留在 .efe_stage/packs，manifest 入库）
uv run python tools/pack_suite_assets.py --suite kinder

# 发布到 COS（需要 COS_SECRET_ID / COS_SECRET_KEY）
uv run python tools/pack_suite_assets.py --suite kinder --upload
```

套件到资产单元的映射在 `tools/efe_packs.py:SUITE_UNITS`；三条 RoboCasa 线共享 `assets/robocasa/`。manifest 在 `data/efe/packs/*.manifest.json`，CI 用它判断缺什么、已有的是否完整。

## 4. 跑一个套件

```powershell
uv run python tools/run_benchmark.py `
  --suite data/suites/efe_robodojo.yaml `
  --out outputs/benchmarks/robodojo `
  --policy zero `
  --episodes-limit 1
```

- `--policy zero` 保持零动作；`random` 用 seeded 随机动作。
- `--episodes-limit 1` 是冒烟；正式跑要去掉它，按 suite 的 `evaluation.seeds x episodes_per_seed` 跑完整网格。
- 输出 `report.json` / `report.md` / `episodes.jsonl`；`--save-trajectories` 额外写动作轨迹。

## 5. 编译物与三层门禁

### 5.1 单套件编译

```powershell
# 从 predicates + 上游模型生成 compile KB（需要资产/镜像）
uv run python tools/compile_efe_suite.py --suite roboarc --resolve

# 重新渲染 configs/tasks 与 data/suites
uv run python tools/compile_efe_suite.py --suite roboarc

# CI 门禁：重渲染并 diff，不写文件
uv run python tools/compile_efe_suite.py --suite roboarc --check
```

`--suite` 用 compile 文件名（如 `embodied-olympics-fun`、`robotwin-2`），不是 manifest 名。`--resolve` 会覆盖 `data/efe/compile/<suite>.yaml` 的生成部分；持久标注应改 `*.predicates.yaml` 或 `data/efe/suites/<suite>.yaml`。

### 5.2 全量编译检查

```powershell
Get-ChildItem data/efe/compile -Filter *.yaml | Where-Object { $_.Name -notlike '*.predicates.yaml' } | ForEach-Object {
  uv run python tools/compile_efe_suite.py --suite $_.BaseName --check
}
```

### 5.3 登记 / 本体 / 执行范围

```powershell
uv run python tools/build_efe_registry.py            # 写 data/efe/registry.json
uv run python tools/build_efe_registry.py --check    # 只校验
uv run python tools/audit_efe_embodiments.py --check # 本体门 + robots.yaml
uv run python tools/check_efe_execution_scope.py --check # 排除清单不泄漏
```

三层门禁的关系：`data/efe/suites/*.yaml` 是论文事实与策划状态，`data/efe/tasks/*.json` 是上游清单，`data/efe/registry.json` 是对账生成物；`embodiment_gate.json` / `exclusions.yaml` 决定可执行边界。任何一层漂移，对应 `--check` 会失败。

## 6. 重导世界

先确认镜像和资产在 `.efe_stage/` / `assets/`；导出器一般支持 `--task <name>` 单任务、`--all` 全量、`--check-assets` 只校验。建议先 `--check-assets`，再 `--all`，最后跑对应 `test_<suite>_nop.py`。

| 套件 | 导出 / 探针命令 | 环境 |
|---|---|---|
| ABC Sim | `uv run python tools/abc_worlds.py --all`；探针 `.abcvenv\Scripts\python.exe tools\abc_probe.py --all` | 主 venv / `.abcvenv` |
| AM-Bench | `uv run python tools/ambench_worlds.py --all` | 主 venv |
| AutoBio | `.abvenv\Scripts\python.exe tools\autobio_worlds.py --all` | `.abvenv` |
| BiGym 2.0 | `.bgvenv\Scripts\python.exe tools\bigym2_worlds.py --all` | `.bgvenv` |
| DexHand | `.dhxvenv\Scripts\python.exe tools\dexhand_worlds.py --all` | `.dhxvenv` |
| DexJoCo | `.djxvenv\Scripts\python.exe tools\djx_worlds.py --all` | `.djxvenv` |
| DexToolBench | `.abcvenv\Scripts\python.exe tools\dtb_worlds.py --all` | `.abcvenv` |
| Olympics - Fun | `.ofovenv\Scripts\python.exe tools\olympics_worlds.py --all` | `.ofovenv` |
| Olympics - Match | `.ofovenv\Scripts\python.exe tools\match_worlds.py --all` | `.ofovenv` |
| Safety Exam | `.esevenv\Scripts\python.exe tools\ese_worlds.py --all` | `.esevenv` |
| HumanoidBench | `.hbvenv\Scripts\python.exe tools\hb_worlds.py --all` | `.hbvenv` |
| KinDER | `.kgvenv\Scripts\python.exe tools\kinder_worlds.py --all` | `.kgvenv` |
| LabUtopia | `.usdvenv\Scripts\python.exe tools\labutopia_usd.py --all`，再 `uv run python tools/labutopia_worlds.py --all` | `.usdvenv` + 主 venv |
| LIBERO-MAX | `.lmxvenv\Scripts\python.exe tools\liberomax_probe.py --all` | `.lmxvenv` |
| ManiGuard | `.usdvenv\Scripts\python.exe tools\maniguard_robot.py`，再 `uv run python tools/maniguard_worlds.py --all` | `.usdvenv` + 主 venv |
| MetaWorld+ | `uv run python tools/compile_efe_suite.py --suite metaworldplus --resolve` | 主 venv |
| MoLMoSpaces | `.msvenv\Scripts\python.exe tools\molmospaces_worlds.py --all` | `.msvenv` |
| MuJoCo Playground | `.abcvenv\Scripts\python.exe tools\pg_worlds.py --all` | `.abcvenv` |
| PandaDyn | `.pdvenv\Scripts\python.exe tools\pandadyn_worlds.py --all` | `.pdvenv` |
| RoboARC | `.abcvenv\Scripts\python.exe tools\ra_worlds.py --all` | `.abcvenv` |
| RoboCasa 系 | `uv run python tools/robocasa_worlds.py --suite robocasa --all`（另两条用 `robocasa-gr1` / `robocasa365`） | 主 venv |
| RoboDojo | `.usdvenv\Scripts\python.exe tools\robodojo_worlds.py --all` | `.usdvenv` |
| RoboLab | `.usdvenv\Scripts\python.exe tools/robolab_worlds.py --all` | `.usdvenv` |
| RoboPaint | `uv run python tools/robopaint_worlds.py --all` | 主 venv |
| RoboTwin-2 | `.rwvenv\Scripts\python.exe tools\robotwin2_worlds.py --all` | `.rwvenv` |
| RoboWits | `.abcvenv\Scripts\python.exe tools\rw_worlds.py --all` | `.abcvenv` |
| VLABench | `uv run python tools/compile_efe_suite.py --suite vlabench --resolve` | 主 venv |
| YAMLab | `.usdvenv\Scripts\python.exe tools\yamlab_worlds.py --all` | `.usdvenv` |

导出后必须重新编译该套件，否则 `configs/tasks/efe/<suite>/` 仍指向旧世界哈希：

```powershell
uv run python tools/compile_efe_suite.py --suite <suite> --resolve
uv run python tools/compile_efe_suite.py --suite <suite>
uv run python tools/compile_efe_suite.py --suite <suite> --check
uv run python -m pytest tests/efe/test_<suite>_nop.py -q
```

## 7. 新增一个套件

推荐按“数据优先、代码最少”的顺序落地：

1. **论文/清单**：新增 `data/efe/suites/<suite>.yaml`（`efe.*` 计数、tier、status、robots、kinds），用 `tools/fetch_efe_inventory.py` 生成 `data/efe/tasks/<suite>.json`。
2. **机器人**：在 `data/efe/robots.yaml` 登记机器人来源；运行 `tools/audit_efe_embodiments.py --check`，确认 kind 在五类门允许集合内。
3. **判据表**：写 `data/efe/compile/<suite>.predicates.yaml`；每条任务只填上游明示的判据句/阈值，不凭记忆补。
4. **世界导出**：新增 `tools/<suite>_worlds.py`，输出 `assets/<suite>/worlds/<task>.xml` + `.qpos.npy` / `.qvel.npy` + `.meta.json`。优先复用现有四种世界范式，不要为单个任务写一次性脚本。
5. **Resolver**：新增 `tools/<suite>_resolver.py`，或在 `tools/compile_efe_suite.py` 内联；把 predicates + world meta 合成 `data/efe/compile/<suite>.yaml`。
6. **编译**：`uv run python tools/compile_efe_suite.py --suite <suite> --resolve`，再 `--check`。
7. **运行时**：在 `src/cloud_robotics_sim/runtime/efe.py` 注册 `efe_<suite>` task/scene；判据写在 `core/success.py` 或 `runtime/<suite>_judge/`。
8. **测试**：至少 `test_<suite>_nop.py` + `test_<suite>_smoke.py`；有判据状态机再加 `test_<suite>_judge.py` / `unit`。测试按 `tests/optional_deps.py` 的约定 skip 可选依赖。
9. **门禁与资产包**：跑 `build_efe_registry.py --check`、`audit_efe_embodiments.py --check`、`check_efe_execution_scope.py --check`；资产稳定后 `pack_suite_assets.py --suite <suite>` 并提交 manifest。

新增任务时不要直接改 `data/efe/compile/<suite>.yaml` 的生成部分；持久信息写进 `predicates.yaml` 或 `data/efe/suites/<suite>.yaml`，下次 `--resolve` 才不会被覆盖。

## 8. 重建探针 venv

总原则：**按套件临时重建，导出完就删**。完整 pin 见 [environments.md](environments.md)；不要用 `pip freeze` 还原，也不要把 14 个探针合成一个环境。

```powershell
$env:UV_CACHE_DIR = 'D:\uv-cache'
$env:UV_LINK_MODE = 'hardlink'

uv venv --python 3.12 .abcvenv
uv pip install --python .abcvenv\Scripts\python.exe mujoco==3.6.0 numpy==2.5.5 trimesh==5.2.1
.\abcvenv\Scripts\python.exe tools\abc_probe.py --all
```

几个有额外步骤的：

```powershell
# LIBERO-MAX：Python 3.10 + robosuite 1.4.0；必须跑 setup 脚本修 DLL/macros
uv venv --python 3.10 .lmxvenv
uv pip install --python .lmxvenv\Scripts\python.exe -r .efe_stage\mll-lab-nu_embodied-first-exam-git\images\libero-max\requirements.txt
uv run python tools\setup_lmx_probe_venv.py
.\lmxvenv\Scripts\python.exe tools\liberomax_probe.py --all

# RoboTwin-2：SAPIEN 3.0.0b1；导出前设 OpenVR 覆盖，避免拉起 SteamVR
$env:VR_PATHREG_OVERRIDE = 'C:\__no_vr__'
.\rwvenv\Scripts\python.exe tools\robotwin2_worlds.py --all
```

如果使用镜像 requirements，Windows 上常需替换 Linux-only 包（例如 `onnxruntime`、`opencv-python-headless`、`usd-core` 的 Windows 轮）；以各导出器头注释和 `environments.md` 的关键 pin 为准。

## 9. Phase 2 官方裁判

只有显式开启才会走子进程裁判；否则任务保持 nop-safe：

```powershell
$env:CLOUD_ROBOTICS_SIM_EFE_JUDGE = '1'
uv run python -m pytest tests/efe/test_judge_phase2.py -q
```

- `.ofovenv` / `.dhxvenv` 均为**可选环境**：Olympics-Fun 官方裁判需要 `.ofovenv` 和 `assets/olympics-fun`；DexHand 需要 `.dhxvenv` 和 `assets/dexhand`。不需要官方 verdict 时可删除，重导/复评时按 [environments.md](environments.md) 重建。
- ESE 的 `.esevenv` 只服务 `judge_strategy` / `verify_record` 工具；运行时 ESE 任务仍是 nop-safe。
- 子进程会清掉 `PYTHONHOME` / `PYTHONPATH` / `PYTHONEXECUTABLE` / `UV_INTERNAL__PYTHONHOME`；手工起 server 时也要清，否则跨 Python 版本会报 `SRE module mismatch`。
- venv 缺失时 bridge 会自己禁用（若显式设了 `CLOUD_ROBOTICS_SIM_EFE_JUDGE=1`，每个套件每进程告警一次），任务回到 `False`；CI 不设这个变量，也不带 venv，所以行为不变。`test_judge_phase2.py` 各套件按自身 venv/镜像独立 skip，互不连带。

## 10. 常见问题

| 现象 | 原因 / 处理 |
|---|---|
| `SRE module mismatch` | 子进程继承了项目解释器的 `PYTHONHOME`；用 `runtime/efe_judge.py` 的桥，或手工清掉这些变量 |
| `Invalid constraint forces` / NaN | RoboDojo 3 个 pour 任务是已知 PBD 液体耦合 blocker；见 [known-gaps.md](known-gaps.md) |
| `mujoco.dll not found`（`.lmxvenv`） | `tools/setup_lmx_probe_venv.py` 未跑；它会把 mujoco 的 DLL 复制到 robosuite |
| 批量导出弹出 `vrserver` / 看门狗 | 设 `VR_PATHREG_OVERRIDE` 指向不存在路径；`robotwin2_worlds.py:boot()` 已内建 |
| `compile --check` 报多余文件 | 可能是 pending 任务的孤立配置；见 [known-gaps.md](known-gaps.md) 的 8 条清理记录 |
| nop 测试大量 skip | 资产包缺失；`tools/fetch_suite_assets.py --all-efe` |
| `ModuleNotFoundError: genesis` | 用了错误解释器；统一 `uv run python` 或 `.venv\Scripts\python.exe` |
| 导出后 `--check` 失败 | 世界哈希/路径变了；重新 `--resolve` 并检查 `assets/<suite>/worlds/*.meta.json` |

更细的引擎/资产排障记录见 `docs/troubleshooting.md`；套件级状态见 [suite-matrix.md](suite-matrix.md)，缺口见 [known-gaps.md](known-gaps.md)。
