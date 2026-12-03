# Genesis embodiment library — policy & status

对标 [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie)
（而非 SimReady Central）：小而 curated、每个本体过公开质量条、CI 门保证
持续可用，而不是大规模未分级原料堆。

- **载荷位置**：`assets_genesis/embodiments/`（gitignored，由
  `tools/convert_assets.py` 从 `assets/robotwin/embodiments/embodiments`
  镜像转换生成；该目录内的 `README.md` 属于上游镜像，本文件才是策略文档）。
- **机器清单**：`assets_genesis/embodiments/manifest.json`
  （`tools/build_embodiment_manifest.py` 生成，`--check` 为 CI 门）。

## 标准布局（每个本体一个目录）

```
<name>/
  config.yml          # 控制配置：homestate（具名初始位姿 = keyframe）、
                      # 夹爪 mimic 接线、关节刚度/阻尼
  <robot>.urdf        # 转换后的 URDF（来源见 conversion_report.json）
  *.srdf              #（可选）运动学组定义
  collision_*.yml     #（可选）碰撞/规划配置
  curobo*_tmp.yml     #（可选）cuRobo 规划配置
  meshes/             # 网格资产
manifest.json         # 认证清单（生成物）
conversion_report.json# 逐 URDF 转换事实（生成物）
```

## 质量分级（manifest 的 `tier`）

| tier | 条件 | 用途 |
|---|---|---|
| `gold` | 加载成功；所有非豁免 link 有显式惯性；网格齐 | 评测/基准的默认档 |
| `silver` | 加载成功；惯性缺失限于 cosmetic link（camera/base/ee 标记） | 场景可用，未达 gold |
| `bronze` | 加载成功；**驱动链 link 缺惯性** | 物理退化，不可用于基准 |
| `failed` | 加载失败、缺网格或未跑加载测试 | `--check` 失败 |
| `unverified` | 目录无转换记录 | 待转换/认证 |

豁免 link = 固定 root link 与无几何标记 link（与
`tools/convert_assets.py::find_missing_inertial` 一致）。

当前状态（2026-11-17 重转换+冒烟后）：gold=6（piper 描述系列、
franka-panda）、silver=4（aloha-agilex、ARX-X5、piper 根副本、ur5-wsg）、
failed=0。franka-panda 的惯性参数经 `tools/inject_urdf_inertial.py` 注入
（出处与算法见 `franka_panda_inertial.yaml`），转换器重转换时经 `match`
字段自动重注入，修复不会丢。

注意：手工放入的 `franka-fr3-v2`（无转换记录、无 config）在 2026-11-17
源树镜像重转换中被移除；FR3 纳入须走正式转换流程（转换 + config.yml +
冒烟）。

## 门禁（两层）

```bash
# 1) 记录级认证（load_ok / failed 门）
uv run python tools/build_embodiment_manifest.py --check
# 2) 引擎级构建门：每个 gold/silver URDF 在真实 Genesis headless-CPU
#    场景构建 + 步进 + dof 对账（slow）
uv run python -m pytest tests/backend/test_embodiment_build_gate.py -m slow
```

CI 建议：checkout 后运行工具并 `git diff --exit-code -- assets_genesis`，
清单漂移即失败（与对象库 `build_asset_manifest.py --check` 同一模式）。

## 新增本体 checklist（v0 质量条）

1. 源 URDF 放入上游镜像目录，运行
   `python tools/convert_assets.py <src> assets_genesis/embodiments --smoke-test`
   （`--smoke-test` 必须：tier 认证以加载测试为前提）。
2. 若上游缺惯性：写 `data/embodiments/<name>_inertial.yaml`（含
   `match: <relpath>`，出处与算法写在文件头），转换时自动注入；
   禁止手工改生成目录里的 URDF（重转换会覆盖）。
3. `config.yml` 给出 `homestate` 与夹爪接线（Menagerie keyframe 对应物）。
4. 重生成 manifest 并更新本文件的状态行；确保两个门禁通过。

## 许可

上游 `assets/robotwin/embodiments`（RoboTwin 资产包）为 MIT License。
逐本体许可见 manifest 的 `license` 字段。
