# scene_language Plugin

> **状态：`plugin-experimental`（源码 checkout 可用，但封装入口未集成）**。上游脚本与 prompt 文件位于本目录的 `core/` 下；根包当前不导出 `SceneGenerator`、`ProgramExecutor` 或渲染器包装类，也不提供现成的 `export_to_genesis` 方法。

来源：[genesis-scene-language](https://github.com/zzyunzhi/scene-language)

Scene Language: Representing Scenes with Programs, Words, and Embeddings (CVPR 2025)。上游方案让 LLM 生成描述场景的程序，再由若干后端执行或渲染。本目录保存了该方案的脚本移植，但**尚未提供与 Genesis 任务平台打通的根级生成器 API**。

## 当前可导入内容

在仓库根目录运行（`plugins/` 不随核心 wheel 分发）：

```python
from plugins.predictors.scene_language import __paper__, __source__, __version__

assert __version__ == "0.1.0"
assert __source__ == "genesis-scene-language"
assert __paper__ == "CVPR 2025"
```

根包的 `__all__` 为空。访问 `SceneGenerator` 等未落地封装名会抛出带说明的 `NotImplementedError`（避免 Python 的 `from ... import ...` 将 `AttributeError` 改写成泛化导入错误），不会静默退化成空模块。

`core/scripts/prompts/type_utils.py` 是不依赖渲染器的纯类型定义，可按以下方式读取 `Box` 数据类型：

```python
import sys
from pathlib import Path

prompts_dir = (
    Path("plugins/predictors/scene_language/core/scripts/prompts").resolve()
)
sys.path.insert(0, str(prompts_dir))
from type_utils import Box

box = Box(center=(0, 0, 0), size=(1, 2, 3))
assert box.center == (0, 0, 0)
assert box.size == (1, 2, 3)
```

## 上游脚本位置与运行条件

| 路径 | 作用 | 当前限制 |
|---|---|---|
| `core/scripts/run.py` | 文本、图片、动画、编辑条件生成入口，参数见 `--help` | 使用 `from engine...` 等上游路径布局；需要设置对应 `PYTHONPATH`，并安装 Mitsuba、渲染与模型 provider 依赖 |
| `core/scripts/run_self_reflect_with_moe.py` | 自反思与多专家提案入口 | 会调用外部模型服务，并写入指定日志目录 |
| `core/scripts/run_unconstrained.py` | 多深度迭代生成实验脚本 | 依赖上游环境变量、`engine` 导入布局和可选 `tu` 工具 |
| `core/scripts/experimental/simulate_genesis.py` | 实验性 Genesis 程序执行脚本 | 依赖 `pyquaternion`、`transforms3d`、Mitsuba 相关导入和上游资源路径，不能视为已集成的 Genesis 导出 API |
| `core/scripts/postprocess/` | 渲染与导出后处理脚本 | 依赖对应上游渲染器和外部工具 |

`core/engine/constants.py` 在导入时会初始化 Mitsuba，并从可选的 `core/engine/key.py` 读取上游 provider 密钥配置。没有安装这些可选依赖的环境无法直接运行 `run.py --help`；CI 当前只对根包和纯类型定义做离线检查。上游脚本本身也不在当前 Python 包顶层的 `cloud_robotics_sim.plugins...` 命名空间下。

## 测试与 CI

测试位于 `tests/`：

```bash
uv run pytest plugins/predictors/scene_language/tests -q -m "not slow"
```

该测试目录已加入 `scripts/plugin_test_dirs.txt`，按仓库规则以独立进程运行 `-m "not slow"`。测试覆盖元数据、未集成符号的显式报错和纯 `type_utils` 类型；不会把项目内文件缺失当成可选依赖跳过。上游需要 Mitsuba、外部模型或大型资产的完整生成链路未宣称通过本插件 CI。`examples/` 下另有个别早期教程演示脚本仍含旧包装类名，不作为当前可运行入口；请以本 README 列出的真实文件和导入边界为准。

## 安全与密钥

不要把真实密钥提交到仓库。上游兼容的 `core/engine/key.py` 仅适合作为本地显式配置方式；在修改上游 provider 配置时优先使用环境变量或受控 Secret，日志和结果归档需脱敏。LLM 生成的程序属于不可信代码，不应在持有凭据或生产权限的主进程中直接执行。

## 引用

```bibtex
@inproceedings{zhang2025scene,
  title={The Scene Language: Representing Scenes with Programs, Words, and Embeddings},
  author={Zhang, Yunzhi and Li, Zizhang and Zhou, Matt and Wu, Shangzhe and Wu, Jiajun},
  booktitle={CVPR},
  year={2025}
}
```

## 相关链接

- [论文](https://arxiv.org/abs/2410.16770)
- [上游项目](https://github.com/zzyunzhi/scene-language)
- [项目页面](https://ai.stanford.edu/~yzzhang/projects/scene-language/)
