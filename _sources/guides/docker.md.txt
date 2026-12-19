# Docker Usage Guide

`Dockerfile` 基于 **Quadrants + Genesis**（Genesis 核心不再依赖 Taichi；仅 vendored sky 插件自行声明 taichi），在构建时从 `uv.lock` 烘入依赖。镜像默认非 editable 安装，启动时不执行 `uv sync`。

支持 target：

| `BUILD_TARGET` | 默认 torch backend | 默认 `EXTRAS` | Genesis 默认 backend | 关键检查 |
|---|---|---|---|---|
| `worker-cpu` | `cpu` | `k8s,s3` | `cpu` | `redis`、`boto3`、CPU torch（`torch.version.cuda is None`） |
| `worker-gpu` | `cu128` | `k8s,s3` | `cuda`（由 entrypoint 注入） | `torch.version.cuda` 前缀 `12.8` |
| `world-build` | `cpu` | `k8s,s3,fracture` | `cpu` | 另需 `manifold3d` |
| `world-fit` | `cu128` | `k8s,s3` | `cuda`（由 entrypoint 注入） | `torch.version.cuda` 前缀 `12.8` |
| `edge` | `cpu` | `deploy` | `cpu` | `onnxruntime`，不要求 `redis` |
| `worker-musa` | `musa` | `k8s,s3` | `cpu` | `torch_musa` |

所有 target 都要求 Python 版本在 `>=3.12,<3.15` 内（构建参数 `PYTHON_VERSION` 指定 major.minor），并能 import `cloud_robotics_sim`（必须来自安装环境而非 `/workspace/src`）、`genesis`、`coacd` 和 `zstandard`。

## 快速开始（Compose 开发环境）

Compose 明确设置 `EDITABLE=1`、`EXTRAS=dev,k8s`，只挂载 `src/`、`tools/`、`plugins/`、`configs/` 子目录，**不挂载整个 `.` 覆盖容器 `/workspace/.venv`**：

```bash
docker compose up -d --build
docker exec -it genesis-cloud-sim-cpu bash

# GPU（CUDA 12.8 runtime，需 NVIDIA Container Toolkit）
docker compose -f docker-compose.gpu.yml up -d --build
docker exec -it genesis-cloud-sim-gpu bash
```

进入容器后可运行 `python -c "import torch; print(torch.__version__, torch.version.cuda)"` 或项目测试命令。源码修改通过子目录挂载与 editable 安装生效。

## 手工构建

```bash
# CPU worker 默认目标（生产非 editable）
docker build -t genesis-cloud-sim:cpu .

# GPU worker：基础镜像 CUDA runtime 与 cu128 wheel 对齐
docker build \
  --build-arg BASE_IMAGE=nvidia/cuda:12.8.1-runtime-ubuntu22.04 \
  --build-arg BUILD_TARGET=worker-gpu \
  -t genesis-cloud-sim:gpu .

# 自定义构建目标
docker build --build-arg BUILD_TARGET=world-build -t genesis-cloud-sim:world-build .
docker build --build-arg BUILD_TARGET=edge -t genesis-cloud-sim:edge .

# MUSA（只在 worker-musa target 中允许 musa 后端）
docker build --build-arg BUILD_TARGET=worker-musa -t genesis-cloud-sim:musa .
```

### 构建参数

| 参数 | 默认值 | 说明 |
|---|---|---|
| `BASE_IMAGE` | `ubuntu:24.04` | CPU 默认 Ubuntu 24.04；GPU 推荐 `nvidia/cuda:12.8.1-runtime-ubuntu22.04`。Python 统一由 uv managed Python 提供，避免 Ubuntu 22.04 apt 没有 `python3.12` 的问题 |
| `PYTHON_VERSION` | `3.12` | uv 安装的 Python 版本，需在 `>=3.12,<3.15` |
| `UV_VERSION` | `0.11.26` | 固定构建用 uv 版本，不用未锁定的最新 uv |
| `BUILD_TARGET` | `worker-cpu` | 上表六个 target 之一 |
| `TORCH_BACKEND` | 空（取 target 默认） | 可覆盖为 `cpu`、`cuda`/`cu128`；`musa` 仅允许 `BUILD_TARGET=worker-musa` |
| `EXTRAS` | 取 target 默认 | 逗号分隔的可选依赖列表 |
| `CHINA_MIRROR` | `official` | CPU torch 可设 `aliyun` 使用 Aliyun PyPI simple 安装基础版本；`cu128` 下使用 `aliyun` 必须同时给经过验证的 `PYTORCH_INDEX_URL` |
| `PYTORCH_INDEX_URL` | 空 | 自定义 PEP 503 wheel 索引（例如内部 cu128 镜像）；直接传给 `uv pip install --default-index` |
| `EDITABLE` | `0` | 生产为 `0`（非 editable）；Compose 开发设为 `"1"` |

### torch 依赖一致性

1. `uv sync --frozen --no-dev` 从锁文件安装其余依赖与项目本身，排除 `torch`/`torchvision` 包本体。
2. 从 `uv.lock` 读取 `torch`/`torchvision` 的基础版本（如 `2.11.0`），通过一次 `uv pip install --torch-backend cpu|cu128`（或显式 `PYTORCH_INDEX_URL`）安装对应后端 wheel。不再在 sync 后用 `install_torch.py` 做 pip overlay。
3. 镜像内运行 `uv pip check` 验证包元数据依赖一致性，再运行 `python tools/docker_smoke.py --target <target> --python-version <version>` 验证后端、模块 import 和非 editable 安装位置。

`CHINA_MIRROR=aliyun` 对 `cu128` 不会静默换成普通 CPU wheel：未给 `PYTORCH_INDEX_URL` 时会明确失败退出，防止构建出“GPU 名字、CPU torch”的镜像。

## 运行与入口检查

`tools/docker_entrypoint.sh` 只在调用方没有设置 `GENESIS_BACKEND` 时，从 `/etc/crs-genesis-env` 注入 target 默认 backend。显式 `docker run -e GENESIS_BACKEND=...` 或 K8s manifest 中的 env 优先。

```bash
# 默认 CMD 只运行目标 smoke 检查，不执行 gs.init、不需要 GPU
docker run --rm genesis-cloud-sim:cpu

# 自定义命令
docker run --rm -it genesis-cloud-sim:cpu python -c "import torch, redis, boto3; print(torch.__version__, torch.version.cuda)"
```

容器以非 root 用户（默认 `dev`，UID/GID 1000）运行。K8s worker manifest 使用 `readOnlyRootFilesystem: true`，Genesis 缓存写到挂载的 `/home/dev/.cache`，记录写到 `/tmp/records`。大结果写 S3/COS/MinIO（见 [Kubernetes 部署指南](kubernetes.md)），不写 pod 本地盘。

## 常用环境变量

| 变量 | 说明 |
|---|---|
| `GENESIS_BACKEND` | `cpu` 或 `cuda`；entrypoint 的 target 默认值可被显式覆盖 |
| `REDIS_URL` | worker 用 Redis URL，生产经 Secret 注入；worker 日志只输出脱敏后的 scheme/host/port/path |
| `CRS_ARTIFACT_STORE` | 非 K8s 本地默认 `local`；K8s 必须显式设为 `s3` 或自行配置共享 `local` |
| `CRS_ARTIFACT_DIR` | 仅 `local` backend 的目录 |
| `CRS_S3_BUCKET` / `CRS_S3_PREFIX` / `CRS_S3_ENDPOINT_URL` / `CRS_S3_REGION` / `CRS_S3_ADDRESSING_STYLE` | `s3` backend 配置 |

## 故障排查

### 构建时提示 Python 不存在

不要只把旧基础镜像（Ubuntu 22.04）的 apt `PYTHON_VERSION` 改为 3.12；当前 Dockerfile 使用 uv managed Python，覆盖 Ubuntu 22.04 与 24.04。若公司内部镜像无法访问 Python 构建镜像下载源，需要预先在基础镜像缓存对应 uv Python，或给 uv 配置内部 Python 分发源。

### `uv pip check` 或 smoke 失败

构建日志会指出具体 target、缺失模块或 torch CUDA 版本。不要删除检查步骤来通过构建；先检查 `BUILD_TARGET`、`BASE_IMAGE` 和 `PYTORCH_INDEX_URL` 是否一致。

### `libcuda.so.1` 或 GPU 不可用

确认宿主机 NVIDIA 驱动与 Container Toolkit 正常、`docker run --gpus all` 或 compose `runtime: nvidia` 生效，且镜像内 torch 是 cu128 构建。仅安装 `libcuda` 不替代正确的用户态 CUDA wheel 依赖。

### 缓存与权限

Genesis/Quadrants 首次编译 kernel 较慢，可挂载持久卷到 `/home/dev/.cache`。非 root 运行出现权限问题时检查挂载卷的 UID/GID 与 `--build-arg USER_UID` / `USER_GID`。
