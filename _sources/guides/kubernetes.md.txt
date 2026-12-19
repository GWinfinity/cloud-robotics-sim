# Kubernetes 部署指南

本文介绍如何部署 Genesis 仿真 worker，并使用 KEDA 按 ready 与 processing 队列扩缩容。队列使用带租约的可靠消费、制品对象存储与输入幂等；真实 Redis 客户端默认走可靠模式，最小 `brpop`/`rpush` 测试替身保留 legacy 行为。

## 架构与队列语义

```text
scripts/k8s_submit_task.py
  LPUSH ready 队列 (<queue>)
        │  Lua 原子 claim + attempt token + lease TTL
        ▼
  processing 列表 (<queue>:processing)
        │  执行成功 / 不可重试失败 / 达到最大尝试次数
        ▼
  ack Lua：LREM + 写完成标记 + 有界 sim-results（<16 KB）
  失败重试：原子放回 ready；最终失败进入 <queue>:dlq
  崩溃：lease key 过期 → reaper 校验后放回 ready；旧 token 不能再 ack
```

- `LPUSH` ready、从右端领取形成 FIFO；重试放回 ready 队首侧的规则保证不逆序丢失已有任务。
- claim/ack/requeue/reap 都在 Redis Lua 中原子执行，lease 与 inflight 锁带原生毫秒 TTL。worker 的 watchdog 每 `lease/3` 续租一次；只有持有当前 `attempt token` 的 delivery 能 ack。
- 大结果 JSON 写入 `ArtifactStore`（结果 key 含内容 sha256），Redis 只存摘要、`artifact_refs`（key、sha256、size、content_type）、截断且脱敏的 error（≤4000 字符）。`sim-results` 默认只保留最近 1000 条，幂等完成缓存默认 TTL 7 天。
- SIGTERM/SIGINT 停止接新任务并设置当前 `TaskContext.cancel_event`；Pod `terminationGracePeriodSeconds=90`。handler 应在其合作取消检查点响应 `context.cancel_event`。即使 worker 被强杀，租约过期后也会由 reaper 重投。
- 队列语义是 **at-least-once**：完成缓存能消除已 ack 结果的重复执行，但不能消除“外部副作用已发生、ack 前崩溃”的重放。有外部写入（数据库、对象存储路径、计费）的 handler 必须按 `task_id` / 幂等键自行保证幂等或先去重。
- handler 抛 `TaskError` 视为永久错误不重试；抛 `RetryableTaskError`、存储临时错误或超时默认可重试，最多 `max_attempts`（任务字段优先，默认 2）次。

### 为什么 KEDA 不会把运行中的任务缩掉

`keda-scaledobjects.yaml` 给每个 Deployment 配置两条原生 `redis` list trigger：

1. ready list：`sim-tasks-cpu` 或 `sim-tasks-gpu`；
2. processing list：对应的 `sim-tasks-*:processing`。

Kubernetes HPA 对多个 External Metrics 指标取所需副本数的最大值。因此当 `ready=0`、`processing=1` 时，processing trigger 仍请求至少 1 个副本，不会 scale-to-zero 杀掉正在运行的任务。claim 与 ack/requeue 用 Lua 原子移动条目，一个任务不会同时出现在两条列表中。租约过期的 processing 项在 reaper 重投前仍保留在 processing list，完成 ack 后才移除。

### 对象存储配置（多副本必须配置）

CI 和单进程本地开发可显式使用 `LocalDirArtifactStore`；Kubernetes 中如果未设置 `CRS_ARTIFACT_STORE`，worker 会**拒绝启动**，不会把结果写到 pod 私有 `emptyDir` 后让其他副本或消费者无法读取。

> **当前状态说明（2026-12-19）**：团队目前还没有测试桶、云凭证或对象存储环境。因此下面的 `artifact-store-config.yaml` 只是配置模板，**当前不用于部署真实集群**。阿里云 OSS 原生与腾讯云 COS 原生适配器目前只做设计预留（见 `docs/architecture/world-authoring-edge-cloud-plan.md` §6.4），仓库尚未引入这两家的 SDK，也不宣称已验证它们 S3 兼容网关的条件写或预签名细节。

`artifact-store-config.yaml` 当前示例为通用 S3 兼容模式，包含占位 bucket。未来有可用存储环境时必须先改成真实桶名与对应权限。当前已实现的通用适配器为 `S3ArtifactStore`，基于可选 `s3` extra 的 `boto3`（worker 镜像已烘入），使用 `IfNoneMatch="*"` 尝试条件创建并在对象 Metadata 记录 `sha256`；其预期使用对象为标准 S3 或已单独验证条件写行为的 S3 网关：

- 标准 S3；
- 集群内 MinIO 等通用 S3 实现（通常设置 `endpoint` 为集群内 URL，并把 `addressing_style` 改为 `path`）；
- 其他云厂商 S3 兼容端点只有在做过专项实测后才启用（目前未实测）。

编辑 `artifact-store-config.yaml` 后再应用，或用 `kubectl apply` 更新 ConfigMap。也可以配置可选 Secret `artifact-s3-credentials`，worker 通过 `envFrom` 读取（不存在时不会阻止 Pod 创建，但 S3 请求会因无凭证失败）：

```bash
# 请按密钥管理规范创建，不要把真实值提交到仓库。
kubectl -n genesis-sim create secret generic artifact-s3-credentials \
  --from-literal=AWS_ACCESS_KEY_ID='<ACCESS_KEY_ID>' \
  --from-literal=AWS_SECRET_ACCESS_KEY='<SECRET_ACCESS_KEY>'
```

`artifact-store-config` 字段：

| key | 说明 | 默认值 |
|---|---|---|
| `store` | `s3`；显式改为 `local` 时必须自行挂共享 RWX 卷并设置 `CRS_ARTIFACT_DIR` | `s3` |
| `bucket` | 桶名（占位值会让 worker 明确报错） | `replace-with-artifact-bucket` |
| `prefix` | 对象 key 前缀 | `queue-results` |
| `endpoint` | S3/COS 兼容 endpoint；原生 AWS S3 可留空 | `""` |
| `region` | 区域名 | `""` |
| `addressing_style` | `auto` / `path` / `virtual` | `auto` |

worker 的 `NetworkPolicy` 只放行 DNS、Redis、标签为 `app: object-storage` 的集群内对象存储和标签为 `role: artifact-egress-gateway` 的 HTTPS 网关。访问外部 COS/S3 endpoint 时，需要部署受控 HTTPS egress gateway（带该标签）并只对它放行桶前缀权限，或通过明确修改策略允许对象存储固定 IP。原生 Kubernetes `NetworkPolicy` 不支持按域名（FQDN）放行。

## 前置条件

- Kubernetes ≥ 1.25。
- KEDA ≥ 2.9（默认带 redis scaler）。若 KEDA operator 的命名空间不叫 `keda`（或没有 `kubernetes.io/metadata.name: keda` 标签），修改 `networkpolicy.yaml` 中 `namespaceSelector` 匹配实际命名空间。

```bash
kubectl apply -f https://github.com/kedacore/keda/releases/latest/download/keda.yaml
```

- GPU worker 需要 NVIDIA device plugin / GPU Operator 和带 `nvidia.com/gpu.present: "true"` 标签的节点（或自行调整 `nodeSelector`）。

## 构建镜像

`Dockerfile` 使用 uv 管理的 Python（默认 3.12）和固定版本 `uv 0.11.26`，在构建时从 `uv.lock` 烘入依赖，默认非 editable 安装项目，不在容器启动时执行 `uv sync`。镜像构建时会运行 `uv pip check` 与 `tools/docker_smoke.py`。

```bash
# CPU worker（默认 BUILD_TARGET=worker-cpu，extras=k8s,s3，torch CPU wheel）
docker build -t <registry>/genesis-cloud-sim:cpu .

# GPU worker（CUDA 12.8 runtime，torch cu128）
docker build \
  --build-arg BASE_IMAGE=nvidia/cuda:12.8.1-runtime-ubuntu22.04 \
  --build-arg BUILD_TARGET=worker-gpu \
  -t <registry>/genesis-cloud-sim:gpu .
```

推送到仓库后修改 `deploy/kubernetes/sim-worker-{cpu,gpu}.yaml` 中的 `image` 字段。worker 镜像默认包含 `redis` 客户端、`boto3`、`coacd` 和 `zstandard`，不需要手动进容器 `uv sync`。

## 部署

Redis 密码与 worker `REDIS_URL` 必须一致：

```bash
kubectl create secret generic sim-redis -n genesis-sim \
  --from-literal=password='<PASSWORD>' \
  --from-literal=url='redis://:<PASSWORD>@redis:6379/0'

# 先改好 artifact-store-config.yaml 的 bucket/endpoint，再部署。
kubectl apply -k deploy/kubernetes/
```

验证组件：

```bash
kubectl -n genesis-sim get deploy,svc,cm,netpol
kubectl -n genesis-sim get scaledobject
kubectl -n genesis-sim get pods
```

`networkpolicy.yaml` 在 `redis-allow-workers` 中已显式放行 `keda` 命名空间（带标准 namespace 名称标签）访问 Redis 6379，同时按标签提供 worker/producer/world-llm 的 Egress 规则，均包含 UDP/TCP 53 DNS。

## 提交任务

本地提交工具需要 `pip install "cloud-robotics-sim[k8s]"`。新参数：

- `--idempotency-key`：同一逻辑提交使用稳定 key；输入指纹（type、params、输入 artifact sha256）一致时直接返回已完成结果，不重复执行；同 key 不同输入指纹会明确报冲突并进入 DLQ。
- `--artifact KEY=sha256:<64hex>`（可重复）：声明输入制品与 sha256，由支持 `TaskContext.artifact_store` 的 handler 按需读取；worker 不会自动从不可信 URL 下载文件。

```bash
python scripts/k8s_submit_task.py \
  --redis-url 'redis://:<PASSWORD>@localhost:6379/0' \
  --queue sim-tasks-cpu \
  --type patent --param run=US821393 --param steps=500 \
  --idempotency-key patent-us821393-demo \
  --artifact config=sha256:<64位十六进制sha256>
```

## 查看结果与 DLQ

Redis `sim-results` 保存小型 JSON 信封。大结果的 `result` 字段为 `null`，完整 JSON 位于 `artifact_refs` 指向的对象中。查询示例（避免密码出现在命令行参数中）：

```bash
kubectl -n genesis-sim exec deploy/redis -- sh -c \
  'REDISCLI_AUTH="$REDIS_PASSWORD" redis-cli LRANGE sim-results -5 -1'
kubectl -n genesis-sim exec deploy/redis -- sh -c \
  'REDISCLI_AUTH="$REDIS_PASSWORD" redis-cli LRANGE sim-tasks-cpu:dlq -5 -1'
```

队列内状态：

| 键 | 含义 |
|---|---|
| `<queue>` | ready 任务列表 |
| `<queue>:processing` | 已领取未 ack 的 delivery wrapper |
| `<queue>:dlq` | 最终失败/永久错误的诊断记录（带保留上限） |
| `<queue>:lease:<token>` | 当前 delivery 租约（带 TTL） |
| `<queue>:inflight:<idem>` | 在途幂等锁（值等于当前 token，带 TTL） |
| `<queue>:attempts` | 重试中的 task attempt 计数（完成/最终失败后清理） |

## 任务格式与 handler 扩展

```json
{
  "task_id": "uuid（可选）",
  "type": "patent",
  "params": {"run": "US821393", "steps": 500},
  "idempotency_key": "optional-stable-key",
  "priority": 0,
  "artifact_refs": [{"key": "inputs/config.json", "sha256": "<64hex>"}],
  "required_capabilities": ["cpu"],
  "timeout_s": 600,
  "max_attempts": 3
}
```

现有内置 handler：

| type | 说明 | params |
|---|---|---|
| `patent` | 经典专利仿真（headless） | `run`（必填）、`steps`、`dt`、`substeps`、`resolution`、`device`、`seed`、`record_path`、`follow` |

注册扩展使用 `register_task_handler`（支持装饰器或直接调用），handler 为 `(params) -> dict` 或 `(params, context) -> dict`。元数据可声明 `requires_gpu`、`requires_network`、`needs_llm_secret`；声明这些标签只是元数据，不能替代队列隔离、Secret 挂载和 NetworkPolicy。

worker 只订阅启动参数指定的单一队列。不要把未注册 handler 的任务投递到该队列，否则按未知类型进入永久失败/DLQ。

## 生产注意事项

- 示例 `redis.yaml` 是无持久化的单实例演示配置。生产应使用高可用/托管 Redis，并使用强密码 Secret。NetworkPolicy 已放行 KEDA namespace，若修改了 Redis service/pod 标签需同步更新规则。
- 结果对象与幂等完成缓存有保留上限/TTL；对象存储侧的生命周期删除策略必须晚于任务结果消费与重放窗口。
- 资源配额：CPU worker 默认 requests 1 CPU / 2Gi，GPU worker 独占 1 GPU。配合 Namespace `ResourceQuota` / `LimitRange`，并按节点 GPU 配额调 `maxReplicaCount`。
- 集群 e2e（0→N 扩容、强杀 pod 重投、in-flight 不缩容、NetworkPolicy 与 KEDA 连通）必须在测试集群或 kind/K3s + KEDA 中实测；离线 YAML 测试不能替代集群验证。
