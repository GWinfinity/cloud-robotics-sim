# Vendored Tier-1：freefall 领域无关组件

来源：`walidboulanouar/freefall`（MIT），经 AtomGit 镜像
`gh_mirrors/fr/freefall` 克隆，vendor 时镜像 HEAD。

- 上游文件：`src/freefall/{types,clock,redact,telemetry}.py`、
  `src/freefall/capture/gate.py`→`capture_gate.py`、
  `src/freefall/providers/{base,fake}.py`
- 选择标准：与桌面 GUI 无关、可直接服务机器人 agent 闭环的纯组件——
  帧类型（`Frame`）、会话时钟、变化帧门控（`ChangeGate`，纯 Pillow）、
  每动作时延 JSONL 日志（`Telemetry`）、API key  redact、provider 流式协议
  与脚本化假 provider（测试/离线演示用，仿 freefall 自带测试策略）。
- 逐字拷贝，仅 ruff/black 格式化豁免（见 pyproject 注释）；要跟上游
  diff，不对这些文件做语义修改。适配一律发生在 vendor 目录之外。
- 许可证：MIT，上游 LICENSE 全文见 `LICENSE`（与本目录同级）。
