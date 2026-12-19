# RoboWits 12 任务族解锁：BlenderKit 费用与路径说明

> 背景：RoboWits 套件（T0，genesis 原生）15 个任务族中 3 族
> （dominos / stand_pages / stack_cubes）已迁移；其余 12 族加载
> 127 个 BlenderKit（现 Blendkit）模型。镜像许可限制（NOTICE：
> BlenderKit 条款 Art. 5.4/5.8 禁止再分发 RF 模型）使这些模型
> 不在任何公开镜像中，需自行获取。本文件汇总三条解锁路径与费用。

## 路径一：BlenderKit Full Plan 订阅（付费，最快）

| 方案 | 价格 | 说明 |
|---|---|---|
| Full Plan 月付 | **$9.90/月**（约 ¥70） | 抓完全部 127 个模型只需开 1 个月 |
| Full Plan 年付 | 约 $5.90–7/月（年付折算） | 本来就用 Blender 生态才划算 |
| Business | $29/月 | 不需要，Full 就够 |

要点：

1. **只要一个月**：`images/robowits/fetch_blenderkit.sh` 一次性把 127 个
   模型抓到本地镜像，抓完落盘即为工作副本，订阅可立即取消。
2. 平台常年有 20–25% 折扣活动（80 Level 九月促销、BlenderNation
   春季促销），蹲折扣可压到 **$7.5 左右**。
3. 必要性分布：127 个模型中 118 个 Royalty Free + 9 个 CC0，但按
   RoboWits NOTICE，**62 个必须 Full Plan** 才能下载；要把 12 族
   全部解锁，稳妥按 Full Plan 计。

操作步骤（官方镜像 NOTICE 路径 1a）：

```bash
# .env 放在仓库根目录的上一级（../.env），内容：
BLENDERKIT_API_KEY=<key>
# 然后：
images/robowits/fetch_blenderkit.sh <输出目录>
```

脚本会附带两个 EFE 需要的修正：pinch_card 的退役 "bank card"
模型替换为 "Apple Card"（缩放）；两张大纹理（16667px）降采样
以通过 PIL。

## 路径二：EFE 官方加密研究包（免费，周期不可控）

RoboWits NOTICE 路径 1b：官方以 **click-through 协议** 分发一个
**加密资产包**供研究使用（不含明文模型文件）。零成本，但需要人工
申请与审批，时间不可控。适合不愿付费、也不赶进度的情形。

## 路径三：程序化参数化建模（免费，本地，判据几何最贴合）

用 trimesh 按上游任务类的 canonical 尺寸（类别 + 缩放参数）
直接参数化建模瓶/碗/螺丝/积木等旋转体与基元：

- RoboWits 任务类对具体模型**不可知**（BlenderKit 只是实例来源），
  判据操作的是"任意符合几何约束的实例"，因此合成资产与 BlenderKit
  资产在上游语义里是同一抽象槽位；
- 关键尺寸可精确对齐到毫米级，优于 AI 生成网格；
- 需在任务 yaml 标注 `synthetic_asset: true` provenance。

注意：已验证 `meshy_t2` 本地复现管线**无预训练权重，不可用**
（`from_checkpoints` 对缺失权重静默跳过，直接生成会产出随机
垃圾网格）；asset_gen 的四个商业后端（meshy/rodin/tripo/
hunyuan3d）需要各自 API key。

## 性价比结论

$10 换 12 个任务族（RoboWits 3/15 → 15/15），是 1211 任务里
性价比最高的一笔外部支出。其余 pending（RoboARC 软体 34、
IKEA 8、RoboCasa365 资产恢复等）均为工程问题，不涉及费用。
