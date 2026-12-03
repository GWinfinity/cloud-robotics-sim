#!/usr/bin/env python3
"""Resolve the RoboARC EFE suite to the compile knowledge base.

The eight MuJoCo rigid families resolve from the composed world packs
(``tools/ra_worlds.py``). Phase-1 criteria cover the five placement families
(interlocked-claws / hedgehog-in-cage / cast-keyhole / horseshoe-ring /
slotted-post-ring: topogym ``GoalRegion.contains`` / ``system_side`` /
quiet / ``stable_duration_s`` window), cast-coil's assembly configuration,
lock-picking's insertion geometry, buzz-wire-3d's ring traversal
(``aperture_crossings`` cursor + deck finish pose) and fiber-bundling's
ordered passage (``advance_passage`` tip-to-root state machine, criteria
ported but the family is engine-pending like slotted-post-ring: the frozen
birth contact NaNs Newton's reset stabilization at any tested dt/substeps).
The soft
families (blanket-flatten/fold, rope-threading, knot-untying) never get
world packs here (Genesis has no MuJoCo-flex/UIPC equivalent) and stay
pending with that reason. The IKEA suite is its own tooling
(``rcb_ikea.py``) and stays pending.

``max_episode_steps`` is the runaway guard (rcb_topogym MAX_STEPS).

Usage::

    uv run python tools/compile_efe_suite.py roboarc --resolve
"""

from __future__ import annotations

import json
from typing import Any

from efe_import.paths import discover_repo_root

ROOT = discover_repo_root()
WORLDS = ROOT / "assets" / "roboarc" / "worlds"

ROBOT_BY_ID = {
    "aloha": "aloha_embedded",
    "panda_robotiq": "panda_robotiq_embedded",
}

PLACEMENT_FAMILIES = (
    "interlocked-claws",
    "hedgehog-in-cage",
    "cast-keyhole",
    "horseshoe-ring",
    "slotted-post-ring",
)

PENDING_REASONS = {
    "orbits": "永久排除（2026-12-03 用户决策：不做 flex/软体 solver）：软绳 cord（FEM/链式混合），判据含 cord 段",
    "blanket-flatten": "永久排除（2026-12-03 用户决策：不做 flex/软体 solver）：MuJoCo flex 布料（VBD GPU），Genesis 无等价求解器",
    "blanket-fold": "永久排除（2026-12-03 用户决策：不做 flex/软体 solver）：MuJoCo flex 布料（VBD GPU），Genesis 无等价求解器",
    "rope-threading": "永久排除（2026-12-03 用户决策：不做 flex/软体 solver）：MuJoCo flex 绳索，Genesis 无等价求解器",
    "knot-untying": "永久排除（2026-12-03 用户决策：不做 flex/软体 solver）：MuJoCo flex 绳索，Genesis 无等价求解器",
    "ikea": "IKEA 套件独立工具链（rcb_ikea.py），另行排期",
}

#: Meta fields inlined into the ra block of the compiled configs.
_RA_KEYS = (
    "family",
    "text",
    "public_goal",
    "action_dim",
    "control_hz",
    "robot_id",
    "actuators",
    "placement",
    "coil",
    "lock",
    "buzz",
    "fiber",
    "joints",
)


#: Instances whose frozen birth contacts (ring threaded on the cord/post
#: assembly) exceed what the Genesis Newton solver stabilizes (MuJoCo's
#: solver converges on the same state). Criteria are untouched; the engine
#: side needs a settle/solver-tuning pass before these can run.
#: 2026-12-03 用户决策「不做 flex/软体 solver」：两族转永久排除（引擎侧
#: settle/求解器调参不再排期），任务保留在 pending_tasks 作论文对账。
ENGINE_PENDING = {
    "slotted-post-ring": (
        "永久排除（2026-12-03 用户决策：不做 flex/软体 solver）："
        "整族 5 实例：环穿在绳链/立柱装配件上的冻结出生接触"
        "（深互锁）在 Genesis Newton 求解器复位稳定化时 NaN"
        "（MuJoCo 求解器可解同一状态）"
    ),
    "fiber-bundling": (
        "永久排除（2026-12-03 用户决策：不做 flex/软体 solver）："
        "整族 10 实例：纤维束（多刚体胶囊链+自碰撞+重力补偿，冻结"
        "出生接触）在 Genesis Newton 复位稳定化时 NaN；dt=0.001/"
        "substeps=100 仍失败（与 slotted-post-ring 同类的引擎侧"
        "接触状态问题，非步长问题）；判据已移植并单测覆盖"
    ),
}


class RaBindingError(Exception):
    """A task goes to ``pending_tasks`` with this human-readable reason."""


Reason = RaBindingError


def _family_of(name: str) -> str:
    base = name.removeprefix("roboarc-")
    for fam in (*PLACEMENT_FAMILIES, *PENDING_REASONS, *ENGINE_PENDING):
        if base.startswith(fam + "-"):
            return fam
    return base.rsplit("-", 1)[0]


def _base_of(name: str) -> str:
    """World-pack base: drop the inventory's roboarc- prefix."""
    return name.removeprefix("roboarc-")


def resolve_suite(suite: str, inventory: dict[str, Any]) -> dict[str, Any]:
    """Resolve the RoboARC suite to the compile knowledge base."""
    if suite != "roboarc":
        raise Reason(f"ra_resolver 只服务 roboarc，收到 {suite!r}")
    tasks: dict[str, Any] = {}
    pending: list[str] = []
    pending_reasons: dict[str, str] = {}
    for entry in inventory["tasks"]:
        name = entry["name"]
        try:
            family = _family_of(name)
            if family in ENGINE_PENDING:
                raise Reason(ENGINE_PENDING[family])
            meta_path = WORLDS / f"{_base_of(name)}.meta.json"
            if not meta_path.is_file():
                raise Reason(PENDING_REASONS.get(family, "世界包缺失（先跑 tools/ra_worlds.py）"))
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if family in PENDING_REASONS:
                raise Reason(PENDING_REASONS[family])
            robot = ROBOT_BY_ID.get(meta.get("robot_id", ""))
            if robot is None:
                raise Reason(f"未注册的 roboarc 机器人: {meta.get('robot_id')!r}")
            if (
                not meta.get("placement")
                and not meta.get("coil")
                and not meta.get("lock")
                and not meta.get("buzz")
                and not meta.get("fiber")
            ):
                raise Reason(f"{family}: 世界包无判据几何（ra_worlds 重建失败）")
            base = _base_of(name)
            world_rel = f"assets/roboarc/worlds/{base}.xml"
            tasks[name] = {
                "family": entry["family"],
                "goal": (meta.get("public_goal") or {}).get("summary", meta.get("text", "")),
                "robot": robot,
                "scene": "efe_world",
                "task_type": "efe_ra",
                "world": {
                    "mjcf_path": world_rel,
                    "qpos_path": f"assets/roboarc/worlds/{base}.qpos.npy",
                    "qvel_path": f"assets/roboarc/worlds/{base}.qvel.npy",
                    "meta_path": f"assets/roboarc/worlds/{base}.meta.json",
                },
                "ra": {k: meta.get(k) for k in _RA_KEYS if meta.get(k) is not None},
                "success": {"type": "ra_success", "params": {}},
                # upstream: 40 Hz control, 2.5 ms MuJoCo physics ticks
                # (10 substeps); matching them keeps the cord-chain scenes
                # stable through the composer's reset stabilization.
                "simulation_overrides": {"dt": 0.025, "substeps": 10},
                "max_episode_steps": 200_000,
                "efe": {
                    "fidelity": "spec",
                    "notes": (
                        (
                            f"判据逐字移植 topogym GoalRegion.contains/system_side + quiet"
                            f"（{meta['placement']['linear_limit_m_s']} m/s、"
                            f"{meta['placement']['angular_limit_rad_s']} rad/s）+ "
                            f"stable_duration_s={meta['placement']['stable_duration_s']} 确认窗；"
                            f"目标件={meta['placement']['target']} 其余件系统侧；"
                            "目标角色=bodies[0]（topogym 约定，实例 revision 对账见 suite note）"
                        )
                        if meta.get("placement")
                        else (
                            (
                                "判据逐字移植 topogym CastCoilTask.evaluate_state：金/银件相对位姿"
                                f"（{meta['coil']['pos_tol_m']} m / {meta['coil']['rot_tol_rad']} rad）+ "
                                f"released（接触力>{meta['coil']['released_force_n']} N 视为未释放）+ "
                                f"quiet + 桌面间隙 {meta['coil']['table_clearance_m']} m"
                            )
                            if meta.get("coil")
                            else (
                                "判据逐字移植 topogym LockPickingTask.evaluate_state：转子角度界"
                                "（rotor_stops + tolerance）+ 钥匙轴对齐/孔轴偏差"
                                "（shaft_contact_tolerance）+ 三 tab 与盘/端点槽 margin"
                                "（slot_half-tab_half-angle_error）+ 插入深度"
                                "（tab_back ≥ 末盘后缘+margin）；几何与转子界逐字自实例"
                                " effective_task_parameters"
                            )
                        )
                    ),
                },
                "assets_task_relevant": [
                    {
                        "name": "world",
                        "shape_type": "mjcf",
                        "mjcf_path": world_rel,
                        "position": [0.0, 0.0, 0.0],
                        "orientation": [1.0, 0.0, 0.0, 0.0],
                        "static": True,
                    }
                ],
            }
        except Reason as exc:
            pending.append(name)
            pending_reasons[name] = str(exc)
        except Exception as exc:  # noqa: BLE001 - one bad task must not kill the batch
            pending.append(name)
            pending_reasons[name] = f"{type(exc).__name__}: {exc}"
    return {
        "suite": suite,
        "robot": "aloha_embedded",
        "scene": "efe_world",
        "source": {
            "benchmark": "RoboARC",
            "repo": "eai-v2-internal/robotangle-assets (image efe:roboarc-0.2.0)",
            "ref": "7947eaa7b3a9533b7bfb29a8caad01899019272e",
            "simulator": "mujoco",
            "note": "场景唯一事实来源为实例 instance_assets/mujoco/scene.xml（镜像抽取，"
            "21403 文件 sha256 锁校验）；判据逐字移植 topogym tasks/placement + "
            "utils/geometry/regions",
        },
        "pending_tasks": sorted(pending),
        "pending_reasons": pending_reasons,
        "tasks": tasks,
    }
