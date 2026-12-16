"""Engine-level smoke for the freefall_genesis eval suite (slow).

单进程一次 gs.init：任务在 Genesis 上构建（efe_tabletop + 程序化杯/盘 +
franka），冻结布局 reset 后 nop 判据必须 False（EFE nop 不变式）；把杯
传送到盘上并经物理沉降后判据转 True（判据跟随世界状态，无闩锁）；
再传送走恢复 False。判据函数与 tools/run_freefall_vlm_eval.py 的 agent
harness 路径共享（判据抽样对齐的引擎侧证据）。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG = (
    REPO_ROOT
    / "configs"
    / "tasks"
    / "efe"
    / "freefall"
    / "freefall-pick-place-i00.yaml"
)

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(not CONFIG.is_file(), reason="freefall config not compiled"),
]


def test_compose_nop_then_oracle_pass() -> None:
    """组合- nop- oracle 三态：构建、nop False、坐盘 True、挪走恢复 False。"""
    pytest.importorskip("genesis")
    import cloud_robotics_sim.runtime.main  # noqa: F401
    from cloud_robotics_sim.core.task_loader import load_task
    from cloud_robotics_sim.runtime.efe import EfeFreefallTask

    lt = load_task(CONFIG)
    base = getattr(lt.env.task, "base_task", lt.env.task)
    assert isinstance(base, EfeFreefallTask), f"unexpected task {type(base).__name__}"
    condition = lt.success_condition
    assert condition is not None

    try:
        obs, info = lt.reset_episode(seed=0)
        assert obs is not None
        # nop 门：冻结起始布局不得满足判据
        assert info.get("freefall_verdict_pass") is False
        assert condition.evaluate(lt.env.scene, lt.env.robot, info) is False

        entities = getattr(lt.env.scene, "entities", {})
        assert "cup" in entities and "tray" in entities
        cup = entities["cup"]

        noop = np.zeros(int(lt.env.robot.action_dim))
        # 传送杯到盘中心上方，物理沉降后判据转 True（稳定窗口 hold_steps=10）
        cup.set_pos((0.15, 0.6, 0.06))
        passed_at = None
        for i in range(60):
            _, _, _, _, info = lt.env.step(noop)
            if info.get("freefall_verdict_pass"):
                passed_at = i
                break
        assert passed_at is not None, "cup settled on tray but verdict never passed"

        # 判据无闩锁：把杯挪走即恢复 False
        cup.set_pos((-0.15, 0.6, 0.06))
        _, _, _, _, info = lt.env.step(noop)
        assert info.get("freefall_verdict_pass") is False
    finally:
        destroy = getattr(lt.env.scene_backend, "destroy", None)
        if destroy is not None:
            destroy()
