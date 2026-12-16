"""Offline nop gate for the freefall_genesis eval suite.

无引擎：判据函数用 stub 实体直测（原位 False / 坐盘稳定 True / 悬停与
漂移 False），并校验编译配置的 success 可构建（freefall_verdict →
EfeVerdictCondition）与任务类型注册。杯/盘布局全程序化，无资产镜像依赖。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

SUITE_YAML = REPO_ROOT / "data" / "suites" / "efe_freefall.yaml"
CONFIG = (
    REPO_ROOT
    / "configs"
    / "tasks"
    / "efe"
    / "freefall"
    / "freefall-pick-place-i00.yaml"
)

pytestmark = pytest.mark.skipif(not SUITE_YAML.is_file(), reason="suite not compiled")


class _StubEntity:
    """只暴露判据消费的 get_AABB/get_vel 最小面。"""

    def __init__(self, lo, hi, vel=(0.0, 0.0, 0.0)):
        self._aabb = (np.asarray(lo, dtype=float), np.asarray(hi, dtype=float))
        self._vel = np.asarray(vel, dtype=float)

    def get_AABB(self):  # noqa: N802 (genesis API 鸭子类型)
        return np.array([self._aabb])  # (B=1, 2, 3)

    def get_vel(self):
        return self._vel


TRAY_LO = (0.05, 0.5, 0.0)
TRAY_HI = (0.25, 0.7, 0.02)
CUP_HALF = 0.025
ON_TRAY_Z0 = TRAY_HI[2] + 0.001  # 底面刚接触盘面


def _cup_at(x, y, z0, vel=(0.0, 0.0, 0.0)):
    return _StubEntity(
        (x - CUP_HALF, y - CUP_HALF, z0),
        (x + CUP_HALF, y + CUP_HALF, z0 + 2 * CUP_HALF),
        vel,
    )


class TestVerdictPredicate:
    """判据函数五向桩测试：原位/坐盘/悬停/漂移/出界。"""

    def test_cup_off_tray_fails(self):
        from cloud_robotics_sim.runtime.efe import freefall_pick_place_verdict

        tray = _StubEntity(TRAY_LO, TRAY_HI)
        cup = _cup_at(-0.15, 0.6, 0.0)  # 初始位：桌面上盘子外
        assert freefall_pick_place_verdict(cup, tray) is False

    def test_cup_on_tray_passes(self):
        from cloud_robotics_sim.runtime.efe import freefall_pick_place_verdict

        tray = _StubEntity(TRAY_LO, TRAY_HI)
        cup = _cup_at(0.15, 0.6, ON_TRAY_Z0)
        assert freefall_pick_place_verdict(cup, tray) is True

    def test_hovering_above_fails(self):
        from cloud_robotics_sim.runtime.efe import freefall_pick_place_verdict

        tray = _StubEntity(TRAY_LO, TRAY_HI)
        cup = _cup_at(0.15, 0.6, TRAY_HI[2] + 0.1)  # 悬空 10cm
        assert freefall_pick_place_verdict(cup, tray) is False

    def test_moving_cup_fails(self):
        from cloud_robotics_sim.runtime.efe import freefall_pick_place_verdict

        tray = _StubEntity(TRAY_LO, TRAY_HI)
        cup = _cup_at(0.15, 0.6, ON_TRAY_Z0, vel=(0.5, 0.0, 0.0))
        assert freefall_pick_place_verdict(cup, tray) is False

    def test_edge_xy_fails(self):
        from cloud_robotics_sim.runtime.efe import freefall_pick_place_verdict

        tray = _StubEntity(TRAY_LO, TRAY_HI)
        # 中心投影在盘外（x 越界超过 xy_tol）
        cup = _cup_at(0.35, 0.6, ON_TRAY_Z0)
        assert freefall_pick_place_verdict(cup, tray) is False


class TestCompiledConfig:
    """编译配置门：success 可构建且套件引用自洽。"""

    def test_success_condition_builds(self):
        import yaml

        from cloud_robotics_sim.core.success import (
            EfeVerdictCondition,
            create_success_condition,
        )

        cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
        cond = create_success_condition(cfg["success"])
        assert isinstance(cond, EfeVerdictCondition)
        assert cond.verdict_key == "freefall_verdict_pass"

    def test_suite_references_config(self):
        import yaml

        data = yaml.safe_load(SUITE_YAML.read_text(encoding="utf-8"))
        paths = [(SUITE_YAML.parent / rel).resolve() for rel in data["tasks"]]
        assert CONFIG.resolve() in paths
        for p in paths:
            assert p.is_file(), f"suite references missing config: {p}"
