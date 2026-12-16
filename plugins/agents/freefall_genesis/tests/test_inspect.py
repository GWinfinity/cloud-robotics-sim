"""inspect 裁剪单测：AABB→像素投影的约定验证 + loop 集成。离线。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

_CORE_DIR = Path(__file__).resolve().parents[1] / "core"
if str(_CORE_DIR) not in sys.path:
    sys.path.insert(0, str(_CORE_DIR))

from freefall_genesis.gate import ObjectInfo, SafetyGate  # noqa: E402
from freefall_genesis.host import EpisodeHost  # noqa: E402
from freefall_genesis.observe import GenesisFrameSource  # noqa: E402
from freefall_genesis.vendor.providers.fake import FakeProvider  # noqa: E402
from freefall_genesis.vendor.types import Frame  # noqa: E402

from conftest import FakeCamera  # noqa: E402

# 相机放世界原点、朝向 -z（world-from-cam = I），fx=fy=100, c=(50,50)
_K = np.array([[100.0, 0.0, 50.0], [0.0, 100.0, 50.0], [0.0, 0.0, 1.0]])


def _source(aabb_map, margin=0, width=100, height=100):
    cam = FakeCamera(height=height, width=width, transform=np.eye(4), intrinsics=_K)
    return GenesisFrameSource(
        cam,
        object_aabb=lambda name: aabb_map.get(name),
        inspect_margin_px=margin,
    )


class TestInspectCrop:
    def test_projection_rect(self):
        # 物体在相机前方 1m：x∈[0,0.2], y∈[-0.1,0.1], z∈[-1.1,-0.9]
        src = _source({"cup": ((0.0, -0.1, -1.1), (0.2, 0.1, -0.9))})
        frame = src.inspect_object("cup")
        assert frame is not None
        # u = 100·x/zf + 50 ∈ [50, 72.22]；v = -100·y/zf + 50 ∈ [38.89, 61.11]
        # x0=floor(50)=50, y0=floor(38.89)=38, x1=ceil(72.22)=73, y1=ceil(61.11)=62
        assert frame.width == 73 - 50
        assert frame.height == 62 - 38
        assert frame.label == "inspect:cup"

    def test_margin_expands(self):
        src = _source({"cup": ((0.0, -0.1, -1.1), (0.2, 0.1, -0.9))}, margin=10)
        frame = src.inspect_object("cup")
        assert frame is not None
        assert frame.width == 73 - 50 + 20
        assert frame.height == 62 - 38 + 20

    def test_behind_camera_returns_none(self):
        src = _source({"cup": ((0.0, -0.1, 0.9), (0.2, 0.1, 1.1))})  # z>0 在相机后方
        assert src.inspect_object("cup") is None

    def test_unknown_object_returns_none(self):
        src = _source({})
        assert src.inspect_object("ghost") is None

    def test_no_resolver_returns_none(self):
        cam = FakeCamera(transform=np.eye(4), intrinsics=_K)
        src = GenesisFrameSource(cam)  # 未注入 object_aabb
        assert src.inspect_object("cup") is None


class TestInspectLoopIntegration:
    @pytest.mark.asyncio
    async def test_crop_reaches_next_turn(self, static_frames):
        crop = Frame(jpeg=b"\xff\xd8\xff", width=4, height=4, t=0.0, seq=99, label="inspect:cup")

        class Source:
            def __init__(self, base):
                self._base = base

            def newest(self):
                return self._base.newest()

            def latest(self, n: int = 1):
                return self._base.latest(n)

            def inspect_object(self, name):
                return crop if name == "cup" else None

        scripts = ['inspect cup\nwait 1', 'done "fin"']
        provider = FakeProvider(script=scripts)
        host = EpisodeHost(
            frames=Source(static_frames),
            gate=SafetyGate(objects={"cup": ObjectInfo("cup")}, autonomous=True),
        )
        result = await host.episode("look at the cup", provider)
        assert result.done
        # 第二轮请求应带 2 帧：latest(1) + inspect 裁剪
        assert len(provider.calls) == 2
        assert provider.calls[1]["images"] == 2
