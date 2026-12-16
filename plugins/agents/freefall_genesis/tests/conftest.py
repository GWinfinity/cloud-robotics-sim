"""freefall_genesis 测试共享夹具：sys.path 注入 + 无 Genesis 的 fake。

fake 只实现 duck-typed 方法面（相机 render 返回 1.5.1 的 4 元组），
测试不需要 GPU、不初始化仿真、不访问网络。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

_CORE_DIR = Path(__file__).resolve().parents[1] / "core"
if str(_CORE_DIR) not in sys.path:
    sys.path.insert(0, str(_CORE_DIR))

from freefall_genesis.vendor.capture_gate import encode_jpeg  # noqa: E402
from freefall_genesis.vendor.types import Frame  # noqa: E402


class FakeCamera:
    """genesis.vis.camera.Camera 的最小 duck 类型（1.5.1 render 4 元组）。"""

    def __init__(
        self,
        height: int = 120,
        width: int = 160,
        seed: int = 0,
        transform: np.ndarray | None = None,
        intrinsics: np.ndarray | None = None,
    ) -> None:
        self.height = height
        self.width = width
        self.rng = np.random.default_rng(seed)
        self.render_calls = 0
        self.transform = np.eye(4) if transform is None else np.asarray(transform, dtype=np.float64)
        if intrinsics is None:
            f = 0.5 * width
            intrinsics = np.array([[f, 0.0, width / 2], [0.0, f, height / 2], [0.0, 0.0, 1.0]])
        self.intrinsics = np.asarray(intrinsics, dtype=np.float64)

    def render(self, rgb=True, depth=False, segmentation=False, colorize_seg=False, normal=False):
        self.render_calls += 1
        rgb_arr = self.rng.integers(0, 255, (self.height, self.width, 3), dtype=np.uint8)
        return rgb_arr, None, None, None


def make_frame(width: int = 160, height: int = 120, seed: int = 0, t: float = 0.0, seq: int = 0) -> Frame:
    """从随机噪声构造一个 vendor Frame。"""
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 255, (height, width, 3), dtype=np.uint8)
    pil = Image.fromarray(arr)
    return Frame(
        jpeg=encode_jpeg(pil, quality=70),
        width=width,
        height=height,
        t=t,
        seq=seq,
        changed=True,
        diff=255.0,
        label="fake",
    )


class StaticFrameSource:
    """FrameSource 协议的离线实现：永远返回同一帧。"""

    def __init__(self, frame: Frame) -> None:
        self._frame = frame

    def newest(self) -> Frame | None:
        return self._frame

    def latest(self, n: int = 1) -> list[Frame]:
        return [self._frame]


@pytest.fixture()
def fake_camera() -> FakeCamera:
    return FakeCamera()


@pytest.fixture()
def static_frames() -> StaticFrameSource:
    return StaticFrameSource(make_frame())
