"""观测端：Genesis 相机 → vendor Frame（变化门控 + JPEG 编码）。

把 freefall 的屏幕流换成仿真相机：每次物理步进后 ``capture()`` 一次，
渲染 RGB → Pillow → ChangeGate（与上一帧差异过小且未过心跳期则丢弃）→
JPEG 编码的 ``Frame``。给 planner 的永远是最新已保留帧，和 freefall 的
"只发变化帧"语义一致。
"""

from __future__ import annotations

import io
from collections import deque
from collections.abc import Callable
from typing import Any

import numpy as np
from PIL import Image

from .vendor.capture_gate import ChangeGate, downscale, encode_jpeg
from .vendor.clock import SessionClock
from .vendor.types import DisplayGeometry, Frame

_DISPLAY = DisplayGeometry(display_id=0, x=0.0, y=0.0, width_pt=0.0, height_pt=0.0, scale=1.0)


class GenesisFrameSource:
    """包装 ``genesis.vis.camera.Camera``。惰性：首次 capture 才渲染。"""

    def __init__(
        self,
        camera: Any,
        clock: SessionClock | None = None,
        gate: ChangeGate | None = None,
        max_edge: int = 1280,
        keep: int = 8,
        object_aabb: Callable[[str], tuple[tuple[float, float, float], tuple[float, float, float]] | None]
        | None = None,
        near: float = 0.05,
        inspect_margin_px: int = 40,
    ) -> None:
        self.camera = camera
        self.clock = clock or SessionClock()
        self.gate = gate or ChangeGate(threshold=1.5, heartbeat_s=2.0)
        self.max_edge = max_edge
        self._buf: deque[Frame] = deque(maxlen=keep)
        self._seq = 0
        # inspect 裁剪：物体名 → 世界 AABB（由场景适配层注入）
        self._object_aabb = object_aabb
        self._near = near
        self._inspect_margin = inspect_margin_px

    def capture(self) -> Frame | None:
        """渲染当前帧并过变化门控；被门控丢弃时返回 None。"""
        arr, _, _, _ = self.camera.render(rgb=True)
        img = np.asarray(arr)
        if img.ndim == 4:
            img = img[0]
        pil = Image.fromarray(img)
        t = self.clock.now()
        keep, changed, score = self.gate.check(pil, t)
        if not keep:
            return None
        small = downscale(pil, self.max_edge)
        frame = Frame(
            jpeg=encode_jpeg(small, quality=70),
            width=small.width,
            height=small.height,
            t=t,
            seq=self._seq,
            display=_DISPLAY,
            changed=changed,
            diff=score,
            label="camera",
        )
        self._seq += 1
        self._buf.append(frame)
        return frame

    def newest(self) -> Frame | None:
        return self._buf[-1] if self._buf else None

    def latest(self, n: int = 1) -> list[Frame]:
        if not self._buf:
            self.capture()
        return list(self._buf)[-n:] if self._buf else []

    def decode(self, frame: Frame) -> Image.Image:
        """调试用：把 Frame 的 JPEG 载荷还原为 PIL 图。"""
        return Image.open(io.BytesIO(frame.jpeg))

    def inspect_object(self, name: str) -> Frame | None:
        """按物体世界 AABB 投影裁剪近距离观测帧（freefall inspect 的机器人版）。

        投影约定与 uni_robot backend 对齐：genesis 相机为 OpenGL 约定
        （z 向后），对 world-from-cam 的第 2、3 列取负得光学系
        （z 向前, y 向下），再按针孔模型 u = fx·x/z + cx, v = fy·y/z + cy。
        8 个 AABB 角点中 z <= near 的丢弃；一个都没剩下则返回 None。
        """
        if self._object_aabb is None:
            return None
        box = self._object_aabb(name)
        if box is None:
            return None
        arr, _, _, _ = self.camera.render(rgb=True)
        img = np.asarray(arr)
        if img.ndim == 4:
            img = img[0]
        pil = Image.fromarray(img)
        t_wc = np.asarray(self.camera.transform, dtype=np.float64).reshape(4, 4)
        k = np.asarray(self.camera.intrinsics, dtype=np.float64).reshape(3, 3)
        lo, hi = (np.asarray(b, dtype=np.float64).reshape(3) for b in box)
        corners = np.array(
            [[x, y, z, 1.0] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
        )
        p_cam = (np.linalg.inv(t_wc) @ corners.T).T[:, :3]  # OpenGL：z 向后
        z_forward = -p_cam[:, 2]
        valid = z_forward > self._near
        if not np.any(valid):
            return None
        pts = p_cam[valid]
        zf = z_forward[valid]
        u = k[0, 0] * pts[:, 0] / zf + k[0, 2]
        v = -k[1, 1] * pts[:, 1] / zf + k[1, 2]  # OpenGL y 向上，图像 v 向下
        m = self._inspect_margin
        x0 = int(max(0, np.floor(u.min()) - m))
        y0 = int(max(0, np.floor(v.min()) - m))
        x1 = int(min(pil.width, np.ceil(u.max()) + m))
        y1 = int(min(pil.height, np.ceil(v.max()) + m))
        if x1 - x0 < 8 or y1 - y0 < 8:
            return None
        crop = pil.crop((x0, y0, x1, y1))
        t = self.clock.now()
        frame = Frame(
            jpeg=encode_jpeg(crop, quality=75),
            width=crop.width,
            height=crop.height,
            t=t,
            seq=self._seq,
            display=_DISPLAY,
            changed=True,
            diff=255.0,
            label=f"inspect:{name}",
        )
        self._seq += 1
        return frame
