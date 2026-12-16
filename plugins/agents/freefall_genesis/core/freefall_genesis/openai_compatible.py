"""openai-compatible 聊天补全流式 provider（stdlib 实现，零新依赖）。

Qwen-VL（DashScope compatible-mode）、Kimi vision（Moonshot）及任何
OpenAI 兼容端点共用一条路径：chat.completions + SSE 流。仓库 venv 无任何
HTTP 客户端且插件依赖不进 uv 锁，故用 http.client 手写薄传输层；同步
socket 在守护线程里读，经 asyncio.Queue 逐 token 上抛，保持 provider
协议的流式语义（解析器不等整段回复）。

测试离线：transport 可注入（协议：POST 字节流进、SSE 行迭代器出），
``iter_sse_content``/``encode_request`` 为纯函数直接单测。

密钥只经显式参数或环境变量注入，绝不落盘；错误信息过 vendor redact。
"""

from __future__ import annotations

import asyncio
import http.client
import json
import os
import threading
from collections.abc import Callable, Iterator
from typing import Any, AsyncIterator, Sequence
from urllib.parse import urlparse

from .vendor.providers.base import ProviderError, StreamTiming
from .vendor.redact import redact
from .vendor.types import Frame, Message, ToolSpec

Transport = Callable[[str, dict[str, str], bytes], Iterator[bytes]]

DEFAULT_BASE_URL = "https://api.openai.com/v1"
DEFAULT_TIMEOUT_S = 60.0

_VENDOR_ENV = {
    "dashscope": "DASHSCOPE_API_KEY",
    "moonshot": "MOONSHOT_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
    "openai": "OPENAI_API_KEY",
    # deepseek 只有视觉版可读图：deepseek-v4.1-flash（2026-09-10 原生多模态）
    # 或 deepseek-v4-flash-vision-exp；纯文本 flash/pro 不能用于本闭环。
    "deepseek": "DEEPSEEK_API_KEY",
}

_VENDOR_BASE = {
    "dashscope": "https://dashscope.aliyuncs.com/compatible-mode/v1",
    "moonshot": "https://api.moonshot.cn/v1",
    "openrouter": "https://openrouter.ai/api/v1",
    "openai": DEFAULT_BASE_URL,
    "deepseek": "https://api.deepseek.com/v1",
}


def encode_request(
    model: str,
    messages: list[Message],
    images: Sequence[Frame] = (),
    max_tokens: int = 800,
) -> dict[str, Any]:
    """messages + 帧 → chat.completions 请求体（纯函数）。"""
    content: list[dict[str, Any]] = []
    for msg in messages:
        if msg.role == "system":
            content.append({"role": "system", "content": msg.content})
            continue
        parts: list[dict[str, Any]] = [{"type": "text", "text": msg.content}]
        if msg is messages[-1]:
            for frame in images:
                parts.append({"type": "image_url", "image_url": {"url": frame.data_url()}})
        content.append({"role": msg.role, "content": parts})
    return {
        "model": model,
        "messages": content,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }


def iter_sse_content(lines: Iterator[bytes]) -> Iterator[str]:
    """SSE 字节行 → 增量文本 delta（纯函数；[DONE] 与 usage 帧跳过）。"""
    for raw in lines:
        line = raw.decode("utf-8", errors="replace").strip()
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if payload == "[DONE]":
            return
        try:
            data = json.loads(payload)
        except json.JSONDecodeError:
            continue
        for choice in data.get("choices", []):
            delta = (choice.get("delta") or {}).get("content")
            if delta:
                yield delta


def http_transport(timeout_s: float = DEFAULT_TIMEOUT_S) -> Transport:
    """默认传输：http.client POST，逐行 yield SSE 字节。"""

    def post(url: str, headers: dict[str, str], body: bytes) -> Iterator[bytes]:
        parsed = urlparse(url)
        if parsed.scheme != "https":
            raise ProviderError(f"refusing non-https endpoint: {parsed.scheme}://...")
        conn = http.client.HTTPSConnection(parsed.netloc, timeout=timeout_s)
        path = parsed.path or "/"
        if parsed.query:
            path += "?" + parsed.query
        conn.request("POST", path, body=body, headers=headers)
        resp = conn.getresponse()
        if resp.status != 200:
            snippet = redact(resp.read(4096).decode("utf-8", errors="replace"))
            conn.close()
            raise ProviderError(f"HTTP {resp.status}: {snippet}")
        try:
            while True:
                line = resp.readline()
                if not line:
                    break
                yield line
        finally:
            conn.close()

    return post


class OpenAICompatibleProvider:
    """OpenAI 兼容端点的流式 provider（实现 vendor Provider 协议）。"""

    supports_images = True
    supports_audio_in = False

    def __init__(
        self,
        model: str,
        base_url: str = DEFAULT_BASE_URL,
        api_key: str | None = None,
        api_key_env: str | None = None,
        transport: Transport | None = None,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        extra_body: dict | None = None,
    ) -> None:
        if api_key is None and api_key_env is not None:
            api_key = os.environ.get(api_key_env)
        if not api_key:
            raise ProviderError(
                f"api_key required (pass explicitly or set {_hint_env(api_key_env)})"
            )
        self.model = model
        self.name = f"openai-compatible:{model}"
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self._transport = transport or http_transport(timeout_s)
        self._extra_body = extra_body or {}
        self.timing = StreamTiming()

    @classmethod
    def from_vendor(cls, vendor: str, model: str, **kwargs) -> "OpenAICompatibleProvider":
        """按供应商预设构造：dashscope(Qwen-VL) / moonshot(Kimi) / openrouter /
        openai / deepseek（视觉版 deepseek-v4.1-flash 等）。"""
        env = _VENDOR_ENV.get(vendor)
        base = _VENDOR_BASE.get(vendor)
        if env is None or base is None:
            raise ProviderError(f"unknown vendor: {vendor}")
        return cls(model=model, base_url=base, api_key_env=env, **kwargs)

    @classmethod
    def deepseek_flash(cls, **kwargs) -> "OpenAICompatibleProvider":
        """deepseek-v4.1-flash 预设：原生多模态；关闭 thinking 保证首命令时延
        （freefall 实测 thinking 默认开会拖延首个动作并吃掉 max_tokens）。"""
        extra = {"thinking": {"type": "disabled"}}
        extra.update(kwargs.pop("extra_body", {}) or {})
        return cls.from_vendor("deepseek", model="deepseek-v4.1-flash", extra_body=extra, **kwargs)

    async def stream(
        self,
        messages: list[Message],
        *,
        images: Sequence[Frame] = (),
        tools: Sequence[ToolSpec] = (),
        max_tokens: int = 800,
    ) -> AsyncIterator[str]:
        self.timing = StreamTiming()
        body_dict = encode_request(self.model, messages, images, max_tokens)
        body_dict.update(self._extra_body)
        body = json.dumps(body_dict).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        queue: asyncio.Queue[bytes | None | Exception] = asyncio.Queue()
        loop = asyncio.get_running_loop()

        def worker() -> None:
            try:
                for line in self._transport(f"{self.base_url}/chat/completions", headers, body):
                    loop.call_soon_threadsafe(queue.put_nowait, line)
                loop.call_soon_threadsafe(queue.put_nowait, None)
            except Exception as exc:  # 跨线程上抛，主协程统一转 ProviderError
                loop.call_soon_threadsafe(queue.put_nowait, exc)

        threading.Thread(target=worker, daemon=True, name="freefall-genesis-provider").start()
        try:
            first = True
            while True:
                item = await queue.get()
                if item is None:
                    break
                if isinstance(item, Exception):
                    raise ProviderError(redact(str(item))) from item
                if first:
                    self.timing.mark_headers()  # 传输层首行到达 = 响应头已收
                    first = False
                for delta in iter_sse_content(iter([item])):
                    self.timing.mark_token()
                    yield delta
        finally:
            self.timing.mark_done()


def _hint_env(api_key_env: str | None) -> str:
    return api_key_env or "the provider's *_API_KEY env var"
