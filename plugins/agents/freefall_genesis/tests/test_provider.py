"""openai-compatible provider 单测：纯函数 + 假传输，完全离线。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

_CORE_DIR = Path(__file__).resolve().parents[1] / "core"
if str(_CORE_DIR) not in sys.path:
    sys.path.insert(0, str(_CORE_DIR))

from freefall_genesis.openai_compatible import (  # noqa: E402
    OpenAICompatibleProvider,
    encode_request,
    iter_sse_content,
)
from freefall_genesis.vendor.providers.base import ProviderError  # noqa: E402
from freefall_genesis.vendor.types import Frame, Message  # noqa: E402


def _frame() -> Frame:
    return Frame(jpeg=b"\xff\xd8\xff", width=2, height=2, t=0.0, seq=0)


def _sse(*deltas: str, done: bool = True) -> list[bytes]:
    lines = []
    for d in deltas:
        payload = json.dumps({"choices": [{"delta": {"content": d}}]})
        lines.append(f"data: {payload}\n\n".encode())
    if done:
        lines.append(b"data: [DONE]\n\n")
    return lines


class TestEncodeRequest:
    def test_roles_and_images(self):
        req = encode_request(
            "qwen-vl-max",
            [Message("system", "sys"), Message("user", "task")],
            images=[_frame()],
        )
        assert req["model"] == "qwen-vl-max"
        assert req["stream"] is True
        assert req["messages"][0] == {"role": "system", "content": "sys"}
        user = req["messages"][1]
        assert user["role"] == "user"
        assert user["content"][0] == {"type": "text", "text": "task"}
        assert user["content"][1]["type"] == "image_url"
        assert user["content"][1]["image_url"]["url"].startswith("data:image/jpeg;base64,")

    def test_no_images(self):
        req = encode_request("m", [Message("user", "hi")])
        assert req["messages"][0]["content"] == [{"type": "text", "text": "hi"}]


class TestIterSSE:
    def test_deltas(self):
        out = "".join(iter_sse_content(iter(_sse("hel", "lo"))))
        assert out == "hello"

    def test_done_stops(self):
        lines = _sse("a") + [b"data: {\"choices\": [{\"delta\": {\"content\": \"late\"}}]}\n\n"]
        out = "".join(iter_sse_content(iter(lines)))
        assert out == "a"

    def test_garbage_skipped(self):
        lines = [b": ping\n\n", b"data: not-json\n\n", b"event: x\n\n"] + _sse("ok")
        assert "".join(iter_sse_content(iter(lines))) == "ok"

    def test_usage_frame_no_delta(self):
        lines = [b'data: {"usage": {"total_tokens": 3}}\n\n'] + _sse("x")
        assert "".join(iter_sse_content(iter(lines))) == "x"


def _collect(transport_lines, **kwargs):
    calls = {}

    def transport(url, headers, body):
        calls["url"] = url
        calls["headers"] = headers
        calls["body"] = json.loads(body)
        yield from transport_lines

    provider = OpenAICompatibleProvider(
        model="qwen-vl-max", api_key="test-key", transport=transport, **kwargs
    )
    return provider, calls


@pytest.mark.asyncio
async def test_stream_tokens_and_timing():
    provider, calls = _collect(_sse("pick ", "cup\n"))
    tokens = [t async for t in provider.stream([Message("user", "t")], images=[_frame()])]
    assert "".join(tokens) == "pick cup\n"
    assert calls["url"].endswith("/chat/completions")
    assert calls["headers"]["Authorization"] == "Bearer test-key"
    assert calls["body"]["model"] == "qwen-vl-max"
    assert provider.timing.headers_at is not None
    assert provider.timing.first_token_at is not None
    assert provider.timing.done_at is not None


@pytest.mark.asyncio
async def test_transport_error_becomes_provider_error():
    def boom(url, headers, body):
        raise ConnectionError("network down")
        yield  # pragma: no cover

    provider = OpenAICompatibleProvider(model="m", api_key="k", transport=boom)
    with pytest.raises(ProviderError):
        [t async for t in provider.stream([Message("user", "t")])]


def test_api_key_required():
    with pytest.raises(ProviderError):
        OpenAICompatibleProvider(model="m", api_key_env="FF_GENESIS_MISSING_ENV_VAR")


def test_from_vendor_env_mapping(monkeypatch):
    monkeypatch.setenv("DASHSCOPE_API_KEY", "sk-qwen")
    p = OpenAICompatibleProvider.from_vendor("dashscope", model="qwen-vl-max")
    assert "dashscope" in p.base_url
    assert p.api_key == "sk-qwen"
    with pytest.raises(ProviderError):
        OpenAICompatibleProvider.from_vendor("nope", model="x")


def test_deepseek_flash_preset(monkeypatch):
    """deepseek 预设：视觉版模型 ID + thinking 关闭进请求体。"""
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-ds")
    captured = {}

    def transport(url, headers, body):
        captured["url"] = url
        captured["body"] = json.loads(body)
        yield from _sse("done")

    provider = OpenAICompatibleProvider.deepseek_flash(transport=transport)

    async def run():
        return "".join([t async for t in provider.stream([Message("user", "t")])])

    import asyncio

    asyncio.run(run())
    assert provider.model == "deepseek-v4.1-flash"
    assert "api.deepseek.com" in captured["url"]
    assert captured["body"]["thinking"] == {"type": "disabled"}
