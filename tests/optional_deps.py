"""可选依赖守护 helper（新测试文件统一从这里取 skip 标记）。

已有测试文件使用的 `try/except HAS_*` 与 `pytest.importorskip` 风格继续
有效，不强制迁移；本模块供新文件与需要补守护的文件使用。

用法::

    from tests.optional_deps import genesis_only, HAS_TORCH

    pytestmark = genesis_only
"""

from __future__ import annotations

import importlib.util

import pytest


def has_module(name: str) -> bool:
    """模块是否可导入（不实际导入，无副作用）。"""
    return importlib.util.find_spec(name) is not None


HAS_GENESIS = has_module("genesis")
HAS_TORCH = has_module("torch")
HAS_TRIMESH = has_module("trimesh")
HAS_NUMPY = has_module("numpy")
HAS_MCP = has_module("mcp")
HAS_REDIS = has_module("redis")
HAS_XUVDB = has_module("xuvdb")
HAS_MANIFOLD3D = has_module("manifold3d")
HAS_COACD = has_module("coacd")
HAS_RSL_RL = has_module("rsl_rl")
HAS_ONNX = has_module("onnx")
HAS_ONNXRUNTIME = has_module("onnxruntime")
HAS_ONNXCONVERTER_COMMON = has_module("onnxconverter_common")
HAS_UNI_ROBOT_AGENT = has_module("uni_robot_agent")
HAS_FAKEREDIS_LUA = has_module("fakeredis") and has_module("lupa")

fakeredis_lua_only = pytest.mark.skipif(
    not HAS_FAKEREDIS_LUA, reason="fakeredis + lupa not installed"
)
mcp_only = pytest.mark.skipif(not HAS_MCP, reason="mcp extra not installed")
redis_only = pytest.mark.skipif(not HAS_REDIS, reason="k8s extra not installed (redis)")
genesis_only = pytest.mark.skipif(not HAS_GENESIS, reason="genesis-world not installed")
torch_only = pytest.mark.skipif(not HAS_TORCH, reason="torch not installed")
xuvdb_only = pytest.mark.skipif(not HAS_XUVDB, reason="xuvdb not installed")
fracture_only = pytest.mark.skipif(
    not HAS_MANIFOLD3D, reason="fracture extra not installed (manifold3d)"
)
#: Same condition as ``fracture_only``, for tests that use manifold3d as an
#: exact geometry cross-check rather than for fracture simulation.
manifold_only = fracture_only
coacd_only = pytest.mark.skipif(not HAS_COACD, reason="coacd not installed")
rsl_rl_only = pytest.mark.skipif(not HAS_RSL_RL, reason="rsl-rl-lib not installed")
deploy_only = pytest.mark.skipif(
    not (HAS_ONNX and HAS_ONNXRUNTIME and HAS_ONNXCONVERTER_COMMON),
    reason="deploy extra not installed (onnx/onnxruntime/onnxconverter-common)",
)
uni_robot_agent_only = pytest.mark.skipif(
    not HAS_UNI_ROBOT_AGENT,
    reason="agent extra not installed (uni-robot-agent)",
)
