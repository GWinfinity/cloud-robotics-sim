"""Tests for scripts/k8s_submit_task.py (mocked redis, no network)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

MODULE_PATH = Path(__file__).resolve().parents[2] / "scripts" / "k8s_submit_task.py"
SPEC = importlib.util.spec_from_file_location(
    "k8s_submit_task_test_module", MODULE_PATH
)
assert SPEC is not None and SPEC.loader is not None
submit_mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(submit_mod)


def test_parse_params_and_reject_non_finite() -> None:
    """Numeric strings become numbers and non-finite values are rejected."""
    assert submit_mod.parse_param_items(["steps=500", "dt=0.01", "name=franka"]) == {
        "steps": 500,
        "dt": 0.01,
        "name": "franka",
    }
    for bad in ("no_equals", "=x", "x=nan", "x=inf"):
        with pytest.raises(ValueError):
            submit_mod.parse_param_items([bad])


def test_parse_artifact_argument_formats() -> None:
    """Both sha256-prefixed and bare 64-hex forms validate and normalize."""
    digest = "A" * 64
    expected = {"key": "inputs/mesh.glb", "sha256": "a" * 64}
    assert (
        submit_mod.parse_artifact_argument(f"inputs/mesh.glb=sha256:{digest}")
        == expected
    )
    assert submit_mod.parse_artifact_argument(f"inputs/mesh.glb={digest}") == expected
    for bad in ("missing-equals", "../bad=" + "a" * 64, "a=short"):
        with pytest.raises(ValueError):
            submit_mod.parse_artifact_argument(bad)


def test_main_pushes_expected_payload_without_leaking_password(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    """CLI LPUSHes one JSON payload containing optional reliability fields."""
    calls: list[tuple[str, Any]] = []

    class FakeRedisClient:
        def lpush(self, queue: str, payload: str) -> int:
            calls.append((queue, payload))
            return 1

    fake_client = FakeRedisClient()
    fake_redis = SimpleNamespace(
        Redis=SimpleNamespace(from_url=lambda url: fake_client)
    )
    monkeypatch.setitem(sys.modules, "redis", fake_redis)
    rc = submit_mod.main(
        [
            "--redis-url",
            "redis://:supersecretpw@localhost:6379/0",
            "--queue",
            "sim-tasks-cpu",
            "--type",
            "patent",
            "--param",
            "run=US821393",
            "--param",
            "steps=100",
            "--idempotency-key",
            "submit-1",
            "--artifact",
            "input=sha256:" + "b" * 64,
        ]
    )
    assert rc == 0
    assert len(calls) == 1
    queue, raw = calls[0]
    assert queue == "sim-tasks-cpu"
    payload = json.loads(raw)
    assert payload["params"] == {"run": "US821393", "steps": 100}
    assert payload["idempotency_key"] == "submit-1"
    assert payload["artifact_refs"][0]["sha256"] == "b" * 64
    captured = capsys.readouterr()
    assert "supersecretpw" not in captured.out + captured.err


def test_invalid_cli_argument_exits_with_error() -> None:
    """Invalid artifact digest fails via argparse without touching Redis."""
    with pytest.raises(SystemExit) as exc_info:
        submit_mod.main(["--type", "patent", "--artifact", "x=bad"])
    assert exc_info.value.code == 2
