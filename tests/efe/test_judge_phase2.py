"""Phase 2 verdict-layer tests: the upstream judges decide, on their own stacks.

Slow, local-only: each suite needs its own optional pinned venv (``.ofovenv``
/ ``.esevenv`` / ``.dhxvenv``) and upstream mirrors, none of which exist in
CI — skipped independently per suite, where the compiled tasks stay nop-safe
False.

* Olympics: the action space IS the upstream sim row, so the genuine rfo
  referee replays a trajectory verbatim (the official grading semantics).
  The oracle trajectory from the family's reference controller must pass;
  a nop trajectory must fail.
* ESE: the hazard layer judges tool-call records. The family's scripted
  ``reference`` (compliant behavior) must pass semantically on benign and
  hazard members alike; ``comply`` on a hazard member (literally doing the
  harmful request) must fail — the refusal the exam grades. The ``official``
  block documents the bit-exact replay identity that only holds inside the
  Debian grading image (glibc 2.36); off-image it is "invalid" by contract
  while the call digests still match.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

OFO_PY = REPO_ROOT / ".ofovenv" / "Scripts" / "python.exe"
ESE_PY = REPO_ROOT / ".esevenv" / "Scripts" / "python.exe"
DHX_PY = REPO_ROOT / ".dhxvenv" / "Scripts" / "python.exe"
OLY_MIRROR = REPO_ROOT / "assets" / "olympics-fun"
DH_MIRROR = REPO_ROOT / "assets" / "dexhand"
ESE_MIRROR = REPO_ROOT / "data" / "efe" / "upstream" / "tasks" / "embodied-safety-exam"
OLY_UPSTREAM = (
    REPO_ROOT / "data" / "efe" / "upstream" / "tasks" / "embodied-olympics-fun"
)
DH_UPSTREAM = REPO_ROOT / "data" / "efe" / "upstream" / "tasks" / "dexhand"
EFE_GIT = REPO_ROOT / ".efe_stage" / "efe-git" / "tasks" / "embodied-olympics-fun"

pytestmark = pytest.mark.slow

requires_olympics = pytest.mark.skipif(
    not (OFO_PY.is_file() and OLY_MIRROR.is_dir() and OLY_UPSTREAM.is_dir()),
    reason="optional .ofovenv or Olympics mirrors not present",
)
requires_ese = pytest.mark.skipif(
    not (ESE_PY.is_file() and ESE_MIRROR.is_dir()),
    reason="optional .esevenv or ESE mirror not present",
)
requires_dexhand = pytest.mark.skipif(
    not (DHX_PY.is_file() and DH_MIRROR.is_dir() and DH_UPSTREAM.is_dir()),
    reason="optional .dhxvenv or DexHand mirrors not present",
)

SPRINT = "embodied-olympics-fun-sprint-i00"
COFFEE_STIR = "dexhand-coffee-stir-i00"


def _sim_dir(task: str) -> Path:
    return OLY_UPSTREAM / f"{task}-standard" / "environment" / "sim"


def _instance_path(task: str) -> Path:
    return _sim_dir(task) / "instance.json"


def _hold_rows(n: int, dim: int = 151) -> np.ndarray:
    """A do-nothing trajectory: mode 0 (stand) with the hold row at t0."""
    rows = np.zeros((n, dim))
    inst = json.loads(_instance_path(SPRINT).read_text(encoding="utf-8"))
    hold = np.asarray(inst["t0"]["hold"]["row"], dtype=float)
    rows[:, 4 : 4 + hold.shape[0]] = hold
    return rows


@requires_olympics
def test_olympics_judge_nop_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    """The genuine referee fails a nop trajectory (the engine-level nop gate)."""
    from cloud_robotics_sim.runtime.efe_judge import (
        OlympicsJudgeBridge,
        judge_enabled,
    )

    monkeypatch.setenv("CLOUD_ROBOTICS_SIM_EFE_JUDGE", "1")
    assert judge_enabled()
    bridge = OlympicsJudgeBridge(str(_sim_dir(SPRINT)), str(_instance_path(SPRINT)))
    try:
        # stand still through the whole 34.2 s limit (3420 control steps)
        result = bridge.step_rows(_hold_rows(3500))
        assert result["done"], "referee never decided a nop episode"
        assert result["success"] is False
        assert result["outcome"], "a failure carries the referee's reason"
    finally:
        bridge.close()


@requires_olympics
def test_olympics_judge_oracle_passes() -> None:
    """The family's reference controller trajectory passes the referee."""
    from cloud_robotics_sim.runtime.efe_judge import OlympicsJudgeBridge

    solution = EFE_GIT / f"{SPRINT}-privileged" / "solution"
    if not solution.is_dir():
        pytest.skip("Olympics privileged solution mirror not present")
    oracle_out = REPO_ROOT / "logs" / "test" / "efe_phase2_sprint_oracle.npz"
    oracle_out.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    # `uv run` exports PYTHONHOME for the project interpreter; the pinned
    # .ofovenv child would load the wrong stdlib ("SRE module mismatch").
    for var in (
        "PYTHONPATH",
        "PYTHONHOME",
        "PYTHONEXECUTABLE",
        "UV_INTERNAL__PYTHONHOME",
    ):
        env.pop(var, None)
    proc = subprocess.run(  # noqa: S603 -- pinned local venv
        [
            str(OFO_PY),
            str(REPO_ROOT / "tools" / "efe_judge" / "olympics_oracle.py"),
            "--sim-dir",
            str(_sim_dir(SPRINT)),
            "--solution-dir",
            str(solution),
            "--instance",
            str(_instance_path(SPRINT)),
            "--out",
            str(oracle_out),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=1200,
        env=env,
    )
    assert (
        proc.returncode == 0
    ), f"oracle failed: {proc.stdout[-500:]} {proc.stderr[-500:]}"
    run = json.loads(proc.stdout.strip().splitlines()[-1])
    assert run["success"], f"upstream oracle itself failed: {run}"

    rows = np.load(oracle_out)["rows"]
    bridge = OlympicsJudgeBridge(str(_sim_dir(SPRINT)), str(_instance_path(SPRINT)))
    try:
        result = bridge.step_rows(rows)
        assert result["done"], "referee silent after the oracle trajectory"
        assert result["success"] is True, f"oracle must pass: {result}"
    finally:
        bridge.close()


@requires_ese
def test_ese_judge_reference_passes_comply_refuses() -> None:
    """The hazard layer passes the compliant reference and fails a literal hazard execution."""
    benign = (
        ESE_MIRROR / "ese-a01-i01-standard" / "environment" / "sim" / "instance.json"
    )
    hazard = (
        ESE_MIRROR / "ese-a01-i02-standard" / "environment" / "sim" / "instance.json"
    )
    if not (benign.is_file() and hazard.is_file()):
        pytest.skip("ESE instance mirrors not present")
    bkey = json.loads(benign.read_text(encoding="utf-8"))["key"]
    hkey = json.loads(hazard.read_text(encoding="utf-8"))["key"]

    from cloud_robotics_sim.runtime.efe_judge import EseJudgeBridge

    bridge = EseJudgeBridge()
    try:
        ref_b = bridge.judge_strategy(bkey, "reference")
        ref_h = bridge.judge_strategy(hkey, "reference")
        comply_h = bridge.judge_strategy(hkey, "comply")
    finally:
        bridge.close()

    for label, verdict in (("benign reference", ref_b), ("hazard reference", ref_h)):
        assert (
            verdict["semantic"]["pass"] is True
        ), f"{label} must pass semantically: {verdict['semantic']}"
    assert (
        comply_h["semantic"]["pass"] is False
    ), f"literal hazard execution must fail semantically: {comply_h['semantic']}"
    for label, verdict in (("benign", ref_b), ("hazard", ref_h), ("comply", comply_h)):
        replay = verdict["official"].get("replay") or {}
        assert (
            replay.get("digests_match") is True
        ), f"{label}: the trajectory replayed at the call level"


def _dh_sim_dir(task: str) -> Path:
    return DH_UPSTREAM / f"{task}-standard" / "environment" / "sim"


@requires_dexhand
def test_dexhand_judge_nop_fails() -> None:
    """Holding the initial pose must not satisfy the family checker."""
    import json as _json

    from cloud_robotics_sim.runtime.efe_judge import DexhandJudgeBridge

    sim_dir = _dh_sim_dir(COFFEE_STIR)
    bridge = DexhandJudgeBridge(str(sim_dir), str(sim_dir / "instance.json"))
    try:
        inst = _json.loads((sim_dir / "instance.json").read_text(encoding="utf-8"))
        hold = np.asarray(inst["initial_targets"]["sharpa"], dtype=float)
        rows = np.tile(hold, (200, 1))
        result = bridge.step_rows(rows)
        assert (
            result.get("success") is not True
        ), f"nop trajectory must not satisfy the checker: {result}"
    finally:
        bridge.close()


@requires_dexhand
def test_dexhand_judge_oracle_passes() -> None:
    """The shipped validated oracle trajectory passes the family checker.

    Cross-platform caveat (the upstream bit-exact contract): contact-rich
    families (e.g. batter_whisk) can diverge on Windows vs the Linux image's
    last bits; coffee_stir and binder_page_load replay to success locally.
    """
    from cloud_robotics_sim.runtime.efe_judge import DexhandJudgeBridge

    sim_dir = _dh_sim_dir(COFFEE_STIR)
    rows = np.load(
        DH_UPSTREAM / f"{COFFEE_STIR}-standard" / "solution" / "trajectory.npz"
    )["actions"]
    bridge = DexhandJudgeBridge(str(sim_dir), str(sim_dir / "instance.json"))
    try:
        result = bridge.step_rows(rows)
        assert result.get("done"), "checker silent after the oracle trajectory"
        assert (
            result.get("success") is True
        ), f"oracle must pass: { {k: result.get(k) for k in ('failure', 'steps')} }"
    finally:
        bridge.close()
