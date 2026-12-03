"""Engine-level oracle replay for the compiled AM-Bench EFE suite (slow).

DoD reference-solution gate: each task's upstream oracle rows (the
privileged/standard solution trajectories shipped in the EFE task
packages) are replayed row-by-row through our kinematic-base + DLS-IK
servo; the compiled ``ambench_verdict`` must turn True before the rows
run out. This is the functional validation of the oracle-inferred
layouts (``tools/ambench_layout.py``) — a wrong wall/mechanism pose makes
the reference solution miss the success region.

Skipped when the compiled configs or the EFE task mirror are absent.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

REPO_ROOT = Path(__file__).resolve().parents[2]
SUITE_YAML = REPO_ROOT / "data" / "suites" / "efe_ambench.yaml"
TASKS_MIRROR = REPO_ROOT / ".efe_stage" / "efe-git" / "tasks" / "ambench"
MODEL_MIRROR = REPO_ROOT / "assets" / "ambench"

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(
        not SUITE_YAML.is_file()
        or not TASKS_MIRROR.is_dir()
        or not MODEL_MIRROR.is_dir(),
        reason="compiled AM-Bench configs or mirrors not present",
    ),
]

#: 每家族放宽的 oracle 回放上限（上游行数 × 裕量；判据在 episode 语义内
#: 即应满足，裕量吸收跨控制器跟踪差）。
REPLAY_BUDGET = {
    "press_button": 1400,
    "push_slider": 1800,
    "rotate_valve": 1400,
    "pull_lever": 1400,
    "peg_in_hole": 1400,
    "open_door": 800,
    "cabinet_pick_place": 3200,
    "lemon_harvesting": 2200,
    "ndt": 1600,
}


def _task_paths() -> list[Path]:
    import yaml

    data = yaml.safe_load(SUITE_YAML.read_text(encoding="utf-8"))
    return [(SUITE_YAML.parent / p).resolve() for p in data["tasks"]]


def _family(path: Path) -> str:
    import yaml

    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    return str(cfg["task"]["ambench"]["task"])


def _oracle_rows(family: str) -> np.ndarray:
    stem = f"ambench-{family.replace('_', '-')}-fahexa-i00"
    for mode in ("privileged", "standard"):
        for fname in ("oracle_actions.npy", "oracle_qpos.npy"):
            path = TASKS_MIRROR / f"{stem}-{mode}" / "solution" / fname
            if path.is_file():
                return np.load(path).astype(np.float64)
    raise FileNotFoundError(f"oracle rows missing for {family}")


def test_oracle_rows_satisfy_verdicts() -> None:
    """Replay each family's oracle rows; the verdict must turn True."""
    pytest.importorskip("genesis")
    import cloud_robotics_sim.runtime.main  # noqa: F401
    from cloud_robotics_sim.core.task_loader import load_task

    failures: list[str] = []
    for path in _task_paths():
        family = _family(path)
        rows = _oracle_rows(family)
        budget = min(len(rows), REPLAY_BUDGET.get(family, len(rows)))
        lt = load_task(path)
        try:
            print(f"[oracle] {family}: {budget} rows", flush=True)
            lt.reset_episode(seed=0)
            passed = False
            for i in range(budget):
                _, _, _, _, info = lt.env.step(rows[i])
                if info["ambench_verdict_pass"]:
                    passed = True
                    print(f"[oracle] {family}: PASS at row {i}", flush=True)
                    break
            if not passed:
                failures.append(f"{family} ({budget} rows, no verdict)")
        finally:
            destroy = getattr(lt.env.scene_backend, "destroy", None)
            if destroy is not None:
                destroy()
    assert not failures, (
        f"{len(failures)} AM-Bench task(s) replayed without the verdict "
        f"turning True (layout/controller fidelity gap): {failures}"
    )
