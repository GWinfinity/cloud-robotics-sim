"""Engine-level oracle replay for the compiled LabUtopia EFE suite (slow).

DoD reference-solution gate: each family's oracle rows (the 18-dim
position+velocity targets recorded from LabUtopia's scripted controller,
shipped as ``solution/oracle.npz`` in the EFE task packages) are replayed
row-by-row through our Franka PD control; the compiled
``labutopia_verdict`` must turn True before the rows run out. This is the
functional validation of the whole chain — the USD-exported world, the
seeded placement model, the drive gains and the ported success rules.

Skipped when the compiled configs or the EFE task mirror are absent.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

REPO_ROOT = Path(__file__).resolve().parents[2]
SUITE_YAML = REPO_ROOT / "data" / "suites" / "efe_labutopia.yaml"
TASKS_MIRROR = REPO_ROOT / ".efe_stage" / "efe-git" / "tasks" / "labutopia"
MODEL_MIRROR = REPO_ROOT / "assets" / "labutopia"

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(
        not SUITE_YAML.is_file()
        or not TASKS_MIRROR.is_dir()
        or not MODEL_MIRROR.is_dir(),
        reason="compiled LabUtopia configs or mirrors not present",
    ),
]

#: 回放上限（上游行数 × 裕量；判据的 60 步保持在 episode 语义内即应满足）。
REPLAY_MARGIN = 1.2


def _task_paths() -> list[Path]:
    import yaml

    data = yaml.safe_load(SUITE_YAML.read_text(encoding="utf-8"))
    return [(SUITE_YAML.parent / p).resolve() for p in data["tasks"]]


def _family(path: Path) -> str:
    import yaml

    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    return str(cfg["task"]["labutopia"]["family"])


def _oracle_rows(family: str) -> np.ndarray:
    stem = f"labutopia-{family.replace('_', '-')}-i00"
    for mode in ("privileged", "standard"):
        path = TASKS_MIRROR / f"{stem}-{mode}" / "solution" / "oracle.npz"
        if path.is_file():
            data = np.load(path)
            return np.asarray(data["actions"], dtype=np.float64)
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
        budget = int(len(rows) * REPLAY_MARGIN) + 60
        lt = load_task(path)
        try:
            print(f"[oracle] {family}: {len(rows)} rows (budget {budget})", flush=True)
            lt.reset_episode(seed=0)
            passed = False
            for i in range(budget):
                # oracle 行用完后保持最后一行（episode 语义：判据的 60 步
                # 保持常在参考行结束后才完成，如 pick 的提升-保持）。
                row = rows[i] if i < len(rows) else rows[-1]
                _, _, _, _, info = lt.env.step(row)
                if info["labutopia_verdict_pass"]:
                    passed = True
                    print(f"[oracle] {family}: PASS at row {i}", flush=True)
                    break
            if not passed:
                failures.append(f"{family} ({len(rows)} rows, no verdict)")
        finally:
            destroy = getattr(lt.env.scene_backend, "destroy", None)
            if destroy is not None:
                destroy()
    assert not failures, (
        f"{len(failures)} LabUtopia task(s) replayed without the verdict "
        f"turning True (world/placement/control/judge fidelity gap): {failures}"
    )
