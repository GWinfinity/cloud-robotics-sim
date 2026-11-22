"""Generate an upstream oracle trajectory for one Olympics - Fun task.

Runs the family's reference controller (``solution/oracle.py``, closed loop
through the privileged session) under the pinned ``.ofovenv`` and writes the
sim-row trajectory plus the run status. Used by the Phase 2 achievability
tests: these rows must make the referee verdict pass in
:mod:`tools.efe_judge.olympics_server`.

Usage::

    .ofovenv/Scripts/python.exe tools/efe_judge/olympics_oracle.py \
        --sim-dir <task environment/sim> --solution-dir <privileged solution dir> \
        --instance <instance.json> --out <trajectory.npz>
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np


def main() -> int:
    """Drive the family oracle and save the row trajectory."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sim-dir", required=True)
    ap.add_argument("--solution-dir", required=True)
    ap.add_argument("--instance", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    stage = Path(__file__).resolve().parents[2] / ".efe_stage"
    sim = Path(args.sim_dir)
    solution = Path(args.solution_dir)
    rfo_root = stage / "olympics_files_root"
    rfo_sim = stage / "olympics_base_root" / "opt" / "roboolympics"
    os.environ["RFO_SIM_DIR"] = str(rfo_sim)
    for p in (str(solution), str(sim), str(rfo_root)):
        if p not in sys.path:
            sys.path.insert(0, p)

    from rcb_rfo import Session  # noqa: PLC0415

    spec = importlib.util.spec_from_file_location("oracle", solution / "oracle.py")
    oracle = importlib.util.module_from_spec(spec)
    sys.modules["oracle"] = oracle
    spec.loader.exec_module(oracle)

    session = Session(args.instance)
    oracle.solve(session)
    status = session.status()
    rows = np.asarray(session.rows, dtype=np.float64)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out,
        rows=rows,
        **{
            k: np.asarray(v)
            for k, v in status.items()
            if isinstance(v, (int, float, bool))
        },
    )
    print(
        json.dumps(
            {
                "success": bool(status.get("success")),
                "failed": bool(status.get("failed")),
                "steps": int(status.get("steps", rows.shape[0])),
                "rows": int(rows.shape[0]),
            }
        )
    )
    return 0 if status.get("success") else 1


if __name__ == "__main__":
    raise SystemExit(main())
