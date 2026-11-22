"""Embodied Olympics - Fun judge server (runs under the pinned ``.ofovenv``, MuJoCo 3.3.7).

Replays sim-row trajectories in the genuine upstream ``rfo`` world — the same
``World.step(raw)`` path the official grader replays in — and reports the
referee's verdict (stage latches under the family rules). This is the Phase 2
verdict layer for the 79 migrated Olympics tasks: the referee is the official
semantics, so a trajectory that passes here passes upstream.

Protocol (stdin/stdout, one JSON object per line)::

    {"cmd": "init", "sim_dir": "<task environment/sim dir>",
     "instance": "<path to instance.json>"}
      -> {"ok": true, "raw_dim": 151, "horizon_steps": 9000}
    {"cmd": "step_rows", "rows_b64": "<float64 [n, raw_dim]>"}
      -> {"ok": true, "done": false, "success": false, "outcome": null,
          "t": 1.23, "steps": 100}
    {"cmd": "shutdown"} -> {"ok": true}

The episode ends at the referee's verdict, the time limit, or when the row
batch runs out (``done`` false then; send more rows or ask ``verdict``).
"""

from __future__ import annotations

import base64
import importlib
import importlib.util
import io
import json
import os
import sys
from pathlib import Path

import numpy as np

WORLD = None  # the rfo World under judgement
CONTROL_DT = 0.01


def _boot(sim_dir: str) -> None:
    """Make rfo + the family module importable (mirrors tools/olympics_worlds)."""
    stage = Path(__file__).resolve().parents[2] / ".efe_stage"
    sim = Path(sim_dir)
    rfo_root = stage / "olympics_files_root"
    rfo_sim = stage / "olympics_base_root" / "opt" / "roboolympics"
    os.environ["RFO_SIM_DIR"] = str(rfo_sim)
    for p in (str(sim), str(rfo_root)):
        if p not in sys.path:
            sys.path.insert(0, p)
    # purge stale family modules so consecutive inits in one process are safe
    for name, mod in list(sys.modules.items()):
        f = getattr(mod, "__file__", None)
        if f and (str(sim) in f or str(rfo_root) in f):
            sys.modules.pop(name, None)


def _load_family(sim: Path, family: str):
    local = sim / "rfo_task.py"
    if local.is_file():
        mod_name = "rfo_task_judge"
        spec = importlib.util.spec_from_file_location(mod_name, local)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
        return mod
    return importlib.import_module(f"rfo.tasks.{family.replace('-', '_')}")


def cmd_init(args: dict) -> dict:
    """Build the upstream world for one task."""
    global WORLD, CONTROL_DT
    sim = Path(args["sim_dir"])
    instance = json.loads(Path(args["instance"]).read_text(encoding="utf-8"))
    _boot(str(sim))
    mod = _load_family(sim, instance.get("family", ""))
    task = mod.Task()
    from rfo.world import World

    WORLD = World(task, instance)
    CONTROL_DT = float(instance.get("t0", {}).get("control_dt", 0.01))
    return {
        "ok": True,
        "raw_dim": int(instance.get("t0", {}).get("raw_dim", 151)),
        "horizon_steps": int(instance.get("t0", {}).get("horizon_steps", 0)),
        "time_limit_s": float(instance.get("time_limit_s", 0.0)),
    }


def cmd_step_rows(args: dict) -> dict:
    """Step a batch of sim rows; stop early at the referee's verdict."""
    if WORLD is None:
        return {"ok": False, "error": "not initialized"}
    buf = base64.b64decode(args["rows_b64"])
    rows = np.load(io.BytesIO(buf))
    done = False
    success = False
    outcome = None
    stepped = 0
    for raw in rows:
        WORLD.step(np.asarray(raw, dtype=float))
        stepped += 1
        if WORLD.done:
            done = True
            success = bool(WORLD.success)
            ref = getattr(WORLD, "ref", None)
            outcome = getattr(ref, "failed", None)
            break
    return {
        "ok": True,
        "done": done,
        "success": success,
        "outcome": outcome,
        "t": WORLD.t,
        "steps": stepped,
    }


def cmd_verdict(_: dict) -> dict:
    """Current referee state without stepping further."""
    if WORLD is None:
        return {"ok": False, "error": "not initialized"}
    ref = getattr(WORLD, "ref", None)
    return {
        "ok": True,
        "done": bool(WORLD.done),
        "success": bool(WORLD.success),
        "outcome": getattr(ref, "failed", None),
        "t": WORLD.t,
    }


COMMANDS = {"init": cmd_init, "step_rows": cmd_step_rows, "verdict": cmd_verdict}


def main() -> int:
    """Read one JSON command per stdin line; answer on stdout."""
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            fn = COMMANDS.get(req.get("cmd"))
            if fn is None:
                out = {"ok": False, "error": f"unknown cmd {req.get('cmd')!r}"}
            else:
                out = fn(req)
        except Exception as exc:  # noqa: BLE001 -- the bridge needs the message
            out = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        sys.stdout.write(json.dumps(out) + "\n")
        sys.stdout.flush()
        if req.get("cmd") == "shutdown":
            break
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
