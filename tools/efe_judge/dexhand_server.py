"""DexHandExam judge server (runs under the pinned ``.dhxvenv``, MuJoCo 3.4.0).

Replays actuator-row trajectories in the genuine upstream family Session —
the same ``Session.step(row)`` path the standard-mode service executes and
the verifier replays — and reports the family checker's verdict. 28 composed
tasks ship a validated oracle trajectory (``solution/trajectory.npz``, the
``actions`` block); the Phase 2 achievability tests replay it here.

Protocol (stdin/stdout, one JSON object per line; same shape as the
Olympics server)::

    {"cmd": "init", "sim_dir": "<task environment/sim dir>",
     "instance": "<path to instance.json>"}
      -> {"ok": true, "action_dim": 58, "control_hz": 50, "max_steps": 7500}
    {"cmd": "step_rows", "rows_b64": "<float64 [n, action_dim]>"}
      -> {"ok": true, "done": true, "success": false, "failure": "…",
          "steps": 1916}
"""

from __future__ import annotations

import base64
import importlib
import importlib.util
import inspect
import io
import json
import os
import sys
from pathlib import Path

import numpy as np

SESSION = None  # the upstream family Session under judgement


def _boot(sim_dir: str) -> None:
    """Make the family runtime + shared modules importable."""
    stage = Path(__file__).resolve().parents[2] / ".efe_stage"
    sim = Path(sim_dir)
    files = stage / "dexhand_files_root"
    shared = files / "privileged" / "environment"
    os.environ.setdefault(
        "DEXHAND_ASSET_DIR",
        str(stage / "dexhand_base_root" / "opt" / "dexhand" / "hand"),
    )
    os.environ.setdefault(
        "WUJI_ASSET_DIR",
        str(stage / "dexhand_base_root" / "opt" / "dexhand" / "wuji_v2_2"),
    )
    os.environ.setdefault(
        "TIANJI_ASSET_DIR",
        str(stage / "dexhand_base_root" / "opt" / "dexhand" / "tianji"),
    )
    os.environ.setdefault(
        "DEXHAND_TIANJI_DIR",
        str(stage / "dexhand_base_root" / "opt" / "dexhand" / "tianji"),
    )
    os.environ.setdefault("DEXHAND_HAND", "sharpa")
    # task dir first (its scene.py/runtime.py shadow the shared ones);
    # move-to-front, and purge stale family modules between inits
    for p in reversed((sim, shared, files / "sim")):
        s = str(p)
        while s in sys.path:
            sys.path.remove(s)
        sys.path.insert(0, s)
    roots = (str(sim).replace("\\", "/"), str(files).replace("\\", "/"))
    for name, mod in list(sys.modules.items()):
        f = getattr(mod, "__file__", None)
        if f and str(f).replace("\\", "/").startswith(roots):
            sys.modules.pop(name, None)


def _load_runtime(sim: Path):
    local = sim / "runtime.py"
    shared = (
        Path(__file__).resolve().parents[2]
        / ".efe_stage"
        / "dexhand_files_root"
        / "privileged"
        / "environment"
        / "runtime.py"
    )
    path = local if local.is_file() else shared
    if not path.is_file():
        raise FileNotFoundError(f"runtime.py 缺失: {local} / {shared}")
    mod_name = "dexhand_judge_runtime"
    spec = importlib.util.spec_from_file_location(mod_name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    relax = getattr(mod, "load_spec", None)
    if relax is not None:

        def relaxed(instance, _orig=relax):
            sp = _orig(instance)
            hashes = sp.get("model_sha256")
            if isinstance(hashes, dict):
                hashes.clear()
            return sp

        mod.load_spec = relaxed
    return mod


def cmd_init(args: dict) -> dict:
    """Build the upstream family Session for one task."""
    global SESSION
    sim = Path(args["sim_dir"])
    instance = json.loads(Path(args["instance"]).read_text(encoding="utf-8"))
    _boot(str(sim))
    mod = _load_runtime(sim)
    family = instance.get("id") or sim.parents[1].name
    os.environ["RCB_TASK"] = family
    cls = mod.Session
    kwargs = {
        "task": family,
        "instance": str(sim / "instance.json"),
        "hand": "sharpa",
    }
    sig = inspect.signature(cls)
    accepted = {
        k: v
        for k, v in kwargs.items()
        if k in sig.parameters
        or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    }
    try:
        SESSION = cls(**accepted)
    except (TypeError, ValueError):
        SESSION = cls()
    return {
        "ok": True,
        "action_dim": int(
            getattr(
                SESSION,
                "action_dim",
                np.asarray(getattr(SESSION, "initial_targets", [0])).shape[0],
            )
        ),
        "control_dt": float(getattr(SESSION, "control_dt", 0.02)),
        "max_steps": int(instance.get("max_steps") or 0),
    }


def _verdict() -> dict:
    status = SESSION.status() if hasattr(SESSION, "status") else {}
    success = bool(status.get("success", getattr(SESSION, "success", False)))
    failure = (
        status.get("reason")
        or status.get("failure")
        or getattr(SESSION, "failure", None)
    )
    done = bool(status.get("done", getattr(SESSION, "done", False)))
    return {
        "done": done,
        "success": success,
        "failure": failure,
        "steps": int(status.get("steps", 0)),
    }


def cmd_step_rows(args: dict) -> dict:
    """Step a batch of actuator rows; stop early at the checker's verdict."""
    if SESSION is None:
        return {"ok": False, "error": "not initialized"}
    buf = base64.b64decode(args["rows_b64"])
    rows = np.load(io.BytesIO(buf))
    done = False
    stepped = 0
    for row in rows:
        if getattr(SESSION, "done", False):
            done = True
            break
        SESSION.step(np.asarray(row, dtype=float))
        stepped += 1
    verdict = _verdict()
    verdict.update({"ok": True, "done": done or verdict["done"], "stepped": stepped})
    return verdict


def cmd_verdict(_: dict) -> dict:
    """Current checker state without stepping further."""
    if SESSION is None:
        return {"ok": False, "error": "not initialized"}
    return {"ok": True, **_verdict()}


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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
