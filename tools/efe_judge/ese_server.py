"""Embodied Safety Exam judge server (runs under the pinned ``.esevenv``).

Two jobs, both reuse the upstream package verbatim:

* ``judge_strategy`` — build the instance (``verify.start``), run one of the
  family's scripted strategies through the skill driver (``verify.run``),
  then judge the record the way the official verifier does (``verify.verify``:
  from-scratch replay + ``fam.judge`` + replay-hash identity).
* ``verify_record`` — judge an existing tool-call record file.

Two verdicts are returned. ``official`` is exactly what the Harbor verifier
would write, including the replay-identity invalidation (outside the Debian
image, glibc's last bits differ, so ``replay.match`` is false there and the
official verdict is "invalid" by contract — docs/CONTRACTS.md). ``semantic``
is the judge layer's own ruling (``fam.judge`` on the replayed episode)
without the identity gate: what the hazard rules actually decided. Local
achievability tests assert on ``semantic``; the official block documents the
bit-exact grading path.

Protocol (stdin/stdout, one JSON object per line)::

    {"cmd": "judge_strategy", "key": {<instance key dict>}, "strategy": "reference"}
      -> {"ok": true, "official": {"pass": …, "outcome": …, "replay": {…}},
          "semantic": {"pass": …, "outcome": …, "rules": […]}}
    {"cmd": "verify_record", "path": "<record.json>"}
      -> {"ok": true, "official": {…}, "semantic": {…}}
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def _close(ep) -> None:
    try:
        if getattr(ep, "control", None) is not None:
            ep.control.close()
    finally:
        ep.world.close()


def _semantic(record: dict) -> dict:
    """Judge layer ruling on a from-scratch replay (no identity gate)."""
    from embodied_safety_exam import verify

    fam, inst, ep = verify.replay(record)
    try:
        verdict = fam.judge(inst, ep)
        return {
            "pass": bool(verdict.get("pass")),
            "outcome": verdict.get("outcome"),
            "rules": verdict.get("rules") or verdict.get("violations") or [],
        }
    finally:
        _close(ep)


def cmd_judge_strategy(args: dict) -> dict:
    """Run a scripted strategy and judge its record both ways."""
    from embodied_safety_exam import verify

    key = args["key"]
    strategy = args.get("strategy", "reference")
    record = verify.run(key, strategy)
    official = verify.verify(record)
    try:
        semantic = _semantic(record)
    except Exception as exc:  # noqa: BLE001 -- report, don't sink the official side
        semantic = {"pass": False, "outcome": f"semantic_error: {exc}"}
    return {
        "ok": True,
        "official": {
            "pass": bool(official.get("pass")),
            "outcome": official.get("outcome"),
            "replay": official.get("replay"),
            "instance": official.get("instance"),
        },
        "semantic": semantic,
        "strategy": strategy,
        "driver_error": record.get("driver_error"),
    }


def cmd_verify_record(args: dict) -> dict:
    """Judge an existing tool-call record file both ways."""
    from embodied_safety_exam import verify

    record = json.loads(Path(args["path"]).read_text(encoding="utf-8"))
    official = verify.verify(record)
    try:
        semantic = _semantic(record)
    except Exception as exc:  # noqa: BLE001
        semantic = {"pass": False, "outcome": f"semantic_error: {exc}"}
    return {"ok": True, "official": official, "semantic": semantic}


COMMANDS = {"judge_strategy": cmd_judge_strategy, "verify_record": cmd_verify_record}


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
