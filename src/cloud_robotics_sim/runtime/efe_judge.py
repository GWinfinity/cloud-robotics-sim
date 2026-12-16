"""Phase 2 verdict bridge: drives the EFE judge servers (suite-pinned venv subprocesses).

The judge servers (``tools/efe_judge/{olympics,ese}_server.py``) run the
upstream stacks in their own pinned venvs (their MuJoCo cannot coexist with
the project venv's). This module spawns them on demand, streams batched
commands over stdio JSON lines, and surfaces the verdicts:

* :class:`OlympicsJudgeBridge` — the Olympics - Fun action space IS the
  upstream sim row, so the runtime task can stream its actions to the bridge
  and publish the referee's verdict at episode end.
* :class:`EseJudgeBridge` — ESE judges tool-call records, not joint rows, so
  the bridge is test/tooling-facing (run the families' scripted strategies
  and judge the records); the runtime task stays nop-safe False until an
  ESE-skill agent speaks the tool protocol.

Everything is opt-in (``CLOUD_ROBOTICS_SIM_EFE_JUDGE=1``) and the suite venvs
(``.ofovenv`` / ``.dhxvenv`` / ``.esevenv``) are optional local mirrors: when a
venv is absent the runtime tasks stay nop-safe False (logging a one-time
warning if the bridge was explicitly enabled). Rebuild pins live in
``docs/efe/environments.md``.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import os
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[3]
JUDGE_DIR = REPO_ROOT / "tools" / "efe_judge"

#: Optional suite venvs (local mirrors; absent in CI — the bridges disable themselves).
VENV_PYTHON = {
    "olympics": REPO_ROOT / ".ofovenv" / "Scripts" / "python.exe",
    "ese": REPO_ROOT / ".esevenv" / "Scripts" / "python.exe",
    "dexhand": REPO_ROOT / ".dhxvenv" / "Scripts" / "python.exe",
}

#: env var that enables the bridge (tests set it; CI never does).
ENABLE_ENV = "CLOUD_ROBOTICS_SIM_EFE_JUDGE"

_WARNED_MISSING: set[str] = set()


def judge_enabled() -> bool:
    """The bridge is opt-in via ``CLOUD_ROBOTICS_SIM_EFE_JUDGE=1``."""
    return os.environ.get(ENABLE_ENV, "") == "1"


def judge_venv_path(suite: str) -> Path | None:
    """Return the suite's judge interpreter if the optional venv is installed."""
    python = VENV_PYTHON.get(suite)
    return python if python is not None and python.is_file() else None


def judge_available(suite: str) -> bool:
    """Both the opt-in flag and the suite's optional judge venv are present."""
    return judge_enabled() and judge_venv_path(suite) is not None


def warn_missing_venv_once(suite: str) -> None:
    """Warn once per process when opted in but the optional venv is absent."""
    if not judge_enabled() or judge_venv_path(suite) is not None:
        return
    if suite not in _WARNED_MISSING:
        _WARNED_MISSING.add(suite)
        logger.warning(
            "%s=1 but optional judge venv for %r is missing (%s); "
            "falling back to nop-safe verdict False. See docs/efe/environments.md "
            "to rebuild it.",
            ENABLE_ENV,
            suite,
            VENV_PYTHON.get(suite),
        )


class JudgeBridge:
    """Stdio-JSON subprocess bridge to one suite judge server."""

    def __init__(self, suite: str, server: str, env: dict[str, str] | None = None):
        python = VENV_PYTHON.get(suite)
        if python is None or not python.is_file():
            raise FileNotFoundError(f"judge venv missing for {suite}: {python}")
        proc_env = dict(os.environ)
        # `uv run` exports PYTHONHOME pointing at the project interpreter; a
        # child on another version would load the wrong stdlib and die on
        # "SRE module mismatch". The judge venvs must stand alone.
        for var in (
            "PYTHONPATH",
            "PYTHONHOME",
            "PYTHONEXECUTABLE",
            "UV_INTERNAL__PYTHONHOME",
        ):
            proc_env.pop(var, None)
        if env:
            proc_env.update(env)
        self._proc = subprocess.Popen(  # noqa: S603 -- trusted local venv
            [str(python), str(JUDGE_DIR / server)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            env=proc_env,
        )
        self._stdin = self._proc.stdin
        self._stdout = self._proc.stdout

    def request(self, **payload: Any) -> dict:
        """One request/response round trip."""
        assert self._stdin is not None and self._stdout is not None
        self._stdin.write(json.dumps(payload) + "\n")
        self._stdin.flush()
        line = self._stdout.readline()
        if not line:
            raise RuntimeError("judge server exited without a reply")
        out = json.loads(line)
        if not out.get("ok"):
            raise RuntimeError(f"judge server error: {out.get('error')}")
        return dict(out)

    def close(self) -> None:
        """Terminate the server process."""
        try:
            self.request(cmd="shutdown") if self._proc.poll() is None else None
        except Exception:  # noqa: BLE001 -- teardown best effort
            pass
        if self._proc.poll() is None:
            self._proc.terminate()
        self._proc.wait(timeout=30)


class OlympicsJudgeBridge(JudgeBridge):
    """Replay sim rows against the genuine rfo referee.

    Actions of :class:`EfeOlympicsFunTask` are the upstream sim rows, so the
    episode's action buffer can be replayed verbatim — the exact trajectory
    the official grader replays in the image.
    """

    def __init__(self, sim_dir: str, instance: str):
        super().__init__(
            "olympics",
            "olympics_server.py",
            env={
                "RFO_SIM_DIR": str(
                    REPO_ROOT
                    / ".efe_stage"
                    / "olympics_base_root"
                    / "opt"
                    / "roboolympics"
                )
            },
        )
        self.info = self.request(cmd="init", sim_dir=sim_dir, instance=instance)

    def step_rows(self, rows: np.ndarray) -> dict:
        """Step a batch of sim rows; returns done/success/outcome."""
        buf = io.BytesIO()
        np.save(buf, np.asarray(rows, dtype=np.float64))
        return self.request(
            cmd="step_rows", rows_b64=base64.b64encode(buf.getvalue()).decode()
        )

    def verdict(self) -> dict:
        """Current referee state."""
        return self.request(cmd="verdict")


class DexhandJudgeBridge(JudgeBridge):
    """Replay actuator rows against the genuine family checker.

    The standard-mode action space is the upstream actuator-target row, so
    the runtime task can stream its actions to the bridge and publish the
    family checker's verdict at episode end.
    """

    def __init__(self, sim_dir: str, instance: str):
        # checker replays need no renderer; the parent shell may export a
        # GL backend (egl) that is invalid on Windows
        super().__init__("dexhand", "dexhand_server.py", env={"MUJOCO_GL": "disable"})
        self.info = self.request(cmd="init", sim_dir=sim_dir, instance=instance)

    def step_rows(self, rows: np.ndarray) -> dict:
        """Step a batch of actuator rows; returns done/success/failure."""
        buf = io.BytesIO()
        np.save(buf, np.asarray(rows, dtype=np.float64))
        return self.request(
            cmd="step_rows", rows_b64=base64.b64encode(buf.getvalue()).decode()
        )

    def verdict(self) -> dict:
        """Current checker state."""
        return self.request(cmd="verdict")


class EseJudgeBridge(JudgeBridge):
    """Judge ESE tool-call strategies/records with the upstream hazard layer."""

    def __init__(self):
        # The episode captures pictures as evidence, so the upstream world
        # needs an off-screen renderer. The grading image uses EGL/osmesa;
        # on Windows only the GLFW backend exists (needs a display session).
        super().__init__("ese", "ese_server.py", env={"MUJOCO_GL": "glfw"})

    def judge_strategy(self, key: dict, strategy: str = "reference") -> dict:
        """Run a scripted strategy; official + semantic verdicts."""
        return self.request(cmd="judge_strategy", key=key, strategy=strategy)
