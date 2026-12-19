"""Run a short job in a child process under a hard wall-clock limit.

Some native libraries cannot be interrupted from Python: a convex
decomposition that runs for hours keeps running in a thread whatever the
caller wants. A child process can be killed. The worker is a self-contained
script that imports only what its job needs, so starting it costs a fraction
of a second and never loads the rest of the package or Genesis.
"""

from __future__ import annotations

import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from cloud_robotics_sim.world_authoring.errors import WorldAuthoringError

__all__ = [
    "IsolatedResult",
    "IsolationError",
    "IsolationTimeoutError",
    "run_isolated",
]

#: Longest tail of the worker's stderr that an error carries.
_STDERR_TAIL = 2000


class IsolationError(WorldAuthoringError):
    """An isolated job could not be started or exited with an error."""


class IsolationTimeoutError(IsolationError):
    """An isolated job exceeded its wall-clock limit and was killed."""

    def __init__(self, message: str, seconds: float) -> None:
        super().__init__(message)
        self.seconds = seconds


@dataclass(frozen=True)
class IsolatedResult:
    """Outcome of one isolated job.

    Attributes:
        seconds: Wall-clock time of the job, in seconds.
        stdout: What the worker printed on its standard output.
        stderr: What the worker printed on its standard error.
    """

    seconds: float
    stdout: str
    stderr: str


def run_isolated(
    script: str,
    job_dir: Path,
    *argv: str,
    timeout_s: float,
) -> IsolatedResult:
    """Run ``python -c script job_dir *argv`` and wait for it, for at most ``timeout_s``.

    The worker gets ``job_dir`` as its first argument and exchanges data
    through files in it: a native library may write to the standard streams,
    so they are captured for diagnostics only.

    Args:
        script: Source of the worker. It must import only what its job needs.
        job_dir: Existing directory the worker reads and writes in.
        argv: Extra command-line arguments after ``job_dir``.
        timeout_s: Wall-clock limit. The worker is killed when it is exceeded.

    Returns:
        The outcome of a worker that exited with status 0.

    Raises:
        IsolationTimeoutError: The worker exceeded ``timeout_s``.
        IsolationError: The worker exited with a non-zero status or could
            not be started.
    """
    command = [sys.executable, "-c", script, str(job_dir), *argv]
    started = time.perf_counter()
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise IsolationTimeoutError(
            f"isolated job exceeded its limit of {timeout_s:g} s and was killed",
            time.perf_counter() - started,
        ) from exc
    except OSError as exc:
        raise IsolationError(f"isolated job could not be started: {exc}") from exc
    seconds = time.perf_counter() - started
    if completed.returncode != 0:
        tail = completed.stderr[-_STDERR_TAIL:].strip()
        raise IsolationError(
            f"isolated job exited with status {completed.returncode} "
            f"after {seconds:.2f} s" + (f": {tail}" if tail else "")
        )
    return IsolatedResult(
        seconds=seconds, stdout=completed.stdout, stderr=completed.stderr
    )
