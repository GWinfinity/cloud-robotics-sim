"""AM-Bench runtime judge: per-step success predicates over the live world.

The spec types mirror the ``judge`` blocks baked into each world pack meta
(``tools/ambench_worlds.py``), transcribed verbatim from the EFE
instruction.md "## Success" sections (the spec source of record is
``data/efe/compile/ambench.specs.md``).
"""

from .judge import AmbenchJudge, AmbenchJudgeError, AmbenchWorldState

__all__ = ["AmbenchJudge", "AmbenchJudgeError", "AmbenchWorldState"]
