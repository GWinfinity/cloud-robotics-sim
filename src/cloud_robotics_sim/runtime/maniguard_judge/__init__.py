"""ManiGuard runtime judge: strict goal + LTLf safety monitor.

The success predicates are transcribed from each task's instruction.md
"## Goal" section (spec source of record); the safety constraints are the
structured LTLf strings from diagnostics.jsonl. Only three LTLf patterns
occur in the suite (``G (p)``, ``G (!p)``, ``(p) U (q)``) — the monitor
implements exactly those with per-family proposition semantics (contact /
pose / joint reads over the live Genesis world).
"""

from .judge import ManiguardJudge, ManiguardJudgeError, ManiguardWorldState

__all__ = ["ManiguardJudge", "ManiguardJudgeError", "ManiguardWorldState"]
