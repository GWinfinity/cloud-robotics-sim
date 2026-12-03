"""Judge-mode adapter boundary.

The importer records which judge family consumes a task.  Implementations
remain in the consumer runtime until the IR drives them directly.
"""

from __future__ import annotations

from dataclasses import dataclass

from ...suites import SuiteSpec


@dataclass(frozen=True)
class JudgeAdapter:
    mode: str
    description: str


_ADAPTERS = {
    "dsl": JudgeAdapter("dsl", "consumer predicate DSL"),
    "native": JudgeAdapter("native", "suite-native verdict bridge"),
    "vendor": JudgeAdapter("vendor", "vendored upstream reward manager"),
    "subprocess": JudgeAdapter("subprocess", "isolated judge subprocess"),
}


def judge_for(spec: SuiteSpec) -> JudgeAdapter:
    return _ADAPTERS[spec.judge_mode]
