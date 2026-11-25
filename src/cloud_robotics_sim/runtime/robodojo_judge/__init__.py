"""RoboDojo verdict bridge (Phase 2a).

Vendored upstream reward-manager stack (MIT, RoboDojo-Benchmark/RoboDojo @
cb2a37d) plus the Genesis/static shims and the serialized-check-plan judge
that let :class:`~cloud_robotics_sim.runtime.efe.EfeRobodojoTask` publish a
real ``robodojo_verdict_pass`` instead of the Phase 1 nop-safe constant.
"""

from .judge import (
    SPEC_VERSION,
    RobodojoJudge,
    deserialize_check_item,
    serialize_check_item,
)
from .shim import (
    SUPPORT_ARM_NAME,
    SUPPORT_ARM_ORIGIN_POSE,
    RobodojoJudgeError,
    ShimEnv,
    ShimLayoutManager,
    ShimRobot,
    ShimRobotManager,
    virtual_support_arm,
)

__all__ = [
    "SPEC_VERSION",
    "SUPPORT_ARM_NAME",
    "SUPPORT_ARM_ORIGIN_POSE",
    "RobodojoJudge",
    "RobodojoJudgeError",
    "ShimEnv",
    "ShimLayoutManager",
    "ShimRobot",
    "ShimRobotManager",
    "deserialize_check_item",
    "serialize_check_item",
    "virtual_support_arm",
]
