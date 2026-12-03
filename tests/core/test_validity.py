"""Tests for the validity methodology (core/validity.py)."""

import pytest

from cloud_robotics_sim.core.config_loader import ConfigError
from cloud_robotics_sim.core.reasoning_task import ReasoningTaskSpec, TaskObject
from cloud_robotics_sim.core.validity import (
    TeleopAttempt,
    aggregate_attempts,
    difficulty_calibration,
    validate_suite,
)


def _task(task_id: str, difficulty: int = 2) -> ReasoningTaskSpec:
    return ReasoningTaskSpec(
        id=task_id,
        instruction="do the thing",
        category="geometry",
        difficulty=difficulty,
        objects=[TaskObject(name="cube", role="target")],
        success={
            "type": "distance_threshold",
            "params": {
                "object": "cube",
                "target_position": [0, 0, 0],
                "threshold": 0.05,
            },
        },
    )


class TestTeleopAttempt:
    """TeleopAttempt validation."""

    def test_unsolved_allowed(self):
        attempt = TeleopAttempt(task_id="t", annotator="a", trials_to_solve=None)
        assert attempt.trials_to_solve is None

    def test_trials_beyond_limit_rejected(self):
        with pytest.raises(ConfigError, match="exceeds"):
            TeleopAttempt(
                task_id="t", annotator="a", trials_to_solve=6, attempt_limit=5
            )

    def test_zero_trials_rejected(self):
        with pytest.raises(ConfigError, match="positive integer or None"):
            TeleopAttempt(task_id="t", annotator="a", trials_to_solve=0)


class TestAggregateAttempts:
    """Attempt aggregation statistics."""

    def test_per_task_and_overall(self):
        attempts = [
            TeleopAttempt(
                "t1",
                "ann1",
                2,
                shortcut_free=True,
                intended_solution_feasible=True,
                difficulty_agreement=True,
            ),
            TeleopAttempt(
                "t1",
                "ann2",
                4,
                shortcut_free=True,
                intended_solution_feasible=True,
                difficulty_agreement=False,
            ),
            TeleopAttempt("t2", "ann1", None, shortcut_free=False),
        ]
        report = aggregate_attempts(attempts)
        t1 = report["tasks"]["t1"]
        assert t1["solvability_rate"] == 1.0
        assert t1["mean_trials_to_solve"] == 3.0
        assert t1["median_trials_to_solve"] == 3.0
        assert t1["shortcut_free_rate"] == 1.0
        assert t1["difficulty_agreement_rate"] == 0.5
        t2 = report["tasks"]["t2"]
        assert t2["solvability_rate"] == 0.0
        assert t2["mean_trials_to_solve"] is None
        overall = report["overall"]
        assert overall["attempts"] == 3
        assert overall["solvability_rate"] == pytest.approx(2 / 3)
        assert overall["median_trials_to_solve"] == 3.0

    def test_empty_rejected(self):
        with pytest.raises(ConfigError, match="no teleop attempts"):
            aggregate_attempts([])


class TestValidateSuite:
    """Release gate checks."""

    def test_passing_suite(self):
        tasks = [_task("t1"), _task("t2")]
        attempts = {
            "t1": [
                TeleopAttempt(
                    "t1", "a", 2, shortcut_free=True, difficulty_agreement=True
                )
            ],
            "t2": [
                TeleopAttempt(
                    "t2", "a", 3, shortcut_free=True, difficulty_agreement=True
                )
            ],
        }
        assert validate_suite(tasks, attempts) == []

    def test_unvalidated_task_flagged(self):
        problems = validate_suite([_task("t1")], {})
        assert any("no teleop validation" in p for p in problems)

    def test_unsolvable_task_flagged(self):
        tasks = [_task("t1")]
        attempts = {"t1": [TeleopAttempt("t1", "a", None)]}
        problems = validate_suite(tasks, attempts)
        assert any("solvability 0.00" in p for p in problems)

    def test_shortcut_disagreement_flagged(self):
        tasks = [_task("t1")]
        attempts = {
            "t1": [
                TeleopAttempt("t1", "a", 2, shortcut_free=False),
                TeleopAttempt("t1", "b", 2, shortcut_free=False),
                TeleopAttempt("t1", "c", 2, shortcut_free=True),
            ]
        }
        problems = validate_suite(tasks, attempts, min_shortcut_free_rate=0.66)
        assert any("shortcut-free" in p for p in problems)

    def test_missing_votes_not_flagged(self):
        # Questionnaire votes are optional; absence is not a failure.
        tasks = [_task("t1")]
        attempts = {"t1": [TeleopAttempt("t1", "a", 2)]}
        assert validate_suite(tasks, attempts) == []


class TestDifficultyCalibration:
    """Difficulty calibration against measured SR."""

    def test_negative_correlation(self):
        tasks = [
            _task("easy", difficulty=1),
            _task("mid", difficulty=3),
            _task("hard", difficulty=5),
        ]
        measured = {"easy": 0.9, "mid": 0.5, "hard": 0.1}
        report = difficulty_calibration(tasks, measured)
        assert report["n_tasks"] == 3
        assert report["pearson"] < -0.9
        assert report["sr_by_difficulty"]["1"] == pytest.approx(0.9)

    def test_missing_measurements_ignored(self):
        tasks = [_task("a", difficulty=2), _task("b", difficulty=4)]
        report = difficulty_calibration(tasks, {"a": 1.0})
        assert report["n_tasks"] == 1
        assert report["sr_by_difficulty"] == {"2": 1.0}
