"""Tests for the evaluation protocol (core/eval_protocol.py)."""

import numpy as np
import pytest

from cloud_robotics_sim.core.config_loader import ConfigError
from cloud_robotics_sim.core.eval_protocol import (
    FAILURE_STAGE_TO_BEHAVIOR,
    EvalProtocol,
    ProtocolEpisode,
    aggregate,
    episode_seeds,
    pearson,
    render_markdown,
    select_lite_subset,
)
from cloud_robotics_sim.core.reasoning_task import ReasoningTaskSpec, TaskObject
from cloud_robotics_sim.robotwin.grasp_report import FAIL_STAGES


def _task(
    task_id: str,
    family: str,
    mutation_type=None,
    difficulty: int = 2,
    category: str = "geometry",
):
    mutation = None
    if mutation_type is not None:
        from cloud_robotics_sim.core.reasoning_task import MutationRef

        mutation = MutationRef(parent_id=family, mutation_type=mutation_type)
    return ReasoningTaskSpec(
        id=task_id,
        instruction="do the thing",
        category=category,
        difficulty=difficulty,
        family_id=family,
        mutation=mutation,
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


def _episodes_for(task, protocol, runs, successes_per_run, progress, behavior=None):
    """Deterministic episode list with `successes_per_run` successes per run."""
    eps = []
    mut_type = task.mutation.mutation_type if task.mutation else "seed"
    for run in range(runs):
        seeds = episode_seeds(task.id, mut_type, protocol, run)
        for trial, seed in enumerate(seeds):
            eps.append(
                ProtocolEpisode(
                    task_id=task.id,
                    family_id=task.family_id,
                    category=task.category,
                    mutation_type=mut_type,
                    difficulty=task.difficulty,
                    run=run,
                    seed=seed,
                    success=trial < successes_per_run,
                    progress=progress,
                    failure_behavior=None if trial < successes_per_run else behavior,
                )
            )
    return eps


class TestProtocol:
    """EvalProtocol validation and trial allocation."""

    def test_defaults_match_robowits(self):
        protocol = EvalProtocol()
        assert protocol.seed_trials == 50
        assert protocol.mutation_trials == 20
        assert protocol.runs == 3

    @pytest.mark.parametrize("field", ["seed_trials", "mutation_trials", "runs"])
    def test_nonpositive_rejected(self, field: str):
        with pytest.raises(ConfigError, match=field):
            EvalProtocol(**{field: 0})

    def test_trials_for(self):
        protocol = EvalProtocol()
        assert protocol.trials_for("seed") == 50
        assert protocol.trials_for("pivot") == 20
        with pytest.raises(ConfigError, match="unknown mutation type"):
            protocol.trials_for("explode")


class TestEpisodeSeeds:
    """Deterministic episode seed derivation."""

    def test_deterministic_and_run_disjoint(self):
        protocol = EvalProtocol(seed_trials=10, runs=3)
        a = episode_seeds("task_x", "seed", protocol, 0)
        b = episode_seeds("task_x", "seed", protocol, 0)
        c = episode_seeds("task_x", "seed", protocol, 1)
        assert a == b
        assert len(a) == 10
        assert set(a).isdisjoint(c)

    def test_mutation_uses_mutation_trials(self):
        protocol = EvalProtocol(seed_trials=50, mutation_trials=7)
        assert len(episode_seeds("t", "trap", protocol, 0)) == 7


class TestProtocolEpisode:
    """ProtocolEpisode record validation."""

    def test_bad_progress_rejected(self):
        with pytest.raises(ConfigError, match="progress must be in"):
            ProtocolEpisode(
                task_id="t",
                family_id="t",
                category="geometry",
                mutation_type="seed",
                difficulty=1,
                run=0,
                seed=0,
                success=True,
                progress=1.5,
            )

    def test_bad_behavior_rejected(self):
        with pytest.raises(ConfigError, match="failure_behavior"):
            ProtocolEpisode(
                task_id="t",
                family_id="t",
                category="geometry",
                mutation_type="seed",
                difficulty=1,
                run=0,
                seed=0,
                success=False,
                progress=0.0,
                failure_behavior="gave_up",
            )

    def test_failure_stage_mapping_complete(self):
        assert set(FAILURE_STAGE_TO_BEHAVIOR) == set(FAIL_STAGES)


class TestAggregate:
    """Report aggregation math."""

    def _family_eps(self):
        protocol = EvalProtocol(seed_trials=10, mutation_trials=5, runs=1)
        seed = _task("fam_seed", "fam", difficulty=2)
        pivot = _task("fam_pivot1", "fam", mutation_type="pivot", difficulty=3)
        eps = []
        # Seed: 8/10 success; mutation: 3/5 success.
        eps += _episodes_for(seed, protocol, runs=1, successes_per_run=8, progress=0.8)
        eps += _episodes_for(
            pivot,
            protocol,
            runs=1,
            successes_per_run=3,
            progress=0.5,
            behavior="strategy_transfer_failure",
        )
        return eps

    def test_per_task_stats(self):
        report = aggregate(self._family_eps())
        seed = report["tasks"]["fam_seed"]
        assert seed["trials"] == 10
        assert seed["sr"] == pytest.approx(0.8)
        assert seed["sr_se"] > 0
        assert seed["ps_mean"] == pytest.approx(0.8)
        pivot = report["tasks"]["fam_pivot1"]
        assert pivot["trials"] == 5
        assert pivot["sr"] == pytest.approx(0.6)
        assert pivot["failures_by_behavior"] == {"strategy_transfer_failure": 2}

    def test_family_drop(self):
        report = aggregate(self._family_eps())
        fam = report["families"]["fam"]
        assert fam["seed_to_mutation_drop"] == pytest.approx(0.8 - 0.6)

    def test_empty_rejected(self):
        with pytest.raises(ConfigError, match="no episodes"):
            aggregate([])

    def test_difficulty_pearson_negative_when_harder_fails_more(self):
        eps = []
        protocol = EvalProtocol(seed_trials=10, runs=1)
        easy = _task("easy", "easy", difficulty=1)
        hard = _task("hard", "hard", difficulty=5)
        eps += _episodes_for(easy, protocol, 1, 10, 1.0)
        eps += _episodes_for(hard, protocol, 1, 0, 0.1)
        report = aggregate(eps)
        assert report["difficulty_sr_pearson"] < -0.9
        assert report["difficulty_curve"]["1"]["sr"] == 1.0
        assert report["difficulty_curve"]["5"]["sr"] == 0.0

    def test_by_type_and_category(self):
        report = aggregate(self._family_eps())
        assert report["by_mutation_type"]["seed"]["trials"] == 10
        assert report["by_mutation_type"]["pivot"]["trials"] == 5
        assert report["by_category"]["geometry"]["trials"] == 15

    def test_render_markdown(self):
        report = aggregate(self._family_eps())
        md = render_markdown(report)
        assert "| fam_seed | seed | geometry | 2 |" in md
        assert "Pearson r" in md


class TestPearson:
    """Pearson correlation helper."""

    def test_perfect(self):
        assert pearson([1, 2, 3], [2, 4, 6]) == pytest.approx(1.0)
        assert pearson([1, 2, 3], [-2, -4, -6]) == pytest.approx(-1.0)

    def test_constant_is_zero(self):
        assert pearson([1, 1, 1], [2, 4, 6]) == 0.0


class TestLiteSubset:
    """Lite subset selection."""

    def test_category_balance_and_composition(self):
        tasks = []
        for i, category in enumerate(["geometry", "material", "assembly"]):
            seed = _task(f"fam{i}_seed", f"fam{i}", category=category, difficulty=2)
            m1 = _task(
                f"fam{i}_pivot1", f"fam{i}", mutation_type="pivot", category=category
            )
            m2 = _task(
                f"fam{i}_trap1", f"fam{i}", mutation_type="trap", category=category
            )
            tasks += [seed, m1, m2]
        subset = select_lite_subset(
            tasks,
            n_families=2,
            mutations_per_family=2,
            rng=np.random.default_rng(0),
        )
        assert len([t for t in subset if t.is_seed()]) == 2
        categories = {t.category for t in subset}
        assert len(categories) == 2  # round-robin picks distinct categories

    def test_distinct_strategies_preferred(self):
        seed = _task("fam_seed", "fam")
        p1 = _task("fam_pivot1", "fam", mutation_type="pivot")
        p2 = _task("fam_pivot2", "fam", mutation_type="pivot")
        t1 = _task("fam_trap1", "fam", mutation_type="trap")
        subset = select_lite_subset(
            [seed, p1, p2, t1], n_families=1, mutations_per_family=2
        )
        types = [t.mutation.mutation_type for t in subset if not t.is_seed()]
        assert sorted(types) == ["pivot", "trap"]

    def test_deterministic(self):
        tasks = [_task("a_seed", "a", category="geometry")]
        s1 = select_lite_subset(tasks, n_families=1, rng=np.random.default_rng(3))
        s2 = select_lite_subset(tasks, n_families=1, rng=np.random.default_rng(3))
        assert [t.id for t in s1] == [t.id for t in s2]
