"""The generic bootstrap loop, driven by fake searches so every schedule is deterministic.

A fake problem is just its index; it is "solved" when the budget is at least `difficulty[index]`.
"""

from random import Random
from typing import Any

import pytest

from research.bootstrap import Attempt, EvalOptions, TrainOptions, evaluate, train
from research.models.training import FitReport
from research.search import Report, Solution, Termination


class Fake:
    def __init__(self, difficulty, steps_per_learn=1):
        self.difficulty = difficulty
        self.steps_per_learn = steps_per_learn
        self.calls = []  # Interleaved record of search batches and learn calls
        self.checkpoints = 0

    def search(self, jobs):
        self.calls.append([(job.index, job.budget) for job in jobs])
        attempts = []
        for job in jobs:
            if job.budget >= self.difficulty[job.index]:
                report = Report(Termination.SOLVED, 5, 9, Solution((), None, 0.0))
            else:
                report = Report(Termination.EXPANSION_LIMIT, job.budget, job.budget)
            attempts.append(Attempt(job.index, job.budget, report))
        return attempts

    def learn(self, attempts):
        self.calls.append("learn")
        return FitReport(self.steps_per_learn, len(attempts), 0.5)

    def checkpoint(self):
        self.checkpoints += 1


def options(**changes: Any) -> TrainOptions:
    defaults: dict[str, Any] = dict(
        max_rounds=2,
        training_batch_size=1,
        initial_budget=1,
        maximum_budget=100,
        budget_multiplier=2,
        budget_policy="multiply_each_round",
        shuffle_training=False,
    )
    return TrainOptions(**{**defaults, **changes})


def test_each_batch_is_searched_then_learned_and_validation_comes_last():
    fake = Fake({0: 1, 1: 1, 2: 2})
    result = train([0, 1], [2], fake.search, fake.learn, options(), rng=Random(0))
    assert fake.calls == [
        [(0, 1)], "learn", [(1, 1)], "learn", [(2, 1)],  # Round 1, budget 1
        [(0, 2)], "learn", [(1, 2)], "learn", [(2, 2)],  # Round 2, budget 2
    ]  # fmt: skip
    assert [r.budget for r in result.rounds] == [1, 2] and not result.stopped
    assert [len(r.learning) for r in result.rounds] == [2, 2]
    assert result.rounds[1].validation[0].report.solved


def test_training_stops_once_validation_target_and_extra_rounds_are_done():
    fake = Fake({0: 1, 1: 1, 2: 99})
    opts = options(max_rounds=10, validation_solved_ratio=0.5, budget_policy="fixed")
    assert len(train([0], [1, 2], fake.search, fake.learn, opts, rng=Random(0)).rounds) == 1
    opts = options(
        max_rounds=10,
        validation_solved_ratio=0.5,
        extra_rounds_after_validation=2,
        budget_policy="fixed",
    )
    assert len(train([0], [1, 2], fake.search, fake.learn, opts, rng=Random(0)).rounds) == 3
    # An unreachable target runs every round
    opts = options(max_rounds=4, validation_solved_ratio=1.0, budget_policy="fixed")
    assert len(train([0], [1, 2], fake.search, fake.learn, opts, rng=Random(0)).rounds) == 4


@pytest.mark.parametrize(
    "policy,budgets",
    [
        ("fixed", [4, 4, 4, 4]),
        ("multiply_each_round", [4, 8, 16, 16]),
        # Problem 0 is solved from the start; nothing new is solved until the budget reaches 16
        ("multiply_when_training_stalls", [4, 4, 8, 16]),
    ],
)
def test_budget_policies(policy, budgets):
    fake = Fake({0: 1, 1: 16})
    opts = options(max_rounds=4, initial_budget=4, maximum_budget=16, budget_policy=policy)
    result = train([0, 1], [], fake.search, fake.learn, opts, rng=Random(0))
    assert [r.budget for r in result.rounds] == budgets


def test_adaptive_budget_adds_the_effort_of_new_solutions_when_progress_is_slow():
    # Round 1 solves 1 of 4 problems: not more than the required half, so the budget doubles
    # and adds that solution's 5 expansions spread over the 3 problems left: 8 + 5 // 3 = 9.
    # Round 2 solves nothing new: 18. Round 3 solves the rest, and the budget then holds
    fake = Fake({0: 1, 1: 16, 2: 16, 3: 16})
    opts = options(
        max_rounds=4,
        initial_budget=4,
        maximum_budget=40,
        budget_policy="adaptive_solved_progress",
        minimum_training_progress=0.5,
    )
    result = train([0, 1, 2, 3], [], fake.search, fake.learn, opts, rng=Random(0))
    assert [r.budget for r in result.rounds] == [4, 9, 18, 18]


def test_checkpoint_fires_when_optimizer_steps_cross_the_interval_and_at_the_end():
    fake = Fake({0: 1, 1: 1, 2: 1}, steps_per_learn=3)
    opts = options(max_rounds=1, checkpoint_interval=4)
    train([0, 1, 2], [], fake.search, fake.learn, opts, rng=Random(0), checkpoint=fake.checkpoint)
    # Steps go 3, 6, 9: the interval of 4 is crossed at 6 and at 9, plus the final save
    assert fake.checkpoints == 3


def test_a_stop_request_keeps_the_searched_batch_but_does_not_learn_from_it():
    fake = Fake({0: 1, 1: 1})
    stop_after_first_search = lambda: len(fake.calls) >= 1  # noqa: E731
    result = train(
        [0, 1], [], fake.search, fake.learn, options(), rng=Random(0), stop=stop_after_first_search
    )
    assert result.stopped and fake.calls == [[(0, 1)]]
    assert len(result.rounds) == 1 and len(result.rounds[0].training) == 1


def test_time_limit_is_passed_to_jobs_and_ends_the_run():
    seen = []

    def search(jobs):
        seen.extend(job.time_left for job in jobs)
        return [Attempt(j.index, j.budget, Report(Termination.CANCELLED, 0, 1)) for j in jobs]

    unlimited = options(max_rounds=1)
    train([0], [], search, lambda attempts: FitReport(), unlimited, rng=Random(0))
    assert seen == [None]
    seen.clear()
    limited = options(max_rounds=1, time_limit_seconds=60.0)
    train([0], [], search, lambda attempts: FitReport(), limited, rng=Random(0))
    assert 0 < seen[0] <= 60


def test_shuffling_is_seeded_and_covers_every_training_problem():
    def order(seed):
        fake = Fake({i: 1 for i in range(8)})
        opts = options(max_rounds=1, training_batch_size=8, shuffle_training=True)
        train(list(range(8)), [], fake.search, fake.learn, opts, rng=Random(seed))
        return [index for index, _ in fake.calls[0]]

    assert order(1) == order(1) != list(range(8)) and sorted(order(1)) == list(range(8))


def test_invalid_options_and_splits_are_rejected():
    with pytest.raises(ValueError):
        options(budget_policy="sometimes")
    with pytest.raises(ValueError):
        options(initial_budget=10, maximum_budget=5)
    fake = Fake({0: 1})
    with pytest.raises(ValueError, match="disjoint"):
        train([0], [0], fake.search, fake.learn, options(), rng=Random(0))


def test_evaluate_retries_only_unsolved_problems_with_a_growing_budget():
    fake = Fake({0: 1, 1: 4, 2: 99})
    opts = EvalOptions(max_rounds=3, initial_budget=1, maximum_budget=100, budget_multiplier=4)
    result = evaluate([0, 1, 2], fake.search, opts)
    assert fake.calls == [[(0, 1), (1, 1), (2, 1)], [(1, 4), (2, 4)], [(2, 16)]]
    assert result.outstanding == [2] and not result.stopped
    # Once everything is solved no further rounds run
    fake = Fake({0: 1})
    assert len(evaluate([0], fake.search, opts).rounds) == 1


@pytest.mark.parametrize("steps,update", [(3, "3 optimizer steps, loss 0.5000"), (0, "no model")])
def test_every_log_line_says_which_round_and_phase_it_belongs_to(caplog, steps, update):
    caplog.set_level("INFO", logger="research")
    fake = Fake({0: 1, 1: 1, 2: 1, 3: 99}, steps_per_learn=steps)
    train([0, 1], [2, 3], fake.search, fake.learn, options(), rng=Random(0))

    for number in (1, 2):
        lines = [m for m in caplog.messages if m.startswith(f"Round {number}/2")]
        assert len(lines) == 5  # The round's start, two batches, validation's start and end
        assert lines[2].startswith(f"Round {number}/2 training, batch 2/2: solved 1/1, {update}")
        assert lines[3] == f"Round {number}/2 validation: searching 2 problems"
        assert lines[4] == f"Round {number}/2 validation: solved 1/2 (50.0%)"
    assert len(caplog.messages) == 10
