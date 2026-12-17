"""The bootstrap loop: search a batch of problems, learn from the solutions, repeat.

    for each round:
        shuffle the training problems and split them into batches
        for each batch:
            search every problem in the batch  (concurrently, all with the same model weights)
            learn from the solutions found      (updates the model)
        search the validation problems          (never used for learning)
        pick the next round's expansion budget

This module knows nothing about environments, algorithms, models, or how searches are run in
parallel. It deals in problem *indices* and two callables supplied by the caller:

    search(jobs)    -> one Attempt per Job; typically `WorkerPool.map`
    learn(attempts) -> a FitReport; typically a `TrajectoryLearner`

`evaluate` is the held-out counterpart: no learning, a growing budget, and only unsolved problems
are retried.
"""

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from random import Random
from time import monotonic

from research.models.training import FitReport
from research.search.base import Report

log = logging.getLogger(__name__)

BUDGET_POLICIES = (
    "fixed",  # Never change the budget
    "multiply_each_round",  # Grow after every round
    "multiply_when_training_stalls",  # Grow when a round solves no more than the previous one
    "adaptive_solved_progress",  # The LTS+CM schedule; see `_next_budget`
)


@dataclass(frozen=True, slots=True)
class Job:
    """One search to run: which problem, and under what limits."""

    index: int  # Position of the problem in the caller's instance list
    budget: int  # Expansion budget
    time_left: float | None = None  # Seconds until the run's wall-clock limit, if any


@dataclass(frozen=True, slots=True)
class Attempt:
    """The outcome of one Job."""

    index: int
    budget: int
    report: Report
    seconds: float = 0.0  # Wall time the search took


@dataclass(frozen=True, slots=True)
class TrainOptions:
    max_rounds: int = 1
    training_batch_size: int = 1  # Problems searched between model updates
    initial_budget: int = 1_000
    maximum_budget: int = 1_000_000
    budget_multiplier: int = 2
    budget_policy: str = "multiply_when_training_stalls"
    minimum_training_progress: float = 0.1  # Used by adaptive_solved_progress
    shuffle_training: bool = True
    # Training finishes once a round solves at least this fraction of the validation set,
    # after running `extra_rounds_after_validation` more rounds
    validation_solved_ratio: float = 1.0
    extra_rounds_after_validation: int = 0
    checkpoint_interval: int = 0  # Call `checkpoint` every this many optimizer steps; 0 = off
    time_limit_seconds: float = 0.0  # Wall-clock limit for the whole run; 0 = none

    def __post_init__(self) -> None:
        _check_budget(
            self.max_rounds, self.initial_budget, self.maximum_budget, self.budget_multiplier
        )
        if self.training_batch_size < 1:
            raise ValueError("training batch size must be positive")
        if self.budget_policy not in BUDGET_POLICIES:
            raise ValueError(
                f"unknown budget policy {self.budget_policy!r}; choose from {BUDGET_POLICIES}"
            )
        if (
            not 0 <= self.minimum_training_progress <= 1
            or not 0 <= self.validation_solved_ratio <= 1
        ):
            raise ValueError("progress and validation ratios must be between zero and one")


@dataclass(frozen=True, slots=True)
class EvalOptions:
    max_rounds: int = 1
    initial_budget: int = 1_000
    maximum_budget: int = 1_000_000
    budget_multiplier: int = 2
    time_limit_seconds: float = 0.0

    def __post_init__(self) -> None:
        _check_budget(
            self.max_rounds, self.initial_budget, self.maximum_budget, self.budget_multiplier
        )


def _check_budget(max_rounds: int, initial: int, maximum: int, multiplier: int) -> None:
    if min(max_rounds, initial, multiplier) < 1 or maximum < initial:
        raise ValueError("invalid rounds or expansion budget")


@dataclass(slots=True)
class Round:
    budget: int
    training: list[Attempt] = field(default_factory=list)
    learning: list[FitReport] = field(default_factory=list)  # One per training batch
    validation: list[Attempt] = field(default_factory=list)


@dataclass(slots=True)
class TrainResult:
    rounds: list[Round] = field(default_factory=list)
    stopped: bool = False  # Ended early by a stop request or the time limit


@dataclass(slots=True)
class EvalRound:
    budget: int
    attempts: list[Attempt]


@dataclass(slots=True)
class EvalResult:
    rounds: list[EvalRound] = field(default_factory=list)
    outstanding: list[int] = field(default_factory=list)  # Problems never solved
    stopped: bool = False


class _Clock:
    """Combines the external stop request with the run's wall-clock limit."""

    def __init__(self, stop: Callable[[], bool] | None, time_limit_seconds: float):
        self._stop = stop
        self._deadline = monotonic() + time_limit_seconds if time_limit_seconds > 0 else None

    def halted(self) -> bool:
        return (self._stop is not None and self._stop()) or (
            self._deadline is not None and monotonic() >= self._deadline
        )

    def time_left(self) -> float | None:
        return None if self._deadline is None else max(0.0, self._deadline - monotonic())


def _solved(attempts: Sequence[Attempt]) -> list[Attempt]:
    return [a for a in attempts if a.report.solved]


def _next_budget(
    options: TrainOptions,
    budget: int,
    *,
    solved: int,  # Training problems solved this round
    previous_solved: int,  # ... and in the previous round
    newly_solved: int,  # Problems solved this round for the first time ever
    newly_solved_expansions: int,  # Expansions spent on those first-time solutions
    total: int,
    remaining: int,  # Training problems never solved so far
) -> int:
    policy = options.budget_policy
    grown = min(options.maximum_budget, budget * options.budget_multiplier)
    if policy == "multiply_each_round":
        return grown
    if policy == "multiply_when_training_stalls":
        return grown if solved <= previous_solved else budget
    if policy == "adaptive_solved_progress" and remaining:
        # Progress is sufficient only if enough *new* problems were solved AND the round solved
        # clearly more than the last one. Otherwise multiply the budget and add the average
        # effort the new solutions needed, spread over the problems still unsolved
        enough_new = newly_solved / total > options.minimum_training_progress
        enough_growth = solved > (1 + options.minimum_training_progress) * previous_solved
        if not (enough_new and enough_growth):
            return min(options.maximum_budget, grown + newly_solved_expansions // remaining)
    return budget


def train(
    training: Sequence[int],
    validation: Sequence[int],
    search: Callable[[Sequence[Job]], list[Attempt]],
    learn: Callable[[Sequence[Attempt]], FitReport],
    options: TrainOptions,
    *,
    rng: Random,
    stop: Callable[[], bool] | None = None,
    checkpoint: Callable[[], None] | None = None,
) -> TrainResult:
    """Run bootstrap training over problem indices `training`, validating on `validation`.

    `stop` is polled between batches and phases; `checkpoint` is called whenever
    `options.checkpoint_interval` optimizer steps have passed. If the run is stopped after a
    batch was searched, its attempts are kept in the result but not learned from.
    """
    if not training:
        raise ValueError("bootstrap training needs at least one training problem")
    if set(training) & set(validation) or len(set(training)) != len(training):
        raise ValueError("training and validation indices must be unique and disjoint")

    clock = _Clock(stop, options.time_limit_seconds)
    result = TrainResult()
    budget = options.initial_budget
    solved_ever: set[int] = set()  # Training problems solved in any round so far
    previous_solved = 0
    optimizer_steps = 0
    validation_met_round: int | None = None  # First round to reach the validation target

    for round_index in range(options.max_rounds):
        if clock.halted():
            result.stopped = True
            break
        # Finished: the validation target was reached and the extra rounds have been run
        if (
            validation_met_round is not None
            and round_index - validation_met_round > options.extra_rounds_after_validation
        ):
            break

        # Starts every line logged below, so any one of them shows how far the run has got
        where = f"Round {round_index + 1}/{options.max_rounds}"
        log.info(
            "%s: budget %d, %d/%d training problems solved so far",
            where, budget, len(solved_ever), len(training),
        )  # fmt: skip
        order = list(training)
        if options.shuffle_training:
            rng.shuffle(order)
        current = Round(budget)
        result.rounds.append(current)
        newly_solved, newly_solved_expansions = 0, 0

        # --- Training: search a batch, then learn from it ---------------------------------
        size = options.training_batch_size
        for start in range(0, len(order), size):
            if clock.halted():
                result.stopped = True
                break
            jobs = [Job(i, budget, clock.time_left()) for i in order[start : start + size]]
            attempts = search(jobs)
            current.training.extend(attempts)
            if clock.halted():
                # Searches cut short by the stop would bias learning; record but do not learn
                result.stopped = True
                break

            for attempt in _solved(attempts):
                if attempt.index not in solved_ever:
                    solved_ever.add(attempt.index)
                    newly_solved += 1
                    newly_solved_expansions += attempt.report.expanded

            learning = learn(attempts)
            current.learning.append(learning)
            update = (
                f"{learning.optimizer_steps} optimizer steps, loss {learning.mean_loss:.4f}"
                if learning.optimizer_steps
                else "no model update"
            )
            log.info(
                "%s training, batch %d/%d: solved %d/%d, %s",
                where, start // size + 1, -(-len(order) // size), len(_solved(attempts)),
                len(attempts), update,
            )  # fmt: skip
            if learning.optimizer_steps:
                # Checkpoint each time the running step count crosses a multiple of the interval
                interval = options.checkpoint_interval
                before, optimizer_steps = (
                    optimizer_steps,
                    optimizer_steps + learning.optimizer_steps,
                )
                if checkpoint and interval and optimizer_steps // interval > before // interval:
                    checkpoint()
        if result.stopped:
            break

        # --- Validation: same budget, updated model, no learning --------------------------
        if validation:
            log.info("%s validation: searching %d problems", where, len(validation))
            current.validation = search([Job(i, budget, clock.time_left()) for i in validation])
            if clock.halted():
                result.stopped = True
                break
            validation_solved = len(_solved(current.validation))
            ratio = validation_solved / len(validation)
            log.info(
                "%s validation: solved %d/%d (%.1f%%)",
                where, validation_solved, len(validation), 100 * ratio,
            )  # fmt: skip
            if validation_met_round is None and ratio >= options.validation_solved_ratio:
                validation_met_round = round_index

        # --- Budget for the next round ----------------------------------------------------
        solved = len(_solved(current.training))
        budget = _next_budget(
            options,
            budget,
            solved=solved,
            previous_solved=previous_solved,
            newly_solved=newly_solved,
            newly_solved_expansions=newly_solved_expansions,
            total=len(training),
            remaining=len(training) - len(solved_ever),
        )
        previous_solved = solved

    if checkpoint:
        checkpoint()
    return result


def evaluate(
    instances: Sequence[int],
    search: Callable[[Sequence[Job]], list[Attempt]],
    options: EvalOptions,
    *,
    stop: Callable[[], bool] | None = None,
) -> EvalResult:
    """Evaluate without learning: retry the unsolved problems with a growing budget."""
    clock = _Clock(stop, options.time_limit_seconds)
    result = EvalResult(outstanding=list(instances))
    budget = options.initial_budget
    for round_index in range(options.max_rounds):
        if not result.outstanding:
            break
        if clock.halted():
            result.stopped = True
            break
        log.info(
            "Test round %d/%d: budget %d, %d problems outstanding",
            round_index + 1, options.max_rounds, budget, len(result.outstanding),
        )  # fmt: skip
        attempts = search([Job(i, budget, clock.time_left()) for i in result.outstanding])
        result.rounds.append(EvalRound(budget, attempts))
        result.outstanding = [a.index for a in attempts if not a.report.solved]
        if clock.halted():
            result.stopped = True
            break
        budget = min(options.maximum_budget, budget * options.budget_multiplier)
    return result
