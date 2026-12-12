"""Shared vocabulary for the search algorithms: the problem contract and what a search returns.

A *problem* is anything with the five members of `Problem` below. It is structural (a
`Protocol`), so environments never import or subclass anything from here.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass
from enum import StrEnum
from time import monotonic
from typing import Protocol

from research.registry import Registry


class Problem[S: Hashable, A](Protocol):
    """A deterministic single-agent search problem.

    States must be hashable and comparable: that identity is what duplicate pruning uses, and a
    successor equal to its parent is treated as a blocked move and dropped.
    """

    @property
    def initial_state(self) -> S: ...

    def is_goal(self, state: S) -> bool: ...
    def actions(self, state: S) -> Iterable[A]: ...
    def next_state(self, state: S, action: A) -> S: ...
    def step_cost(self, state: S, action: A) -> float: ...


class Termination(StrEnum):
    SOLVED = "solved"
    EXHAUSTED = "exhausted"  # The reachable space was searched without finding a goal
    EXPANSION_LIMIT = "expansion_limit"
    CANCELLED = "cancelled"  # Stopped by a deadline or an external stop request


@dataclass(frozen=True, slots=True)
class Control:
    """Cooperative stop conditions that a search polls between expansions."""

    deadline: float | None = None  # A `time.monotonic()` instant
    cancelled: Callable[[], bool] | None = None

    def stop_requested(self) -> bool:
        return (self.deadline is not None and monotonic() >= self.deadline) or (
            self.cancelled is not None and self.cancelled()
        )


@dataclass(frozen=True, slots=True)
class Step[S, A]:
    """One move of a solution: `action` was taken in `state`."""

    state: S
    action: A
    cost_from_goal: float  # Cost of the rest of the solution, this step included


@dataclass(frozen=True, slots=True)
class Solution[S, A]:
    trajectory: tuple[Step[S, A], ...]
    terminal_state: S
    solution_cost: float
    log_path_probability: float | None = None  # Set by the policy-guided searches


@dataclass(frozen=True, slots=True)
class Report[S, A]:
    """Outcome of one search. The counts are filled in whether or not a solution was found."""

    termination: Termination
    expanded: int
    generated: int
    result: Solution[S, A] | None = None
    metrics: dict[str, object] | None = None  # Algorithm-specific extras

    @property
    def solved(self) -> bool:
        return self.result is not None


@dataclass(slots=True)
class Node[S, A]:
    """Search-tree node: a state and the (parent, action) edge that produced it."""

    state: S
    edge: tuple[Node[S, A], A] | None = None


def solution[S: Hashable, A](problem: Problem[S, A], goal: Node[S, A]) -> Solution[S, A]:
    """Walk parent edges back from `goal` to rebuild the trajectory and its costs."""
    path: list[Step[S, A]] = []
    cost = 0.0
    current = goal
    while current.edge is not None:
        current, action = current.edge
        cost += problem.step_cost(current.state, action)
        path.append(Step(current.state, action, cost))
    return Solution(tuple(reversed(path)), goal.state, cost)


@dataclass(frozen=True, slots=True)
class Searcher:
    """A registered search algorithm plus what it needs from a learned model.

    `guidance` says what the algorithm takes as its second argument:
        None         nothing; call `run(problem, **options)`
        "policy"     a `guidance.Guide`: per-action weights (and optionally a heuristic)
        "heuristic"  a batched cost-to-go function over states
    `heads` lists the model outputs ("policy", "value") that guidance must be backed by.
    """

    run: Callable[..., Report]
    guidance: str | None = None
    heads: tuple[str, ...] = ()


SEARCHERS: Registry[Searcher] = Registry("search algorithm")


def searcher(name: str, *, guidance: str | None = None, heads: tuple[str, ...] = ()):
    """Register a search function under `name`; the function itself stays directly callable."""

    def decorator(run: Callable[..., Report]) -> Callable[..., Report]:
        SEARCHERS.add(name, Searcher(run, guidance, heads))
        return run

    return decorator
