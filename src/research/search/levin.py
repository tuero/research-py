"""Levin tree search (LTS): best-first on path cost divided by path probability."""

from collections.abc import Hashable
from math import log

from . import best_first
from .base import Control, Problem, Report, searcher
from .guidance import Guide


def _priority[S, A](node: best_first.GuidedNode[S, A]) -> float:
    # log(g / pi), computed in log space so long improbable paths do not underflow
    return log(node.cost) - node.log_probability if node.cost else 0.0


@searcher("levin", guidance="policy", heads=("policy",))
def search[S: Hashable, A](
    problem: Problem[S, A],
    policy: Guide[S, A],
    *,
    max_expansions: int = 1_000_000,
    evaluation_batch_size: int = 1,
    policy_mix_epsilon: float = 0.0,
    pruning_policy: str = "none",
    goal_check: str = "expanded",
    control: Control = Control(),
) -> Report[S, A]:
    """Levin tree search. See `best_first.search` for the shared options."""
    return best_first.search(
        problem,
        policy,
        priority=_priority,
        max_expansions=max_expansions,
        evaluation_batch_size=evaluation_batch_size,
        policy_mix_epsilon=policy_mix_epsilon,
        pruning_policy=pruning_policy,
        goal_check=goal_check,
        control=control,
    )
