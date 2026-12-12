"""PHS*: policy-guided heuristic search, combining a policy with a cost-to-go estimate."""

from collections.abc import Hashable
from math import log

from . import best_first
from .base import Control, Problem, Report, searcher
from .guidance import Guide


def _priority[S, A](node: best_first.GuidedNode[S, A]) -> float:
    # log of (g + h) / pi^(1 + h/g): the PHS* evaluation function, in log space
    g, h = node.cost, node.heuristic
    return log(g + h + 1e-8) - node.log_probability * (1 + h / g) if g else 0.0


@searcher("phs", guidance="policy", heads=("policy", "value"))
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
    """PHS*. The guide must supply a heuristic with each evaluation."""
    if pruning_policy == "dominance":
        raise ValueError("PHS* does not support dominance pruning")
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
