"""Root-LTS: Levin tree search whose cost may restart ("reroot") at any expanded ancestor.

Every expanded node gets a rerooting weight. A node's priority is the best, over its ancestors,
of the cost of the path from that ancestor divided by the ancestor's weight. With weight only on
the root this is LTS; a `Rerooter` that puts weight on promising subgoals lets the search commit
to them. `siirlts` supplies one such rerooter.
"""

from collections.abc import Hashable
from dataclasses import replace
from math import exp, inf, isfinite, log, log1p
from typing import Protocol

from . import best_first
from .base import Control, Problem, Report, searcher
from .best_first import GuidedNode
from .guidance import Guide


class Rerooter[S, A](Protocol):
    """Observes one search and assigns each expanded node its rerooting weight."""

    def generated(self, node: GuidedNode[S, A]) -> None: ...
    def visited(self, parent: GuidedNode[S, A], state: S) -> None: ...
    def weight(self, node: GuidedNode[S, A]) -> float: ...
    def batch_inferenced(self, frontier: tuple[GuidedNode[S, A], ...]) -> None: ...
    def solved(self, node: GuidedNode[S, A]) -> None: ...
    def metrics(self) -> dict[str, object]: ...


def priority[S, A](node: GuidedNode[S, A], *, cost_mode: str) -> float:
    """Minimize the cost of a suffix divided by its ancestor's rerooting weight."""
    if node.parent is None:
        return 0.0
    best, slender, log_p = inf, -inf, 0.0
    # Walk towards the root, extending the suffix by one edge at a time and scoring it against
    # every ancestor that carries rerooting weight
    cursor = node
    while (parent := cursor.parent) is not None:
        if cost_mode == "slenderness":
            # In log space: C_parent = (1 + C_child) / P(child | parent).
            slender = max(0.0, slender) + log1p(exp(-abs(slender))) - cursor.edge_log_probability
            cost = slender
        else:
            log_p += cursor.edge_log_probability
            cost = log(node.depth - parent.depth) - log_p
        if parent.reroot_weight:
            best = min(best, cost - log(parent.reroot_weight))
        cursor = parent
    return best


@searcher("rlts", guidance="policy", heads=("policy",))
def search[S: Hashable, A](
    problem: Problem[S, A],
    policy: Guide[S, A],
    *,
    rerooter: Rerooter[S, A] | None = None,
    max_expansions: int = 1_000_000,
    evaluation_batch_size: int = 1,
    policy_mix_epsilon: float = 0.0,
    pruning_policy: str = "none",
    goal_check: str = "expanded",
    cost_mode: str = "slenderness",
    control: Control = Control(),
) -> Report[S, A]:
    """Root-LTS. Pass a fresh rerooter per attempt; the default weights only the root."""
    if cost_mode not in {"slenderness", "d_pi"} or pruning_policy == "dominance":
        raise ValueError("invalid root-LTS cost mode or pruning policy")
    total_weight = 0.0
    inference_batches = 0

    def expand(node: GuidedNode[S, A]) -> None:
        # Weights are assigned at expansion; the root always carries weight 1
        nonlocal total_weight
        weight = rerooter.weight(node) if rerooter is not None else 0.0
        if not isfinite(weight) or weight < 0:
            raise ValueError("rerooter weight must be finite and nonnegative")
        node.reroot_weight = 1.0 if node.parent is None else weight
        total_weight += node.reroot_weight

    def batch(frontier: tuple[GuidedNode[S, A], ...]) -> None:
        nonlocal inference_batches
        inference_batches += 1
        if rerooter is not None:
            rerooter.batch_inferenced(frontier)

    report = best_first.search(
        problem,
        policy,
        priority=lambda node: priority(node, cost_mode=cost_mode),
        max_expansions=max_expansions,
        evaluation_batch_size=evaluation_batch_size,
        policy_mix_epsilon=policy_mix_epsilon,
        pruning_policy=pruning_policy,
        goal_check=goal_check,
        control=control,
        on_expand=expand,
        on_batch=batch,
        on_generate=rerooter.generated if rerooter is not None else None,
        on_visit=rerooter.visited if rerooter is not None else None,
        on_solution=rerooter.solved if rerooter is not None else None,
    )
    metrics = rerooter.metrics() if rerooter is not None else {}
    return replace(
        report,
        metrics={
            **metrics,
            "cumulative_weight_total": total_weight,
            "inference_batches": inference_batches,
        },
    )
