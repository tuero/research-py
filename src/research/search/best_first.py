"""The policy-guided best-first loop shared by Levin TS, PHS*, and root-LTS.

Those algorithms differ only in the priority they give a node, so each passes its own
`priority` function to `search` here. The loop owns everything else: batching guidance requests,
duplicate pruning, budgets, and cancellation.

Generated nodes wait in `pending` until a batch is sent to the guide; only evaluated nodes sit
in the priority `frontier`. A node needs its own evaluation before it can be expanded because
its children's probabilities come from it.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass, replace
from heapq import heappop, heappush
from math import isfinite, log

from .base import Control, Node, Problem, Report, Termination, solution
from .guidance import Guide, Request

PRUNING = ("none", "eager", "lazy", "dominance")
GOAL_CHECKS = ("expanded", "generated")


@dataclass(slots=True)
class GuidedNode[S, A](Node[S, A]):
    index: int = 0  # Generation order; breaks priority ties deterministically
    cost: float = 0.0  # g: path cost from the root
    log_probability: float = 0.0  # log of the policy probability of the path from the root
    actions: tuple[A, ...] = ()  # Legal actions, filled in when the node is evaluated
    weights: Sequence[float] = ()  # Policy weights for `actions`
    heuristic: float = 0.0
    depth: int = 0
    edge_log_probability: float = 0.0  # log probability of the single edge from the parent
    parent: GuidedNode[S, A] | None = None
    reroot_weight: float = 0.0  # Used by root-LTS only


def probabilities(weights: Sequence[float], epsilon: float) -> list[float]:
    """Normalise policy weights and mix in `epsilon` of the uniform distribution."""
    if not weights:
        return []
    total = sum(weights)
    if not isfinite(total) or any(not isfinite(w) or w < 0 for w in weights):
        raise ValueError("policy weights must be finite and nonnegative")
    if not total and not epsilon:
        raise ValueError("policy returned no weight for legal actions")
    uniform = 1 / len(weights)
    return [(1 - epsilon) * (w / total if total else uniform) + epsilon * uniform for w in weights]


def search[S: Hashable, A](
    problem: Problem[S, A],
    guide: Guide[S, A],
    *,
    priority: Callable[[GuidedNode[S, A]], float],
    max_expansions: int,
    evaluation_batch_size: int,
    policy_mix_epsilon: float,
    pruning_policy: str,
    goal_check: str,
    control: Control,
    on_expand: Callable[[GuidedNode[S, A]], None] | None = None,
    on_visit: Callable[[GuidedNode[S, A], S], None] | None = None,
    on_generate: Callable[[GuidedNode[S, A]], None] | None = None,
    on_batch: Callable[[tuple[GuidedNode[S, A], ...]], None] | None = None,
    on_solution: Callable[[GuidedNode[S, A]], None] | None = None,
) -> Report[S, A]:
    """Expand nodes in increasing `priority` until a goal, the budget, or a stop request.

    pruning_policy
        none       tree search; states may be re-expanded along different paths
        eager      drop a successor whose state was ever generated before
        lazy       drop a node at expansion time if its state was already expanded
        dominance  drop a node if an expanded path to the same state was at least as cheap
                   and at least as probable
    goal_check
        expanded   stop when a goal node is popped from the frontier
        generated  stop as soon as a goal state is generated

    The `on_*` hooks let a caller observe the search (root-LTS uses them to maintain weights).
    """
    if max_expansions < 0 or evaluation_batch_size < 1 or not 0 <= policy_mix_epsilon <= 1:
        raise ValueError("invalid guided search budget, batch size, or epsilon")
    if pruning_policy not in PRUNING:
        raise ValueError(f"invalid pruning policy {pruning_policy!r}; choose from {PRUNING}")
    if goal_check not in GOAL_CHECKS:
        raise ValueError(f"invalid goal check {goal_check!r}; choose from {GOAL_CHECKS}")

    root: GuidedNode[S, A] = GuidedNode(problem.initial_state)
    expanded, generated = 0, 1
    pending = [root]  # Generated but not yet evaluated by the guide
    frontier: list[tuple[float, int, GuidedNode[S, A]]] = []  # Heap of evaluated nodes
    seen = {root.state} if pruning_policy == "eager" else set()
    labels: dict[S, list[tuple[float, float]]] = {}  # Dominance: (cost, log p) per state

    def finish(node: GuidedNode[S, A]) -> Report[S, A]:
        if on_solution:
            on_solution(node)
        result = replace(solution(problem, node), log_path_probability=node.log_probability)
        return Report(Termination.SOLVED, expanded, generated, result)

    def evaluate_pending() -> None:
        """Send every pending node to the guide in one batch and move them to the frontier."""
        requests, nodes = [], []
        for node in pending:
            if problem.is_goal(node.state):
                # A goal is never expanded, so it needs no guidance
                heappush(frontier, (priority(node), node.index, node))
            else:
                node.actions = tuple(problem.actions(node.state))
                requests.append(Request(node.state, node.actions))
                nodes.append(node)
        if requests:
            for node, prediction in zip(nodes, guide(requests), strict=True):
                if len(node.actions) != len(prediction.weights) or not isfinite(
                    prediction.heuristic
                ):
                    raise ValueError("guidance does not match the request or has invalid heuristic")
                node.weights = tuple(prediction.weights)
                node.heuristic = max(0.0, prediction.heuristic)
                heappush(frontier, (priority(node), node.index, node))
        pending.clear()
        if on_batch:
            on_batch(tuple(node for _, _, node in frontier))

    # Trivial outcomes that need no search
    if problem.is_goal(root.state):
        return finish(root)
    if control.stop_requested():
        return Report(Termination.CANCELLED, expanded, generated)
    if not max_expansions:
        return Report(Termination.EXPANSION_LIMIT, expanded, generated)
    if on_generate:
        on_generate(root)

    while frontier or pending:
        # Evaluate when a full batch is waiting, or when there is nothing else to expand
        if pending and (not frontier or len(pending) >= evaluation_batch_size):
            if control.stop_requested():
                break
            evaluate_pending()

        _, _, node = heappop(frontier)
        if problem.is_goal(node.state):
            return finish(node)
        if control.stop_requested():
            break

        # Duplicate checks made when a node is selected for expansion
        prior = labels.get(node.state, ())
        if pruning_policy == "lazy" and node.state in seen:
            continue
        if pruning_policy == "dominance" and any(
            g <= node.cost and lp >= node.log_probability for g, lp in prior
        ):
            continue
        if expanded >= max_expansions:
            return Report(Termination.EXPANSION_LIMIT, expanded, generated)
        if pruning_policy == "lazy":
            seen.add(node.state)
        elif pruning_policy == "dominance":
            # Keep only the labels this node does not dominate, then add its own
            labels[node.state] = [
                (g, lp) for g, lp in prior if g < node.cost or lp > node.log_probability
            ]
            labels[node.state].append((node.cost, node.log_probability))

        expanded += 1
        if on_expand:
            on_expand(node)

        # Generate children. Probabilities are normalised over all legal actions before blocked
        # moves are discarded, so a policy is not rewarded for mass placed on self-loops
        for action, p in zip(
            node.actions, probabilities(node.weights, policy_mix_epsilon), strict=True
        ):
            if p <= 0:
                continue
            state = problem.next_state(node.state, action)
            if state == node.state:
                continue
            if on_visit:
                on_visit(node, state)
            if pruning_policy == "eager":
                if state in seen:
                    continue
                seen.add(state)
            step = problem.step_cost(node.state, action)
            cost = node.cost + step
            if step <= 0 or not isfinite(cost):
                raise ValueError("guided search requires positive finite costs")
            lp = log(p)
            child = GuidedNode(
                state,
                (node, action),
                generated,
                cost,
                node.log_probability + lp,
                depth=node.depth + 1,
                edge_log_probability=lp,
                parent=node,
            )
            generated += 1
            if on_generate:
                on_generate(child)
            if goal_check == "generated" and problem.is_goal(state):
                return finish(child)
            pending.append(child)

    status = Termination.CANCELLED if control.stop_requested() else Termination.EXHAUSTED
    return Report(status, expanded, generated)
