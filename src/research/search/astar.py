"""(Weighted) A* with a batched heuristic, as used with a learned cost-to-go model."""

from collections.abc import Hashable
from dataclasses import dataclass
from heapq import heappop, heappush
from math import isfinite

from .base import Control, Node, Problem, Report, Termination, searcher, solution
from .guidance import Heuristic


@dataclass(slots=True)
class Entry[S, A](Node[S, A]):
    index: int = 0  # Generation order; breaks f ties deterministically
    cost: float = 0.0  # g: path cost from the root


@searcher("astar", guidance="heuristic", heads=("value",))
def search[S: Hashable, A](
    problem: Problem[S, A],
    heuristic: Heuristic[S],
    *,
    max_expansions: int = 1_000_000,
    evaluation_batch_size: int = 1,
    heuristic_weight: float = 1.0,
    pruning_policy: str = "cost_dominance",
    batching_policy: str = "strict",
    control: Control = Control(),
) -> Report[S, A]:
    """Expand in increasing f = g + heuristic_weight * h, evaluating h in batches.

    pruning_policy
        none            tree search
        lazy            never expand a state twice (first expansion wins)
        cost_dominance  keep the cheapest known path to each state, reopening when a cheaper
                        one appears
    batching_policy
        strict     evaluate waiting nodes whenever one of them could precede the frontier's
                   best, which preserves A*'s expansion order at the cost of smaller batches
        threshold  only evaluate once a full batch is waiting; faster, but expansion order
                   (and so optimality) is approximate
    """
    if (
        max_expansions < 0
        or evaluation_batch_size < 1
        or not isfinite(heuristic_weight)
        or heuristic_weight < 0
    ):
        raise ValueError("invalid A* budget, batch size, or heuristic weight")
    if pruning_policy not in {"none", "lazy", "cost_dominance"} or batching_policy not in {
        "strict",
        "threshold",
    }:
        raise ValueError("invalid A* pruning or batching policy")

    root: Entry[S, A] = Entry(problem.initial_state)
    expanded, generated = 0, 1
    if problem.is_goal(root.state):
        return Report(Termination.SOLVED, expanded, generated, solution(problem, root))
    if control.stop_requested():
        return Report(Termination.CANCELLED, expanded, generated)
    if max_expansions == 0:
        return Report(Termination.EXPANSION_LIMIT, expanded, generated)

    pending = [root]  # Generated, waiting for a heuristic value
    frontier: list[tuple[float, int, Entry[S, A]]] = []  # Heap ordered by f
    best = {root.state: 0.0}  # Cheapest g found so far per state (cost_dominance)
    closed: set[S] = set()  # Expanded states (lazy)

    while frontier or pending:
        # Decide whether the waiting nodes must be evaluated before the next expansion. Their
        # g is a lower bound on their f, so under "strict" any pending node with g <= the
        # frontier's best f might belong ahead of it
        if pending and (
            not frontier
            or len(pending) >= evaluation_batch_size
            or (
                batching_policy == "strict" and min(node.cost for node in pending) <= frontier[0][0]
            )
        ):
            if control.stop_requested():
                break
            for node, h in zip(pending, heuristic([n.state for n in pending]), strict=True):
                f = node.cost + heuristic_weight * max(h, 0)
                if not isfinite(h) or not isfinite(f):
                    raise ValueError("A* heuristic and priority must be finite")
                heappush(frontier, (f, node.index, node))
            pending.clear()

        _, _, node = heappop(frontier)
        # Skip entries made stale by a cheaper path found after they were queued
        if pruning_policy == "cost_dominance" and node.cost > best[node.state]:
            continue
        if problem.is_goal(node.state):
            return Report(Termination.SOLVED, expanded, generated, solution(problem, node))
        if control.stop_requested():
            break
        if pruning_policy == "lazy" and node.state in closed:
            continue
        if expanded >= max_expansions:
            return Report(Termination.EXPANSION_LIMIT, expanded, generated)
        if pruning_policy == "lazy":
            closed.add(node.state)

        expanded += 1
        for action in problem.actions(node.state):
            state = problem.next_state(node.state, action)
            if state == node.state:
                continue
            step = problem.step_cost(node.state, action)
            cost = node.cost + step
            if step < 0 or not isfinite(cost):
                raise ValueError("A* requires finite nonnegative costs")
            if pruning_policy == "cost_dominance":
                if state in best and cost >= best[state]:
                    continue
                best[state] = cost
            child = Entry(state, (node, action), generated, cost)
            generated += 1
            if problem.is_goal(state):
                # h(goal) = 0, so a goal can be queued without a model call
                heappush(frontier, (cost, child.index, child))
            else:
                pending.append(child)

    status = Termination.CANCELLED if control.stop_requested() else Termination.EXHAUSTED
    return Report(status, expanded, generated)
