"""Breadth-first search: the unguided baseline."""

from collections import deque
from collections.abc import Hashable

from .base import Control, Node, Problem, Report, Termination, searcher, solution


@searcher("bfs")
def search[S: Hashable, A](
    problem: Problem[S, A],
    *,
    max_expansions: int = 1_000_000,
    pruning_policy: str = "greedy",
    control: Control = Control(),
) -> Report[S, A]:
    """Search in increasing depth; transition costs only affect the reported solution cost.

    `pruning_policy="greedy"` never generates the same state twice; `"none"` is tree search.
    """
    if max_expansions < 0 or pruning_policy not in {"none", "greedy"}:
        raise ValueError("invalid BFS budget or pruning policy")
    root: Node[S, A] = Node(problem.initial_state)
    queue = deque([root])
    discovered = {root.state} if pruning_policy == "greedy" else set()
    expanded, generated = 0, 1
    while queue:
        node = queue.popleft()
        if problem.is_goal(node.state):
            return Report(Termination.SOLVED, expanded, generated, solution(problem, node))
        if control.stop_requested():
            return Report(Termination.CANCELLED, expanded, generated)
        if expanded >= max_expansions:
            return Report(Termination.EXPANSION_LIMIT, expanded, generated)
        expanded += 1
        for action in problem.actions(node.state):
            child = problem.next_state(node.state, action)
            # A successor equal to its parent is a blocked move
            if child == node.state or child in discovered:
                continue
            if pruning_policy == "greedy":
                discovered.add(child)
            queue.append(Node(child, (node, action)))
            generated += 1
    status = Termination.CANCELLED if control.stop_requested() else Termination.EXHAUSTED
    return Report(status, expanded, generated)
