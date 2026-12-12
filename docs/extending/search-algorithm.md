# Add a search algorithm

A search algorithm is a function that takes a problem and returns a `Report`. Registering it
with `@searcher` makes it selectable as `search.name` in a config.

## The function

```python
@searcher(name, guidance=..., heads=...)
def search(problem, [guidance,] *, max_expansions=..., control=Control(), **options) -> Report
```

| Part | Meaning |
|---|---|
| `problem` | Anything satisfying the [`Problem` contract](../reference/search-algorithms.md) |
| second argument | Present only for guided algorithms; see below |
| `max_expansions` | The budget. The bootstrap apps pass each round's budget here |
| `control` | Poll `control.stop_requested()` between expansions and return `Termination.CANCELLED` when it is true. This is how time limits and Ctrl-C reach a search |
| other keyword options | Whatever the algorithm needs; they are filled from the config's `search` section |

The decorator's two arguments tell the apps what to pass and what the model must provide:

| `guidance` | The function's second argument | Typical `heads` |
|---|---|---|
| `None` (default) | none | `()` |
| `"policy"` | a `Guide`: called with a batch of `Request`s, returns per-action weights and a heuristic value | `("policy",)` or `("policy", "value")` |
| `"heuristic"` | a `Heuristic`: called with a batch of states, returns cost-to-go estimates | `("value",)` |

## Example: reusing the best-first loop

Many policy-guided algorithms differ only in the order they expand nodes. For those,
`research.search.best_first.search` owns the loop (batched model calls, duplicate pruning,
budget, cancellation) and takes a `priority` function. This is all of a greedy search that
always expands the most probable path:

```python title="src/research/search/greedy.py"
"""Greedy policy search: always expand the most probable path found so far."""

from collections.abc import Hashable

from research.search import best_first
from research.search.base import Control, Problem, Report, searcher
from research.search.guidance import Guide


def _priority(node: best_first.GuidedNode) -> float:
    return -node.log_probability  # Lower is expanded first


@searcher("greedy_policy", guidance="policy", heads=("policy",))
def search[S: Hashable, A](
    problem: Problem[S, A],
    policy: Guide[S, A],
    *,
    max_expansions: int = 1_000_000,
    evaluation_batch_size: int = 1,
    policy_mix_epsilon: float = 0.0,
    pruning_policy: str = "eager",
    control: Control = Control(),
) -> Report[S, A]:
    return best_first.search(
        problem,
        policy,
        priority=_priority,
        max_expansions=max_expansions,
        evaluation_batch_size=evaluation_batch_size,
        policy_mix_epsilon=policy_mix_epsilon,
        pruning_policy=pruning_policy,
        goal_check="generated",
        control=control,
    )
```

A node offers `cost`, `log_probability`, `heuristic`, `depth`, and `parent` to build a
priority from. `levin.py` and `phs.py` are written this way and are about forty lines each.

Then import the module so the registration runs:

```python title="src/research/search/__init__.py"
from . import astar, bfs, greedy, levin, phs, rlts, siirlts
```

## Example: writing the loop yourself

An algorithm with its own structure writes its own loop. The helpers in
`research.search.base` cover the bookkeeping: `Node` records a state and the edge that
produced it, and `solution(problem, goal_node)` walks back to build the `Solution`.
`bfs.py` is the shortest complete example:

```python
@searcher("bfs")
def search(problem, *, max_expansions=1_000_000, pruning_policy="greedy", control=Control()):
    root = Node(problem.initial_state)
    queue = deque([root])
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
            ...
    return Report(Termination.EXHAUSTED, expanded, generated)
```

Fill in `expanded` and `generated` whether or not a solution is found: the bootstrap loop's
budget schedule and the result files rely on them. Algorithm-specific numbers can go in
`Report.metrics`.

## Use it

```yaml title="configs/bootstrap/sokoban_greedy.yaml"
base: base.yaml
output_dir: runs/sokoban-greedy

search:
  name: greedy_policy
  evaluation_batch_size: 32
  policy_mix_epsilon: 0.01

model:
  name: conv_net
  heads: [policy]
  body: {channels: 32, blocks: 4, batch_norm: false}
```

```sh
uv run research bootstrap-train configs/bootstrap/sokoban_greedy.yaml
```

If the configured model lacks a head the algorithm declared, the run stops with a message
before any search starts.

## Test it

A search needs no environment to test. `tests/test_search.py` uses small handwritten graphs
and checks each algorithm's solution, its counts, the expansion limit, and cancellation; a new
algorithm should get the same.
