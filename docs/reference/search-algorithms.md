# Search algorithms

All search algorithms are single-agent and work on the same structural contract: anything with
these five members is a search problem.

```python
class Problem(Protocol):
    initial_state: S  # hashable

    def is_goal(self, state) -> bool: ...
    def actions(self, state) -> Iterable[A]: ...
    def next_state(self, state, action) -> S: ...
    def step_cost(self, state, action) -> float: ...
```

States must be hashable, since that identity is what duplicate pruning uses. A successor equal
to its parent is treated as a blocked move and dropped.

## Supported algorithms

| Name | Algorithm | Guidance | Model heads | Module |
|---|---|---|---|---|
| `bfs` | Breadth-first search | none | none | `research.search.bfs` |
| `astar` | Weighted A* with a batched heuristic | heuristic | value | `research.search.astar` |
| `levin` | Levin tree search (LTS) | policy | policy | `research.search.levin` |
| `phs` | PHS*: policy-guided heuristic search | policy | policy, value | `research.search.phs` |
| `rlts` | Root-LTS: LTS that can reroot at an ancestor | policy | policy | `research.search.rlts` |
| `siirlts` | Root-LTS with cluster- and heuristic-based rerooting | policy | policy, value | `research.search.siirlts` |

**Guidance** is what the algorithm takes as its second argument: nothing, a batched
cost-to-go function over states (`heuristic`), or a function returning per-action weights and
optionally a heuristic (`policy`). **Model heads** are the network outputs that guidance must
come from when a model supplies it. `bootstrap-train` checks them against the configured
model.

Each is a plain function that returns a `Report`:

```python
from research.search import levin

report = levin.search(problem, policy, max_expansions=10_000, pruning_policy="lazy")
report.termination  # solved, exhausted, expansion_limit, or cancelled
report.expanded  # also report.generated
report.result  # a Solution (trajectory, solution_cost, ...) or None
```

## Options

Every algorithm takes `max_expansions`, which the bootstrap apps set from the round's budget,
and `control`, for deadlines and cancellation. The rest go in the config's `search` section.

### `bfs`

| Option | Default | Meaning |
|---|---|---|
| `pruning_policy` | `greedy` | `greedy` never generates the same state twice; `none` is tree search |

BFS takes no guidance, so it needs no model. It is the baseline for checking an environment.

### `astar`

Expands in increasing `f = g + heuristic_weight * h`, evaluating `h` in batches.

| Option | Default | Meaning |
|---|---|---|
| `evaluation_batch_size` | 1 | States sent to the heuristic at once |
| `heuristic_weight` | 1.0 | Weight on `h`; above 1 is weighted A* |
| `pruning_policy` | `cost_dominance` | `none`: tree search. `lazy`: never expand a state twice. `cost_dominance`: keep the cheapest known path to each state, reopening when a cheaper one appears |
| `batching_policy` | `strict` | `strict`: evaluate waiting nodes whenever one could precede the frontier's best, preserving A*'s expansion order. `threshold`: wait for a full batch; faster, but expansion order is approximate |

### `levin` and `phs`

Both use the shared policy-guided best-first loop (`research.search.best_first`) and differ
only in a node's priority: LTS orders by path cost over path probability, and PHS* adds the
heuristic.

| Option | Default | Meaning |
|---|---|---|
| `evaluation_batch_size` | 1 | Nodes sent to the model at once |
| `policy_mix_epsilon` | 0.0 | Share of the uniform distribution mixed into the policy |
| `pruning_policy` | `none` | `none`: tree search. `eager`: drop a successor whose state was ever generated. `lazy`: drop a node at expansion if its state was already expanded. `dominance`: drop a node if an expanded path to its state was at least as cheap and as probable (not available for `phs`) |
| `goal_check` | `expanded` | `expanded`: stop when a goal node is popped. `generated`: stop as soon as a goal state is generated |

### `rlts`

Levin tree search whose cost may restart at any expanded ancestor that carries rerooting
weight. It takes the `levin` options (without `dominance` pruning), plus:

| Option | Default | Meaning |
|---|---|---|
| `cost_mode` | `slenderness` | How a path suffix is costed: `slenderness` or `d_pi` (depth over probability) |

Used by name on its own, only the root carries weight, so it never reroots. Its purpose is to
be given a *rerooter* that puts weight on promising subgoals; `siirlts` is one.

### `siirlts`

Root-LTS with a rerooter that records the graph of states the search touches and clusters it
periodically (Leiden). An expanded node's rerooting weight is the sum of two terms:

- a **cluster term**, `cluster_scale / n`, where `n` counts the nodes in the node's cluster, so
  sparsely explored clusters get more weight;
- a **heuristic term**, `heuristic_scale * exp(-heuristic_alpha * h / h_root)`, so nodes with a
  low predicted cost-to-go get more weight.

It needs the `clustering` extra (`uv sync --extra clustering`).

It takes the `rlts` options, with defaults `pruning_policy: eager` and
`goal_check: generated`, plus:

| Option | Default | Meaning |
|---|---|---|
| `weight_mode` | `all_count_parent_increment` | Which nodes are counted per cluster: expanded ones (`closed_count`), the frontier (`open_count`), or all generated (`all_count`). The `_increment` suffix also counts each node as it is expanded. The `_parent` variants let a state not yet clustered inherit from its parent's cluster weight. `zeros` turns the cluster term off |
| `robust_mode` | `none` | Normalise a term by its running total over the search: `cluster`, `heuristic`, `both`, or `none` |
| `cluster_level` | `max` | Level of the Leiden hierarchy to use: `max` (coarsest), `half`, or `min` (every state its own cluster) |
| `graph_update_factor` | 1.2 | Reclustering happens on a geometric schedule of inference batches; each gap is this many times the last |
| `cluster_scale` | 1.0 | Scale of the cluster term |
| `heuristic_scale` | 1.0 | Scale of the heuristic term |
| `heuristic_alpha` | 1.0 | How quickly the heuristic term falls as predicted cost-to-go rises |
| `leiden_resolution` | 0.1 | Resolution parameter of the Leiden clustering |
| `seed` | 0 | Clustering seed |

A solved search's `report.metrics` records the weights along the solution path.

## Guidance without a model

Guidance is just a callable, so a search can be driven by handwritten code. A policy guide
receives a batch of requests and returns one evaluation per request:

```python
from research.search.guidance import Evaluation


def uniform(requests):
    return [Evaluation(weights=[1.0] * len(r.actions)) for r in requests]


report = levin.search(problem, uniform, pruning_policy="lazy")
```

When a model supplies guidance, `research.search.guidance.EncodedGuidance` does the
translation: it encodes states into observations, calls the model in a batch, and picks out the
outputs for the legal actions.

## Multi-agent and game search

There is none yet, as in the C++ repo. A new algorithm family would get its own package beside
`search/` and `rl/`, with its own environment adapter.
