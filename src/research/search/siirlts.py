"""SIIRLTS: root-LTS with rerooting weights from state-graph clusters and a learned heuristic.

The rerooter records the graph of states the search touches and periodically clusters it
(Leiden). A node expanded in a sparsely explored cluster, or with a low predicted cost-to-go,
gets more rerooting weight. The many `weight_mode` variants select which nodes are counted per
cluster and how nodes generated since the last clustering inherit a weight.
"""

from collections import Counter
from collections.abc import Hashable
from math import ceil, exp, isfinite

from . import rlts
from .base import Control, Problem, Report, searcher
from .best_first import GuidedNode
from .clustering import leiden_hierarchy
from .guidance import Guide


class Rerooter[S: Hashable, A]:
    """SIIRLTS weights from state-graph cluster counts and predicted cost-to-go."""

    def __init__(
        self,
        *,
        weight_mode: str = "all_count_parent_increment",
        robust_mode: str = "none",
        cluster_level: str = "max",
        graph_update_factor: float = 1.2,
        cluster_scale: float = 1.0,
        heuristic_scale: float = 1.0,
        heuristic_alpha: float = 1.0,
        leiden_resolution: float = 0.1,
        seed: int = 0,
    ):
        modes = {
            "zeros",
            "closed_count",
            "closed_count_increment",
            "closed_count_parent_increment",
            "open_count",
            "open_count_increment",
            "open_count_parent_increment",
            "all_count",
            "all_count_increment",
            "all_count_parent",
            "all_count_parent_increment",
        }
        if (
            weight_mode not in modes
            or cluster_level not in {"min", "half", "max"}
            or robust_mode not in {"none", "cluster", "heuristic", "both"}
            or any(
                not isfinite(x) or x < 0
                for x in (
                    graph_update_factor,
                    cluster_scale,
                    heuristic_scale,
                    heuristic_alpha,
                    leiden_resolution,
                )
            )
            or not leiden_resolution
        ):
            raise ValueError("invalid SIIRLTS settings")
        self.mode, self.robust, self.level = weight_mode, robust_mode, cluster_level
        self.factor, self.cluster_scale = graph_update_factor, cluster_scale
        self.heuristic_scale, self.alpha, self.resolution, self.seed = (
            heuristic_scale,
            heuristic_alpha,
            leiden_resolution,
            seed,
        )
        # The state graph seen so far: one vertex per distinct state, one edge per transition
        self.vertices: dict[S, int] = {}
        self.edges: list[tuple[int, int]] = []
        self.nodes: list[GuidedNode[S, A]] = []
        self.expanded: list[GuidedNode[S, A]] = []
        # Latest clustering: vertex -> cluster id, and how many counted nodes each cluster holds
        self.membership: list[int] = []
        self.counts: Counter[int] = Counter()
        # Re-clustering happens on a geometric schedule of inference batches
        self.batches, self.next_update = -1, 1
        self.total = self.raw_total = self.cluster_total = self.heuristic_total = 0.0
        self.base = 1.0
        self.weights: dict[int, tuple[float, ...]] = {}
        self.path: list[tuple[float, ...]] = []

    def vertex(self, state: S) -> int:
        return self.vertices.setdefault(state, len(self.vertices))

    def generated(self, node: GuidedNode[S, A]) -> None:
        self.vertex(node.state)
        self.nodes.append(node)

    def visited(self, parent: GuidedNode[S, A], state: S) -> None:
        self.edges.append((self.vertex(parent.state), self.vertex(state)))

    def batch_inferenced(self, frontier: tuple[GuidedNode[S, A], ...]) -> None:
        """Re-cluster the state graph when the update schedule says it is time."""
        self.batches += 1
        if self.mode == "zeros" or self.batches < self.next_update:
            return
        if self.level == "min":
            self.membership = list(range(len(self.vertices)))
        else:
            levels = leiden_hierarchy(
                len(self.vertices), self.edges, seed=self.seed, resolution=self.resolution
            )
            self.membership = levels[len(levels) // 2 if self.level == "half" else -1]
        counted = (
            self.expanded
            if self.mode.startswith("closed")
            else (frontier if self.mode.startswith("open") else self.nodes)
        )
        self.counts = Counter(self.membership[self.vertex(n.state)] for n in counted)
        self.next_update = ceil(self.next_update * self.factor)

    def cluster_weight(self, node: GuidedNode[S, A]) -> float:
        if self.mode == "zeros":
            return 0.0
        vertex = self.vertex(node.state)
        # States first seen after the last clustering have no cluster yet; fall back on the
        # parent's cluster weight according to the mode
        if vertex >= len(self.membership):
            assert node.parent is not None  # `weight` never asks this of the root
            parent = self.weights[node.parent.index][1]
            if self.mode == "all_count_parent":
                return parent
            return parent / (parent + 1) if self.mode.endswith("parent_increment") else 0.0
        cluster = self.membership[vertex]
        if self.mode.endswith("increment"):
            self.counts[cluster] += 1
        return 1 / self.counts[cluster] if self.counts[cluster] else 0.0

    def weight(self, node: GuidedNode[S, A]) -> float:
        """Rerooting weight = cluster term + heuristic term, optionally normalised (robust)."""
        self.expanded.append(node)
        root = node.parent is None
        if root:
            self.base = max(1.0, node.heuristic)
        cluster = 1.0 if root else self.cluster_scale * self.cluster_weight(node)
        heuristic = (
            1.0 if root else self.heuristic_scale * exp(-self.alpha * node.heuristic / self.base)
        )
        raw = 1.0 if root else cluster + heuristic
        self.cluster_total += cluster
        self.heuristic_total += heuristic
        self.raw_total += raw
        weight = raw
        if not root:
            if self.robust == "cluster":
                weight = cluster / self.cluster_total + heuristic
            elif self.robust == "heuristic":
                weight = cluster + heuristic / self.heuristic_total
            elif self.robust == "both":
                weight = raw / self.raw_total
        self.total += weight
        self.weights[node.index] = (
            weight,
            cluster,
            heuristic,
            self.total,
            self.cluster_total,
            self.heuristic_total,
        )
        return weight

    def solved(self, node: GuidedNode[S, A]) -> None:
        ancestor = node.parent
        while ancestor is not None:
            self.path.append(self.weights[ancestor.index])
            ancestor = ancestor.parent
        self.path.reverse()

    def metrics(self) -> dict[str, object]:
        keys = (
            "weights",
            "cluster_weights",
            "heuristic_weights",
            "cumulative_weights",
            "cumulative_cluster_weights",
            "cumulative_heuristic_weights",
        )
        return {
            "cumulative_weight_cluster": self.cluster_total,
            "cumulative_weight_heuristic": self.heuristic_total,
            "graph_edges": len(self.edges),
            **{
                f"solution_path_{key}": [entry[i] for entry in self.path]
                for i, key in enumerate(keys)
            },
        }


@searcher("siirlts", guidance="policy", heads=("policy", "value"))
def search[S: Hashable, A](
    problem: Problem[S, A],
    policy: Guide[S, A],
    *,
    max_expansions: int = 1_000_000,
    evaluation_batch_size: int = 1,
    policy_mix_epsilon: float = 0.0,
    pruning_policy: str = "eager",
    goal_check: str = "generated",
    cost_mode: str = "slenderness",
    control: Control = Control(),
    seed: int = 0,
    **reroot_options,
) -> Report[S, A]:
    """Root-LTS with a fresh SIIRLTS `Rerooter`; `reroot_options` are its constructor options."""
    return rlts.search(
        problem,
        policy,
        max_expansions=max_expansions,
        evaluation_batch_size=evaluation_batch_size,
        policy_mix_epsilon=policy_mix_epsilon,
        pruning_policy=pruning_policy,
        goal_check=goal_check,
        cost_mode=cost_mode,
        control=control,
        rerooter=Rerooter(seed=seed, **reroot_options),
    )
