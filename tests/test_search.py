from dataclasses import dataclass
from math import log

import pytest

from research.envs.sokoban import Problem, parse_level
from research.search import SEARCHERS, Control, Termination, astar, bfs, levin, phs, rlts, siirlts
from research.search.guidance import EncodedGuidance, Evaluation, Request


@dataclass
class Graph:
    """A hand-built weighted graph; an action is simply the name of the next node."""

    edges: dict[str, dict[str, float]]
    initial_state: str = "start"

    def is_goal(self, state):
        return state == "goal"

    def actions(self, state):
        return self.edges.get(state, ())

    def next_state(self, state, action):
        return action

    def step_cost(self, state, action):
        return self.edges[state][action]


def uniform(requests):
    return [Evaluation([1] * len(request.actions)) for request in requests]


def test_every_algorithm_is_registered_with_its_guidance_requirements():
    assert SEARCHERS.names() == ["astar", "bfs", "levin", "phs", "rlts", "siirlts"]
    assert SEARCHERS.get("bfs").guidance is None
    assert SEARCHERS.get("astar").guidance == "heuristic"
    assert SEARCHERS.get("phs").heads == ("policy", "value")
    assert SEARCHERS.get("levin").run is levin.search  # Registration leaves the function usable


def test_budget_and_cancellation_are_reported_with_counts():
    problem = Problem(*parse_level("1|3|00|02|03"))
    report = bfs.search(problem, max_expansions=1)
    assert (report.termination, report.expanded, report.generated) == (Termination.SOLVED, 1, 2)
    assert bfs.search(problem, max_expansions=0).termination == Termination.EXPANSION_LIMIT
    cancelled = Control(cancelled=lambda: True)
    assert bfs.search(problem, control=cancelled).termination == Termination.CANCELLED
    assert levin.search(problem, uniform, control=cancelled).termination == Termination.CANCELLED
    assert Control(deadline=0.0).stop_requested()  # A deadline in the past


def test_bfs_minimises_depth_and_astar_minimises_cost():
    graph = Graph({"start": {"goal": 9, " via": 1}, " via": {"goal": 1}})
    evaluated = []

    def heuristic(states):
        evaluated.extend(states)
        return [0] * len(states)

    opts = {"evaluation_batch_size": 8, "max_expansions": 10}
    assert bfs.search(graph).result.solution_cost == 9
    assert astar.search(graph, heuristic, **opts).result.solution_cost == 2
    assert "goal" not in evaluated  # Goals are queued without a model call
    # Threshold batching trades A*'s ordering guarantee for larger batches
    threshold = astar.search(graph, heuristic, **opts, batching_policy="threshold")
    assert threshold.result.solution_cost == 9


def test_astar_reopens_a_state_when_a_cheaper_path_is_found():
    graph = Graph({"start": {"join": 5, "detour": 1}, "detour": {"join": 1}, "join": {"goal": 6}})

    def heuristic(states):
        return [5 if s == "detour" else 0 for s in states]

    report = astar.search(graph, heuristic)
    assert report.expanded == 4 and report.result.solution_cost == 8
    assert [step.cost_from_goal for step in report.result.trajectory] == [8, 7, 6]


def test_encoded_guidance_aligns_predictions_with_the_requested_actions():
    def predict(observations):
        assert observations == ["FIRST", "SECOND"]
        return [[0.25, 0.5, 0.25], [0.5, 0.125, 0.375]], [3.0, 1.0]

    guide = EncodedGuidance(str.upper, predict, ("up", "right", "left").index)
    assert guide.policy([Request("first", ("left", "right")), Request("second", ("right",))]) == [
        Evaluation([0.25, 0.5], 3.0),
        Evaluation([0.125], 1.0),
    ]
    assert guide.heuristic(["first", "second"]) == [3.0, 1.0]


def test_levin_normalises_over_blocked_actions_before_discarding_them():
    level, state = parse_level("1|3|0|2|3")
    fixed = levin.search(Problem(level, state), uniform, max_expansions=1)
    filtered = levin.search(Problem(level, state, filter_blocked=True), uniform, max_expansions=1)
    assert fixed.generated == filtered.generated == 2
    assert fixed.result.log_path_probability == pytest.approx(-log(4))
    assert filtered.result.log_path_probability == 0


def test_levin_follows_the_policy_and_phs_also_uses_the_heuristic():
    graph = Graph(
        {"start": {"short": 1, "preferred": 1}, "short": {"goal": 1}, "preferred": {"goal": 2}}
    )

    def joint(requests):
        return [
            Evaluation([1] * len(r.actions), 100 if r.state == "short" else 0) for r in requests
        ]

    assert levin.search(graph, joint, goal_check="generated").result.solution_cost == 2
    assert phs.search(graph, joint, goal_check="generated").result.solution_cost == 3
    with pytest.raises(ValueError, match="dominance"):
        phs.search(graph, joint, pruning_policy="dominance")


@pytest.mark.parametrize("pruning", ["none", "eager", "lazy", "dominance"])
def test_levin_pruning_policies_all_solve_a_graph_with_a_cycle(pruning):
    graph = Graph({"start": {"a": 1, "b": 1}, "a": {"start": 1, "b": 1}, "b": {"goal": 1}})
    report = levin.search(graph, uniform, pruning_policy=pruning, max_expansions=50)
    assert report.result.solution_cost == 2


def test_root_lts_and_siirlts_weight_accounting():
    graph = Graph({"start": {"middle": 1}, "middle": {"goal": 1}})
    unit = rlts.search(graph, uniform, cost_mode="d_pi")
    assert unit.metrics == {"cumulative_weight_total": 1.0, "inference_batches": 3}
    # cluster_level="min" puts every state in its own cluster, so no clustering library is needed
    counted = siirlts.search(graph, uniform, cluster_level="min", goal_check="generated")
    assert counted.metrics["cumulative_weight_total"] == pytest.approx(2.5)
    assert counted.metrics["solution_path_cluster_weights"] == [1.0, 0.5]
    assert counted.metrics["graph_edges"] == 2


def test_siirlts_with_leiden_clustering_solves_sokoban():
    pytest.importorskip("leidenalg")
    level, state = parse_level("3|5|1|1|1|1|1|1|0|2|3|1|1|1|1|1|1")
    report = siirlts.search(Problem(level, state), uniform, max_expansions=50)
    assert report.solved and report.metrics["graph_edges"] > 0
