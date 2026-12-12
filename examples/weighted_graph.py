"""A custom deterministic problem: BFS minimizes moves; A* minimizes cost."""

from research.search import astar, bfs


class Graph:
    initial_state = "start"
    edges = {"start": {"goal": 10.0, "middle": 1.0}, "middle": {"goal": 1.0}}

    def is_goal(self, state: str) -> bool:
        return state == "goal"

    def actions(self, state: str):
        return self.edges.get(state, {})

    def next_state(self, state: str, action: str) -> str:
        return action

    def step_cost(self, state: str, action: str) -> float:
        return self.edges[state][action]


def main() -> None:
    graph = Graph()
    breadth = bfs.search(graph, max_expansions=4).result
    best = astar.search(graph, lambda states: [0.0] * len(states), max_expansions=4).result
    if breadth is None or best is None or (breadth.solution_cost, best.solution_cost) != (10, 2):
        raise RuntimeError("expected BFS and A* to optimize different objectives")
    print(f"BFS cost: {breadth.solution_cost}; A* cost: {best.solution_cost}")


if __name__ == "__main__":
    main()
