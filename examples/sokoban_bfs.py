"""Solve a built-in one-push board by calling a search function directly: no config needed."""

from research.envs.sokoban import EXAMPLE_BOARD, Action, Problem, parse_level
from research.search.bfs import search


def main() -> None:
    problem = Problem(*parse_level(EXAMPLE_BOARD))
    report = search(problem, max_expansions=100)
    result = report.result
    if result is None or [step.action for step in result.trajectory] != [Action.UP]:
        raise RuntimeError(f"expected a one-push solution: {report}")
    print(f"Solved in {len(result.trajectory)} move; expanded {report.expanded} states")


if __name__ == "__main__":
    main()
