"""Guide Levin tree search with a handwritten policy instead of a model."""

from research.envs.sokoban import EXAMPLE_BOARD, Action, Problem, parse_level
from research.search.guidance import Evaluation
from research.search.levin import search


def favor_up(requests):
    return [Evaluation([8 if action == Action.UP else 1 for action in r.actions]) for r in requests]


def main() -> None:
    report = search(Problem(*parse_level(EXAMPLE_BOARD)), favor_up, max_expansions=10)
    if report.result is None or [step.action for step in report.result.trajectory] != [Action.UP]:
        raise RuntimeError(f"expected one successful push: {report}")
    print(f"Levin solved after {report.expanded} expansion(s)")


if __name__ == "__main__":
    main()
