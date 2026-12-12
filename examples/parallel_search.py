"""Solve a batch of Sokoban levels in parallel worker processes, without a config file.

`SearchWorker` is the same callable the bootstrap apps use; here it runs plain BFS, so no model
is involved. Swap `backend` for "serial" or "thread" to compare.
"""

from pathlib import Path
from time import perf_counter

from research.bootstrap import Job, SearchWorker
from research.envs import ENVS
from research.parallel import WorkerPool

LEVELS = Path(__file__).parents[1] / "datasets" / "sokoban" / "test.txt"


def main(count: int = 16, budget: int = 100_000) -> None:
    spec = ENVS.get("sokoban")
    with LEVELS.open() as lines:
        instances = [spec.parse(next(lines).strip()) for _ in range(count)]

    # Each worker process builds its own SearchWorker from these (pickled) arguments
    arguments = ({"name": "sokoban"}, {"name": "bfs"}, instances, None)
    started = perf_counter()
    with WorkerPool(SearchWorker, arguments, workers=4, backend="process") as pool:
        attempts = pool.map([Job(index, budget) for index in range(count)])
    elapsed = perf_counter() - started

    solved = sum(attempt.report.solved for attempt in attempts)
    search_time = sum(attempt.seconds for attempt in attempts)
    print(
        f"BFS solved {solved}/{count} levels within {budget} expansions: "
        f"{search_time:.1f}s of search in {elapsed:.1f}s of wall time"
    )


# Required for process pools: worker processes import this file, and must not rerun main()
if __name__ == "__main__":
    main()
