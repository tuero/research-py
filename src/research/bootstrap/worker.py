"""The callable that runs one search job; a `WorkerPool` holds one per worker.

A `SearchWorker` is built once per worker (in a spawned process, from pickled arguments) and
then called with small `Job`s. It holds everything a search needs: the parsed problem
instances, the configured algorithm, and the model that guides it.

How workers see new weights after each learning step depends on the pool backend:

    serial / thread   the worker holds the very model being trained, so there is nothing to do
    process, on GPU   the worker's model is a handle to the trained model's own GPU memory, so it
                      sees every update
    process, on CPU   the worker holds a CPU copy whose tensors live in shared memory. The main
                      process copies fresh weights into it between batches (`sync_weights` in
                      `experiment.py`) and every worker sees them immediately, with no messages
"""

import logging
from collections.abc import Mapping, Sequence
from functools import partial
from time import monotonic
from typing import Any

import torch
from torch import nn

from research.envs import ENVS
from research.models.predictor import Predictor
from research.parallel import StopFlag
from research.search import SEARCHERS, Control
from research.search.guidance import EncodedGuidance

from .loop import Attempt, Job

log = logging.getLogger(__name__)


class SearchWorker:
    def __init__(
        self,
        env: Mapping[str, Any],
        search: Mapping[str, Any],
        instances: Mapping[int, tuple[Any, Any]] | Sequence[tuple[Any, Any]],
        model: nn.Module | None,
        device: str = "cpu",
        stop: StopFlag | None = None,
        torch_threads: int | None = None,
    ):
        """
        env        the config's `env` section: {name, encoder, problem: {...options}}
        search     the config's `search` section: {name, ...algorithm options}
        instances  parsed (level, initial_state) pairs, looked up by `Job.index`: a list, or a
                   dict holding just the instances this pool will be asked about
        model      guidance model, or None for an unguided algorithm such as BFS
        torch_threads  set in worker processes so N workers do not each start N BLAS threads
        """
        if torch_threads is not None:
            torch.set_num_threads(torch_threads)
        self.spec = ENVS.get(env["name"])
        if self.spec.make_problem is None:
            raise ValueError(f"environment {self.spec.name!r} has no search problem")
        self.make_problem = self.spec.make_problem
        self.encode = self.spec.encoders[env.get("encoder", "one_hot")]
        self.problem_options = dict(env.get("problem") or {})
        self.searcher = SEARCHERS.get(search["name"])
        self.search_options = {k: v for k, v in search.items() if k != "name"}
        self.instances = instances
        if self.searcher.guidance is not None and model is None:
            raise ValueError(f"search {search['name']!r} is guided and needs a model")
        self.predict = Predictor(model, device) if model is not None else None
        self.stop = stop

    def __call__(self, job: Job) -> Attempt:
        level, initial_state = self.instances[job.index]
        problem = self.make_problem(level, initial_state, **self.problem_options)
        control = Control(
            deadline=None if job.time_left is None else monotonic() + job.time_left,
            cancelled=self.stop.is_set if self.stop is not None else None,
        )

        # Unguided algorithms take only the problem. Guided ones also take the model, wrapped
        # as the kind of guidance they declared ("policy" or "heuristic") when registering
        arguments: list[Any] = [problem]
        if self.searcher.guidance is not None:
            assert self.predict is not None  # Checked in __init__
            guidance = EncodedGuidance(partial(self.encode, level), self.predict, action_index=int)
            arguments.append(getattr(guidance, self.searcher.guidance))

        started = monotonic()
        report = self.searcher.run(
            *arguments, max_expansions=job.budget, control=control, **self.search_options
        )
        attempt = Attempt(job.index, job.budget, report, monotonic() - started)
        cost = "" if report.result is None else f"cost {report.result.solution_cost:g}, "
        log.debug(
            "  problem %d: %s, %sexpanded %d, generated %d, budget %d, %.2fs",
            job.index, report.termination, cost, report.expanded, report.generated,
            job.budget, attempt.seconds,
        )  # fmt: skip
        return attempt
