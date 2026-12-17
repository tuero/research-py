"""Config-to-objects glue shared by the bootstrap train and test apps.

Each function turns one config section into the thing it describes. The apps in
`research.apps` call them in order, so reading an app top to bottom shows the whole experiment.
"""

import copy
import json
import logging
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from random import Random
from typing import Any

import torch
from torch import nn

from research.envs import EnvSpec
from research.models import MODELS, heads_of
from research.parallel import StopFlag, WorkerPool
from research.search import SEARCHERS

from .loop import Attempt, EvalResult, Job, TrainResult
from .worker import SearchWorker

log = logging.getLogger(__name__)

type Instance = tuple[Any, Any]  # (level, initial_state)

# --- Data ---------------------------------------------------------------------------------


def load_instances(spec: EnvSpec, path: str | None, *, builtin_count: int = 1) -> list[Instance]:
    """Parse one problem per line of `path`.

    With no path, return `builtin_count` copies of the environment's tiny example board: enough
    to smoke-test the whole pipeline without a dataset.
    """
    parse = spec.parse
    if parse is None or spec.make_problem is None:
        raise ValueError(f"environment {spec.name!r} has no search problem instances")
    if path is None:
        if spec.example is None:
            raise ValueError(f"environment {spec.name!r} has no built-in example; set a data file")
        return [parse(spec.example)] * builtin_count
    instances = []
    with Path(path).open(encoding="utf-8") as lines:
        for number, line in enumerate(lines, 1):
            try:
                if not line.strip():
                    raise ValueError("blank record")
                instances.append(parse(line.rstrip("\r\n")))
            except ValueError as error:
                raise ValueError(f"{path}:{number}: {error}") from error
    if not instances:
        raise ValueError(f"{path}: no records")
    return instances


def split_indices(data: Mapping[str, Any], count: int, seed: int) -> tuple[list[int], list[int]]:
    """Choose which of `count` instances are for training and which for validation.

    Either sample `num_train` + `num_validate` at random (seeded), or reuse the indices recorded
    in an earlier run's `split.json` via `data.split_file`.
    """
    if data.get("split_file"):
        split = json.loads(Path(data["split_file"]).read_text(encoding="utf-8"))
        train, validate = split["training_indices"], split["validation_indices"]
        if not train or any(not 0 <= i < count for i in (*train, *validate)):
            raise ValueError(f"{data['split_file']}: invalid dataset indices")
        return train, validate
    num_train, num_validate = data["num_train"], data["num_validate"]
    if num_train < 1 or num_validate < 0 or num_train + num_validate > count:
        raise ValueError(
            f"cannot take {num_train} training + {num_validate} validation problems from {count}"
        )
    indices = Random(seed).sample(range(count), num_train + num_validate)
    return indices[:num_train], indices[num_train:]


def observation_shape(
    spec: EnvSpec, encoder: str, instances: Sequence[Instance], indices: Sequence[int]
) -> tuple[int, ...]:
    """The encoded shape of the selected instances, which must all encode to the same shape.

    Measured by encoding each one, so it holds for any environment whatever its level type.
    """
    encode = spec.encoders[encoder]
    shapes = {tuple(encode(*instances[i]).shape) for i in indices}
    if len(shapes) != 1:
        raise ValueError(f"instances must share one size for this model, found {sorted(shapes)}")
    return shapes.pop()


# --- Model --------------------------------------------------------------------------------


def model_spec(model: Mapping[str, Any], shape: Sequence[int], num_actions: int) -> dict:
    """The config's `model` section completed with what only the data knows."""
    return {**model, "shape": list(shape), "num_actions": num_actions}


def check_search_model(search: Mapping[str, Any], model: nn.Module) -> None:
    """Fail early if the search algorithm needs a head the model does not have."""
    missing = set(SEARCHERS.get(search["name"]).heads) - set(heads_of(model))
    if missing:
        raise ValueError(
            f"search {search['name']!r} needs model heads {sorted(missing)}; "
            f"the model has {list(heads_of(model))}"
        )


def build_model(spec: Mapping[str, Any], device: str) -> nn.Module:
    return MODELS.build(spec).to(device)


# --- Parallel search ----------------------------------------------------------------------


def make_search_pool(
    cfg: Mapping[str, Any],
    instances: Sequence[Instance],
    indices: Sequence[int],
    model: nn.Module,
    stop: StopFlag,
) -> tuple[WorkerPool[Job, Attempt], Callable[[], None]]:
    """Start the pool of search workers described by `cfg.workers`.

    `indices` are the instances jobs will refer to. Only those are handed to the workers (keyed
    by their index), so a process pool does not copy a whole dataset into every worker when a
    run uses a small part of it.

    Returns the pool and a `sync_weights` function to call after every model update. Search and
    learning never overlap, so updating the weights between batches is race-free. What the
    workers read depends on the backend and on where the model lives:

        serial / thread        the trained model itself
        process, model on GPU  the trained model itself: Torch passes the workers handles to its
                               GPU memory, so `sync_weights` only waits for the update to finish
        process, otherwise     a CPU replica in shared memory, which `sync_weights` copies the
                               trained weights into. Windows cannot share GPU memory between
                               processes, so there a GPU model is searched with this way too
    """
    workers = {"count": 1, "backend": "serial", **cfg.get("workers", {})}
    selected = {index: instances[index] for index in indices}
    device = next(model.parameters()).device
    if workers["backend"] == "process" and device.type == "cuda" and sys.platform != "win32":
        arguments = (cfg["env"], cfg["search"], selected, model, str(device), stop, 1)

        def sync_weights() -> None:
            torch.cuda.synchronize(device)  # Workers are separate GPU clients: finish writing first

    elif workers["backend"] == "process":
        device = torch.device("cpu")
        replica = copy.deepcopy(model).to("cpu").share_memory()
        arguments = (cfg["env"], cfg["search"], selected, replica, "cpu", stop, 1)

        def sync_weights() -> None:
            replica.load_state_dict(model.state_dict())  # In-place copy into shared memory

    else:
        arguments = (cfg["env"], cfg["search"], selected, model, str(device), stop, None)

        def sync_weights() -> None:
            pass

    log.info(
        "Searching with %d %s worker(s), model inference on %s",
        workers["count"], workers["backend"], device,
    )  # fmt: skip
    pool = WorkerPool(
        SearchWorker,
        arguments,
        workers=workers["count"],
        backend=workers["backend"],
        name="search",
    )
    return pool, sync_weights


# --- Results ------------------------------------------------------------------------------


def attempt_json(attempt: Attempt) -> dict:
    report = attempt.report
    output: dict[str, Any] = dict(
        instance_index=attempt.index,
        expansion_budget=attempt.budget,
        termination=str(report.termination),
        expanded=report.expanded,
        generated=report.generated,
        elapsed_seconds=attempt.seconds,
        solved=report.solved,
    )
    if report.result is not None:
        output["solution_cost"] = report.result.solution_cost
        output["solution_length"] = len(report.result.trajectory)
        if report.result.log_path_probability is not None:
            output["solution_log_path_probability"] = report.result.log_path_probability
    if report.metrics:
        output["metrics"] = report.metrics
    return output


def phase_json(attempts: Sequence[Attempt]) -> dict:
    """Totals for a group of searches, followed by each attempt."""
    return dict(
        statistics=dict(
            searches=len(attempts),
            solved=sum(a.report.solved for a in attempts),
            expanded=sum(a.report.expanded for a in attempts),
            generated=sum(a.report.generated for a in attempts),
            search_seconds=sum(a.seconds for a in attempts),
        ),
        attempts=[attempt_json(a) for a in attempts],
    )


def train_result_json(result: TrainResult) -> dict:
    learning = [report for r in result.rounds for report in r.learning]
    return dict(
        stopped=result.stopped,
        totals=dict(
            rounds=len(result.rounds),
            optimizer_steps=sum(x.optimizer_steps for x in learning),
            training_examples=sum(x.training_examples for x in learning),
            expanded=sum(a.report.expanded for r in result.rounds for a in r.training),
        ),
        rounds=[
            dict(
                expansion_budget=r.budget,
                training=phase_json(r.training),
                learning=[
                    dict(
                        optimizer_steps=x.optimizer_steps,
                        training_examples=x.training_examples,
                        mean_loss=x.mean_loss,
                    )
                    for x in r.learning
                ],
                validation=phase_json(r.validation),
            )
            for r in result.rounds
        ],
    )


def eval_result_json(result: EvalResult, instance_count: int) -> dict:
    attempts = [a for r in result.rounds for a in r.attempts]
    return dict(
        stopped=result.stopped,
        totals=dict(
            instances=instance_count,
            solved=instance_count - len(result.outstanding),
            # Work across every attempt, retries included
            expanded=sum(a.report.expanded for a in attempts),
            # Work spent only by the attempts that succeeded
            solved_expanded=sum(a.report.expanded for a in attempts if a.report.solved),
        ),
        rounds=[dict(expansion_budget=r.budget, **phase_json(r.attempts)) for r in result.rounds],
        outstanding_instances=result.outstanding,
    )
