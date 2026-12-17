"""Train a search-guidance model with the bootstrap loop.

    research bootstrap-train configs/bootstrap/sokoban_levin.yaml [key=value ...] [--overwrite]

Everything about the run comes from the config: the environment, the search algorithm, the
model, and how many searches run in parallel. The run directory receives

    config.yaml        the fully resolved config (bootstrap-test reads it back)
    split.json         which dataset lines were used for training and validation
    checkpoint.pt      model weights plus the spec needed to rebuild the model
    train_result.json  every search attempt and learning step, per round
    train.log
"""

import argparse
import logging
from pathlib import Path
from random import Random
from time import monotonic

import torch
from omegaconf import DictConfig

from research.bootstrap import TrainOptions, TrajectoryLearner, experiment, train
from research.config import load_config, save_config, to_dict
from research.envs import ENVS
from research.logs import setup_logging
from research.models import OPTIMIZERS, save_checkpoint
from research.parallel import StopFlag
from research.runs import prepare_run_dir, seed_everything, write_json

log = logging.getLogger(__name__)


def run(config: DictConfig, *, overwrite: bool = False) -> dict:
    cfg = to_dict(config)
    started = monotonic()

    # --- Run directory ----------------------------------------------------------------
    output = prepare_run_dir(cfg["output_dir"], overwrite=overwrite)
    setup_logging(output / "train.log", **cfg.get("logging", {}))
    save_config(config, output / "config.yaml")
    seed_everything(cfg["seed"])
    if cfg.get("torch_threads"):
        torch.set_num_threads(cfg["torch_threads"])

    # --- Data: problem instances and the train/validation split -------------------------
    spec = ENVS.get(cfg["env"]["name"])
    encoder = cfg["env"].get("encoder", "one_hot")
    data = cfg["data"]
    instances = experiment.load_instances(
        spec, data.get("train"), builtin_count=data["num_train"] + data["num_validate"]
    )
    train_ids, validation_ids = experiment.split_indices(data, len(instances), cfg["seed"])
    write_json(
        output / "split.json",
        dict(
            seed=cfg["seed"],
            source=data.get("train"),
            training_indices=train_ids,
            validation_indices=validation_ids,
        ),
    )
    log.info(
        "%s: %d training and %d validation problems",
        spec.title, len(train_ids), len(validation_ids),
    )  # fmt: skip

    # --- Model, optimizer, learner ------------------------------------------------------
    shape = experiment.observation_shape(spec, encoder, instances, [*train_ids, *validation_ids])
    model_spec = experiment.model_spec(cfg["model"], shape, spec.num_actions)
    model = experiment.build_model(model_spec, cfg["device"])
    experiment.check_search_model(cfg["search"], model)
    optimizer = OPTIMIZERS.build(cfg["optimizer"], model.parameters())
    learner = TrajectoryLearner(
        model, optimizer, instances, spec.encoders[encoder], seed=cfg["seed"], **cfg["learner"]
    )

    def save() -> None:
        save_checkpoint(
            output / "checkpoint.pt",
            model,
            model_spec,
            env=spec.name,
            encoder=encoder,
            shape=list(shape),
        )

    # --- Parallel search ----------------------------------------------------------------
    stop = StopFlag()
    pool, sync_weights = experiment.make_search_pool(
        cfg, instances, [*train_ids, *validation_ids], model, stop
    )

    def learn(attempts):
        report = learner(attempts)
        sync_weights()  # Make the update visible to the search workers
        return report

    # --- Train --------------------------------------------------------------------------
    try:
        with pool, stop.on_interrupt():
            result = train(
                train_ids,
                validation_ids,
                pool.map,
                learn,
                TrainOptions(**cfg["bootstrap"]),
                rng=Random(cfg["seed"]),
                stop=stop.is_set,
                checkpoint=save,
            )
    except BaseException:
        save()  # Keep whatever was learned before the failure
        raise

    summary = experiment.train_result_json(result)
    summary["wall_time_seconds"] = monotonic() - started
    write_json(output / "train_result.json", summary)
    log.info(
        "Training %s after %d rounds; results in %s",
        "stopped early" if result.stopped else "finished", len(result.rounds), output,
    )  # fmt: skip
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="research bootstrap-train", description=__doc__.split("\n")[0]
    )
    parser.add_argument("config", type=Path, help="YAML config file")
    parser.add_argument("overrides", nargs="*", help="key.path=value config overrides")
    parser.add_argument(
        "--overwrite", action="store_true", help="replace an existing run directory"
    )
    args = parser.parse_args(argv)
    run(load_config(args.config, args.overrides), overwrite=args.overwrite)


if __name__ == "__main__":
    main()
