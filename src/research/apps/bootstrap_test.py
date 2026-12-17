"""Evaluate a bootstrap-trained model on held-out problems.

    research bootstrap-test runs/sokoban-levin [key=value ...] [--name NAME] [--checkpoint FILE]

The run directory's `config.yaml` supplies the environment, search algorithm, and test
settings, so only what differs from training needs to be overridden (for example
`data.test=other.txt` or `search.policy_mix_epsilon=0`). Unsolved problems are retried with a
growing budget, as set by the config's `test` section. Writes `test_result.json` and `test.log`
into the run directory (`test-NAME_result.json` with `--name`).
"""

import argparse
import logging
from pathlib import Path
from time import monotonic

import torch
from omegaconf import DictConfig

from research.bootstrap import EvalOptions, evaluate, experiment
from research.config import load_config, to_dict
from research.envs import ENVS
from research.logs import setup_logging
from research.models import load_checkpoint
from research.parallel import StopFlag
from research.runs import seed_everything, write_json

log = logging.getLogger(__name__)


def run(
    config: DictConfig,
    run_dir: Path,
    *,
    checkpoint: Path | None = None,
    name: str = "",
    overwrite: bool = False,
) -> dict:
    cfg = to_dict(config)
    started = monotonic()
    stem = f"test-{name}" if name else "test"
    result_path = run_dir / f"{stem}_result.json"
    if result_path.exists() and not overwrite:
        raise FileExistsError(f"{result_path} exists; pass --overwrite or choose another --name")
    setup_logging(run_dir / f"{stem}.log", **cfg.get("logging", {}))
    seed_everything(cfg["seed"])
    if cfg.get("torch_threads"):
        torch.set_num_threads(cfg["torch_threads"])

    # --- Model: rebuilt from the checkpoint's own spec ----------------------------------
    spec = ENVS.get(cfg["env"]["name"])
    encoder = cfg["env"].get("encoder", "one_hot")
    model, meta = load_checkpoint(checkpoint or run_dir / "checkpoint.pt", cfg["device"])
    if (meta["env"], meta["encoder"]) != (spec.name, encoder):
        raise ValueError(f"checkpoint was trained for {meta}, not {spec.name}/{encoder}")
    experiment.check_search_model(cfg["search"], model)

    # --- Data ---------------------------------------------------------------------------
    instances = experiment.load_instances(spec, cfg["data"].get("test"))
    indices = list(range(len(instances)))
    shape = experiment.observation_shape(spec, encoder, instances, indices)
    if list(shape) != meta["shape"]:
        raise ValueError(f"test boards encode to {shape}; the model expects {meta['shape']}")
    log.info("%s: %d test problems", spec.title, len(instances))

    # --- Parallel evaluation ------------------------------------------------------------
    stop = StopFlag()
    pool, _ = experiment.make_search_pool(cfg, instances, indices, model, stop)
    with pool, stop.on_interrupt():
        result = evaluate(indices, pool.map, EvalOptions(**cfg["test"]), stop=stop.is_set)

    summary = experiment.eval_result_json(result, len(instances))
    summary["wall_time_seconds"] = monotonic() - started
    write_json(result_path, summary)
    log.info(
        "Solved %d/%d test problems; results in %s",
        summary["totals"]["solved"], len(instances), result_path,
    )  # fmt: skip
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="research bootstrap-test", description=__doc__.split("\n")[0]
    )
    parser.add_argument("run_dir", type=Path, help="directory written by bootstrap-train")
    parser.add_argument("overrides", nargs="*", help="key.path=value config overrides")
    parser.add_argument(
        "--checkpoint", type=Path, help="weights to test (default: run_dir/checkpoint.pt)"
    )
    parser.add_argument("--name", default="", help="label for this evaluation's output files")
    parser.add_argument("--overwrite", action="store_true", help="replace an existing result file")
    args = parser.parse_args(argv)
    run(
        load_config(args.run_dir / "config.yaml", args.overrides),
        args.run_dir,
        checkpoint=args.checkpoint,
        name=args.name,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
