"""Train an RL agent.

    research rl-train configs/rl/cart_pole_actor_critic.yaml [key=value ...] [--overwrite]

The config names the environment, model, optimizer, and algorithm; each is looked up in its
registry. The run directory receives `config.yaml`, `metrics.json` (one row per episode),
`checkpoint.pt`, and `train.log`.
"""

import argparse
import logging
from pathlib import Path

from omegaconf import DictConfig

from research.config import load_config, save_config, to_dict
from research.envs import ENVS
from research.logs import setup_logging
from research.models import MODELS, OPTIMIZERS, save_checkpoint
from research.parallel import StopFlag
from research.rl import ALGORITHMS
from research.runs import prepare_run_dir, seed_everything, write_json

log = logging.getLogger(__name__)


def run(config: DictConfig, *, overwrite: bool = False) -> list[dict]:
    cfg = to_dict(config)
    output = prepare_run_dir(cfg["output_dir"], overwrite=overwrite)
    setup_logging(output / "train.log", **cfg.get("logging", {}))
    save_config(config, output / "config.yaml")
    seed_everything(cfg["seed"])

    # --- Environment: every key except `name` is passed to the env's make_env ------------
    spec = ENVS.get(cfg["env"]["name"])
    env_options = {k: v for k, v in cfg["env"].items() if k != "name"}
    env = spec.make_env(seed=cfg["seed"], **env_options)

    # --- Model and optimizer, sized from a sample observation --------------------------
    shape = list(env.reset().shape)
    model_spec = {**cfg["model"], "shape": shape, "num_actions": spec.num_actions}
    model = MODELS.build(model_spec).to(cfg["device"])
    optimizer = OPTIMIZERS.build(cfg["optimizer"], model.parameters())

    # --- Train; Ctrl-C stops after the current episode and still saves ------------------
    stop = StopFlag()
    with stop.on_interrupt():
        metrics = ALGORITHMS.build(cfg["algorithm"], env, model, optimizer, stop=stop.is_set)

    write_json(output / "metrics.json", metrics)
    save_checkpoint(output / "checkpoint.pt", model, model_spec, env=spec.name, shape=shape)
    log.info("Completed %d episodes; results in %s", len(metrics), output)
    return metrics


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="research rl-train", description=__doc__.split("\n")[0])
    parser.add_argument("config", type=Path, help="YAML config file")
    parser.add_argument("overrides", nargs="*", help="key.path=value config overrides")
    parser.add_argument(
        "--overwrite", action="store_true", help="replace an existing run directory"
    )
    args = parser.parse_args(argv)
    run(load_config(args.config, args.overrides), overwrite=args.overwrite)


if __name__ == "__main__":
    main()
