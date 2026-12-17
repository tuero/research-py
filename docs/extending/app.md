# Add an app

An app is a module in `src/research/apps/` with a `main(argv)` function, listed in the
`research` command's table.

## 1. Write the module

The existing apps share a shape worth copying: a `run(config)` function that does the work and
can be called from tests or notebooks, and a thin `main` that parses the command line.

```python title="src/research/apps/my_app.py"
"""One line saying what this does; it becomes the --help description."""

import argparse
from pathlib import Path

from omegaconf import DictConfig

from research.config import load_config, save_config, to_dict
from research.logs import setup_logging
from research.runs import prepare_run_dir, seed_everything


def run(config: DictConfig, *, overwrite: bool = False) -> None:
    cfg = to_dict(config)
    output = prepare_run_dir(cfg["output_dir"], overwrite=overwrite)
    setup_logging(output / "run.log", **cfg.get("logging", {}))
    save_config(config, output / "config.yaml")
    seed_everything(cfg["seed"])
    ...  # Look components up in their registries and compose them


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="research my-app", description=__doc__.split("\n")[0])
    parser.add_argument("config", type=Path, help="YAML config file")
    parser.add_argument("overrides", nargs="*", help="key.path=value config overrides")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    run(load_config(args.config, args.overrides), overwrite=args.overwrite)
```

## 2. List it

```python title="src/research/cli.py"
COMMANDS = {
    "view": "viewer",
    "bootstrap-train": "bootstrap_train",
    "bootstrap-test": "bootstrap_test",
    "rl-train": "rl_train",
    "my-app": "my_app",
}
```

Apps are imported only when their command is used, so one app's dependencies or import time
never affect another.

## Helpers the apps share

| Helper | What it does |
|---|---|
| `research.config.load_config` | Load YAML with `base:` inheritance and `key=value` overrides |
| `research.runs.prepare_run_dir` | Create the output directory; refuse a non-empty one without `overwrite` |
| `research.logs.setup_logging` | Log to the console and to a file in the run directory, each at its own level |
| `research.logs.LogRelay` | Let processes the app starts itself log through the main process |
| `research.runs.seed_everything` | Seed Python, NumPy, and Torch |
| `research.runs.write_json` | Write a JSON file atomically |
| `research.parallel.StopFlag` | Turn Ctrl-C into a graceful stop request |
| `research.parallel.WorkerPool` | Run independent jobs on threads or processes |

## Logging from several processes

Code in any process logs with `logging.getLogger(__name__)`. Only the main process writes, so
lines never mix, and each line shows its source. `WorkerPool` sets this up for its workers; its
`name` argument labels their lines. A process the app starts itself, such as a learner running
beside the searches, needs two steps:

```python
def learner(child_logging, steps):
    child_logging.install("learner")  # First thing in the child process
    log.info("training for %d steps", steps)


with LogRelay() as relay:  # After setup_logging
    process = multiprocessing.get_context("spawn").Process(target=learner, args=(relay.child, 100))
    process.start()
    process.join()  # Before the relay closes, so no line is lost
```

Send numbers that need combining, such as throughput over all workers, to the main process as
data and log the total there.

## When not to add an app

The `research` command is a convenience for workflows that recur. A one-off analysis, a plot,
or an experiment with an unusual shape is better as a plain script that imports the library,
like those in `examples/`.
