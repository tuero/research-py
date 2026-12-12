"""The `research` command: one front door for every app.

    research view              play an environment by hand
    research bootstrap-train   train a search-guidance model with the bootstrap loop
    research bootstrap-test    evaluate a trained model on held-out problems
    research rl-train          train an RL agent
    research list              show everything a config can refer to by name

To add an app, write `research/apps/<name>.py` with a `main(argv)` and list it in `COMMANDS`.
A workflow that does not fit this shape can simply be its own script.
"""

import sys
from importlib import import_module

# Command -> module under research.apps. Imported on demand so one app's dependencies or
# import time never affect another
COMMANDS = {
    "view": "viewer",
    "bootstrap-train": "bootstrap_train",
    "bootstrap-test": "bootstrap_test",
    "rl-train": "rl_train",
}


def list_registries() -> None:
    from research.envs import ENVS
    from research.models import MODELS, OPTIMIZERS
    from research.rl import ALGORITHMS
    from research.search import SEARCHERS

    for registry in (ENVS, SEARCHERS, MODELS, OPTIMIZERS, ALGORITHMS):
        print(f"{registry.kind}s: {', '.join(registry.names())}")


def main() -> None:
    arguments = sys.argv[1:]
    if not arguments or arguments[0] in {"-h", "--help"}:
        print(__doc__.strip())
    elif arguments[0] == "list":
        list_registries()
    elif arguments[0] in COMMANDS:
        import_module(f"research.apps.{COMMANDS[arguments[0]]}").main(arguments[1:])
    else:
        sys.exit(f"unknown command {arguments[0]!r}; choose from: {', '.join(COMMANDS)}, list")


if __name__ == "__main__":
    main()
