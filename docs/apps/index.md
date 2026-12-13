# Running the apps

Everything runs through one command, `research`, with a subcommand per workflow. What a run
does comes from a YAML config, so there is one entry point per *kind* of work, not one per
algorithm and environment pair.

| Command | What it does |
|---|---|
| [`research view`](viewer.md) | Play any environment by hand; step through a level file |
| [`research bootstrap-train CONFIG`](bootstrap-train.md) | Train a search-guidance model with the bootstrap loop |
| [`research bootstrap-test RUN_DIR`](bootstrap-test.md) | Evaluate a trained model on held-out problems |
| [`research rl-train CONFIG`](rl-train.md) | Train an RL agent |
| `research list` | Print every registered name a config can use |

`research` is a console script that `uv sync` installs into `.venv/bin` (declared under
`[project.scripts]` in `pyproject.toml`), so it is not on your shell's `PATH` by itself.
Run it with `uv run research ...`, or activate the environment once with
`source .venv/bin/activate` and drop the `uv run`. Run from the project root: the paths in
the examples (`configs/`, `datasets/`, `runs/`) are relative to it.

## Shared conventions

**Overrides.** The commands that read a config accept `key.path=value` arguments after it.
They are merged over the file, so a sweep needs no new files:

```sh
uv run research bootstrap-train configs/bootstrap/sokoban_levin.yaml seed=3 workers.count=16 \
    bootstrap.initial_budget=4000 output_dir=runs/levin-s3
```

**Run directories.** Each training run writes into its config's `output_dir`, including the
fully resolved config, so a run can be reproduced from its directory alone. A non-empty
directory is refused unless `--overwrite` is given.

**Stopping.** The first Ctrl-C asks the run to stop: searches in progress are cancelled, and
the checkpoint and results are written as usual. A second Ctrl-C aborts.

Each command also has `--help`.
