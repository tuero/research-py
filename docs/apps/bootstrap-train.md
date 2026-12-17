# Bootstrap training

```sh
uv run research bootstrap-train CONFIG [key=value ...] [--overwrite]
```

Run from the project root, where relative paths such as `configs/` and `datasets/` resolve.
Without `uv run`, activate `.venv` first; see [Running the apps](index.md).

Trains a model that guides a search algorithm, using the search's own solutions as training
data. Each round searches the training problems in batches, learns from the solutions found
after every batch, and then searches the validation problems. The
[bootstrap loop](../reference/bootstrap.md) page describes the loop and its options.

```sh
uv run research bootstrap-train configs/bootstrap/sokoban_levin.yaml
uv run research bootstrap-train configs/bootstrap/sokoban_phs.yaml seed=1 output_dir=runs/phs-s1
```

## Provided configs

All are in `configs/bootstrap/` and inherit shared defaults from `base.yaml`.

| Config | Search | Model heads |
|---|---|---|
| `sokoban_levin.yaml` | Levin tree search | policy |
| `sokoban_phs.yaml` | PHS* | policy, value |
| `sokoban_astar.yaml` | weighted A* | value |
| `sokoban_siirlts.yaml` | SIIRLTS (needs the `clustering` extra) | policy, value |
| `smoke.yaml` | Levin, on the built-in example board | policy, value |

The defaults are sized for a CPU: 2000 training problems and a 32-channel, 4-block network.
The comment at the top of `base.yaml` gives the scale the C++ experiments used.

## What the config controls

| Section | Selects |
|---|---|
| `env` | the environment, its observation `encoder`, and optional `problem` options |
| `data` | the level files, how many problems to train and validate on, or a saved split |
| `search` | the search algorithm (`name`) and its options |
| `model`, `optimizer` | the network and how it is optimised |
| `learner` | epochs, batch size, and loss weights for each learning step |
| `logging` | how much detail the [console and log file](#seeing-each-search) show |
| `workers` | how many searches run at once, and on which [backend](../reference/parallel.md) |
| `bootstrap` | rounds, batch size, the expansion budget and how it grows, stopping rules |
| `test` | settings `bootstrap-test` will use later |

See [Configs and registries](../reference/configs.md) for the full annotated file.

The search algorithm and the model are checked against each other before anything runs. For
example, PHS* with a policy-only model is rejected with a message naming the missing head.

## Seeing each search

By default the log has a line per training batch, and one at the start and end of each validation.
Each begins with the round and phase, so the last line on the console shows where the run is:

```text
12:03:44.018 INFO    [main] Round 3/100 training, batch 12/63: solved 21/32, 40 optimizer steps, loss 1.2345
```

At `debug` level it also has one for every
search, written as the search finishes:

```sh
uv run research bootstrap-train configs/bootstrap/sokoban_levin.yaml logging.console=debug
```

```text
12:03:41.207 DEBUG   [search-3]   problem 1841: solved, cost 37, expanded 1204, generated 3377, budget 4000, 0.82s
12:03:41.350 DEBUG   [search-1]   problem 102: expansion_limit, expanded 4000, generated 11020, budget 4000, 2.51s
```

The problem number is the `instance_index` of the result file: the line of the data file, counting
from 0. `logging.console` and `logging.file` are separate, so the console can show every search
while `train.log` stays small. `logging.file=debug` adds roughly 120 bytes per search to the file.

## Output

The run directory (`output_dir`) receives:

| File | Contents |
|---|---|
| `config.yaml` | the fully resolved config; `bootstrap-test` reads it back |
| `split.json` | which dataset lines were used for training and for validation |
| `checkpoint.pt` | model weights plus the spec needed to rebuild the model |
| `train_result.json` | every search attempt and learning step, per round |
| `train.log` | the log, at the level set by `logging.file` |

`train_result.json` has this shape:

```text
stopped              true if the run ended on Ctrl-C or the time limit
totals               rounds, optimizer_steps, training_examples, expanded
rounds[]
  expansion_budget   node expansions allowed per search this round
  training           statistics, and one attempt per problem searched
  learning[]         one entry per model update
  validation         statistics, and one attempt per problem searched
wall_time_seconds
```

The checkpoint is written every `bootstrap.checkpoint_interval` optimizer steps, at the end of
the run, and also if the run fails or is interrupted, so the latest weights are kept.

To train on exactly the problems of an earlier run, set `data.split_file` to that run's
`split.json`.
