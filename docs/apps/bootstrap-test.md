# Bootstrap testing

```sh
uv run research bootstrap-test RUN_DIR [key=value ...] [--name NAME] [--checkpoint FILE] [--overwrite]
```

Run from the project root, where relative paths such as `configs/` and `datasets/` resolve.
Without `uv run`, activate `.venv` first; see [Running the apps](index.md).

Evaluates a model trained by [`bootstrap-train`](bootstrap-train.md) on held-out problems. It
needs only the run directory: the model is rebuilt from `checkpoint.pt`, and the environment,
search algorithm, and test settings come from the run's `config.yaml`.

```sh
uv run research bootstrap-test runs/sokoban-levin
```

| Option | Meaning |
|---|---|
| `key=value` | Override the run's config for this evaluation only |
| `--name NAME` | Label the output files, so several evaluations can share a run directory |
| `--checkpoint FILE` | Test these weights instead of `RUN_DIR/checkpoint.pt` |
| `--overwrite` | Replace an existing result file |

## How problems are tested

Every problem in `data.test` is searched with `test.initial_budget` expansions. Problems left
unsolved are retried with the budget multiplied by `test.budget_multiplier`, for up to
`test.max_rounds` rounds or until `test.maximum_budget`. The model is never updated.

```yaml
test:
  max_rounds: 5
  initial_budget: 1000
  maximum_budget: 1000000
  budget_multiplier: 10
  time_limit_seconds: 0   # 0 = no limit
```

Searches run in parallel exactly as in training, using the config's `workers` section.

Add `logging.console=debug` to see [each search](bootstrap-train.md#seeing-each-search) as it
finishes, or `logging.file=debug` to keep those lines in the log file.

## Varying things at test time

Only what differs from training needs to be said:

```sh
# Another level file, kept apart from the default evaluation
uv run research bootstrap-test runs/sokoban-levin data.test=path/to/other_levels.txt --name other

# The same model with a pure policy (no uniform mixing) and a larger starting budget
uv run research bootstrap-test runs/sokoban-levin search.policy_mix_epsilon=0 \
    test.initial_budget=4000 --name eps0
```

The checkpoint records the environment, encoder, and observation shape it was trained for. A
mismatch, such as test boards of a different size, is reported before any search runs.

## Output

Written into the run directory as `test_result.json` and `test.log`, or
`test-NAME_result.json` and `test-NAME.log` with `--name`.

```text
stopped                 true if the evaluation ended on Ctrl-C or the time limit
totals                  instances, solved, expanded, solved_expanded
rounds[]
  expansion_budget
  statistics            searches, solved, expanded, generated, search_seconds
  attempts[]            one per problem searched this round
outstanding_instances   problems never solved
wall_time_seconds
```

An existing result file is not overwritten: pass `--overwrite`, or choose another `--name`.
