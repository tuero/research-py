# research-py

A Python workspace for search, reinforcement learning, and model-training research. It is the
Python counterpart of `research-cpp`: the same environments and algorithms, arranged for quick
experiments. Pieces are small and importable on their own, and anything an experiment selects
(environment, search algorithm, model, optimizer, RL algorithm) is chosen **by name in a YAML
config**.

Full documentation is in `docs/` and is published as a site (see [Documentation](#documentation)).

## Quick start

```sh
uv sync --all-extras          # --all-extras adds graph clustering, needed only by SIIRLTS
uv run research list          # everything a config can refer to by name
```

| Command | What it does |
|---|---|
| `research view [--env NAME] [--levels FILE]` | Play any environment by hand; step through a level file |
| `research bootstrap-train CONFIG [key=value ...]` | Train a search-guidance model with the bootstrap loop |
| `research bootstrap-test RUN_DIR [key=value ...]` | Evaluate a trained model on held-out problems |
| `research rl-train CONFIG [key=value ...]` | Train an RL agent |

A seconds-long end-to-end run on a built-in board, then on real Sokoban levels:

```sh
uv run research bootstrap-train configs/bootstrap/smoke.yaml
uv run research bootstrap-test runs/smoke

uv run research bootstrap-train configs/bootstrap/sokoban_levin.yaml seed=1 output_dir=runs/levin-s1
uv run research bootstrap-test runs/levin-s1
uv run research rl-train configs/rl/cart_pole_actor_critic.yaml
uv run research view --env sokoban --levels datasets/sokoban/test.txt
```

Runs refuse to reuse a non-empty output directory unless given `--overwrite`. Ctrl-C stops a
run gracefully (searches are cancelled, the checkpoint and results are still written); a second
Ctrl-C aborts.

## Layout

```text
configs/                 YAML experiment configs (bootstrap/, rl/)
datasets/sokoban/        train.txt (50k levels) and test.txt (1k), one level per line
docs/                    documentation site sources (Markdown); zensical.toml configures it
examples/                short scripts that use the library directly, without configs
tools/import_sprites.py  regenerates the sprite sheets from the C++ repo's tile headers
src/research/
  registry.py            Registry: name -> component, used by every "by name" lookup
  config.py              YAML loading: `base:` inheritance and key=value overrides
  parallel.py            WorkerPool (serial / thread / process) and StopFlag
  logs.py                console and file logging, from any process
  runs.py                run directories, seeding, JSON
  cli.py                 the `research` command; dispatches to apps/
  envs/                  one package per environment
    <name>/game.py         rules only: states, transitions, parsing (pure Python)
    <name>/adapters.py     search problem, RL episode, observation encoders, viewer session
    <name>/render.py       state -> RGB image (sprite sheets for the grid worlds)
  search/                BFS, A*, Levin TS, PHS*, root-LTS, SIIRLTS over one Problem contract
  bootstrap/             the search -> learn -> validate loop, its workers and learner
  rl/                    reset/step episode contract; actor-critic
  models/                conv net, MLP, batched inference, minibatch training, checkpoints
  viz/                   sprite-sheet drawing and the headless interactive session
  apps/                  viewer, bootstrap_train, bootstrap_test, rl_train
tests/
```

Dependencies point one way: `envs/*/game.py` and `search/` know nothing about models or
configs; adapters join rules to an algorithm family; `bootstrap/` and `apps/` compose them.

## Configs and registries

A config section names a registered component and gives its options:

```yaml
base: base.yaml               # start from another file; this one only states what differs
search:
  name: levin                 # looked up in research.search.SEARCHERS
  evaluation_batch_size: 32   # remaining keys are keyword arguments of levin.search
model:
  name: conv_net              # looked up in research.models.MODELS
  heads: [policy]
workers: {count: 8, backend: process}
```

Registering a component is one decorator, after which every config can use it:

```python
from research.search.base import searcher


@searcher("my_search", guidance="policy", heads=("policy",))
def search(problem, policy, *, max_expansions=1000, control=Control(), my_option=1.0): ...
```

| Registry | Where | Add a new entry by |
|---|---|---|
| `ENVS` | `research.envs` | adding `envs/<name>/` and an `EnvSpec`; import it in `envs/__init__.py` |
| `SEARCHERS` | `research.search` | `@searcher(...)` on a function; import the module in `search/__init__.py` |
| `MODELS`, `OPTIMIZERS` | `research.models` | `@MODELS.register("name")` on an `nn.Module` |
| `ALGORITHMS` | `research.rl` | `@ALGORITHMS.register("name")` on a `train(env, model, optimizer, ...)` function |

Models share one contract, `model(x) -> (policy_logits | None, value | None)`, so the same
network classes serve search guidance and RL. Search algorithms declare which heads they need,
and a mismatch with the configured model is reported before anything runs.

Nothing requires a config: every component is an ordinary function or class
(`levin.search(problem, policy)`, `WorkerPool(...)`, `fit_minibatches(...)`); see `examples/`.

## Bootstrap training and parallel search

Each round shuffles the training problems into batches. A batch is **searched concurrently
with fixed weights**, the model then learns from the solutions found, and after all batches
the validation problems are searched with the updated model. The expansion budget follows the
configured policy (`fixed`, `multiply_each_round`, `multiply_when_training_stalls`,
`adaptive_solved_progress`), and training ends when a round solves `validation_solved_ratio`
of validation, plus any `extra_rounds_after_validation`.

`workers.backend` chooses how a batch's searches run:

| Backend | How | Use when |
|---|---|---|
| `serial` | one after another | debugging; the reference behaviour |
| `thread` | threads sharing the training model | rarely: the Python search code takes turns under the GIL |
| `process` | one spawned process per worker, sharing one set of weights | training runs, on CPU or GPU: real parallelism for the Python search code |

Inference runs on the config's `device`. With `process` on a GPU, workers use the trained
model's own GPU memory; on the CPU they read a copy held in **shared memory**, which the main
process updates after each learning step. Either way nothing is sent per job except the problem
index and budget. On the same device, all three backends run the same searches for the same seed.
See `docs/reference/parallel.md` for measurements and choosing a worker count.

A training run writes `config.yaml` (fully resolved), `split.json`, `checkpoint.pt`,
`train_result.json`, and `train.log`. `bootstrap-test` needs only that directory: it rebuilds
the model from the checkpoint and reads the search settings from `config.yaml`, with
`key=value` overrides for anything to vary at test time.

## Environments

| Name | Search problem | RL episode | Rendering |
|---|---|---|---|
| `sokoban` | yes, from level records | yes | sprites |
| `boulderdash` | yes, from level records | yes, event-based rewards | sprites |
| `cart_pole` | survival for N steps | yes | shapes |
| `mountain_car` | reach the goal | yes | shapes |

Search and RL get separate adapters over the same rules, because they differ on what a state
is, what a step costs, and when things end. Boulder Dash is the clearest case: the search state
is the full hidden simulation state, while observations show only what is visible.

The grid-world sprites are the Rocks'n'Diamonds tiles used by the C++ renderers, stored as one
PNG strip per environment next to its `render.py`. They are GPLv2; see `SPRITES_COPYING` in
each of those folders.

## Tests

```sh
tools/check.sh           # before pushing: format, lint, ty, tests, docs build; one summary
uv run pytest            # about 30 seconds
uv run pytest -m gui     # also opens the viewer window; needs a display
uv run ruff check && uv run ruff format --check
uv run ty check          # type checking
uv run pre-commit install   # once per clone: run format, lint and ty on every commit
```

The same checks run in Claude Code's hooks (`.claude/settings.json`): format, lint and ty after
it edits Python, and before it finishes a turn, the tests and docs build if the changes affect them.
`CLAUDE.md` tells it to keep tests and docs up to date with each change. CI
(`.github/workflows/checks.yml`) runs them on every push and pull request.

The suite covers the environment rules, each search algorithm, the bootstrap loop's ordering,
budget schedules, stopping and checkpoint cadence (with fake searches), the worker pool on all
backends including shared-memory weight updates and cancellation, and end-to-end train/test runs
of every search algorithm on both puzzle environments.

## Documentation

`docs/` holds the documentation as Markdown: how to run each app, the supported algorithms and
environments, and how to add new ones. [Zensical](https://zensical.org/) builds it into a
static site, configured by `zensical.toml`.

```sh
uv run --only-group docs zensical serve                    # preview at http://localhost:8000
uv run --only-group docs zensical build --clean --strict   # write the site to site/
```

`.github/workflows/docs.yml` builds and publishes the site to GitHub Pages on every push to
`master`; `docs/development/docs.md` covers the one-time setup.

## Differences from research-cpp

- Process-based parallelism with a shared-memory model replaces the C++ thread pool and
  per-model mutex.
- One config-driven entry point per workflow replaces one executable per
  algorithm/environment pair.
- Result JSON carries the same information per attempt and per phase, but is not
  field-for-field identical, so `tools/bootstrap_json_to_csv.py` from the C++ repo was not
  ported. LibTorch checkpoints are not loadable here.
- The default configs are sized for a CPU; `configs/bootstrap/base.yaml` notes the C++ scale.
- As in the C++ repo, there is no multi-agent or game-search code yet. A new algorithm family
  would get its own package beside `search/` and `rl/`, with its own environment adapter.
