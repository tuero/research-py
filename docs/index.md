# research-py

A Python workspace for search, reinforcement learning, and model-training research. It is the
Python counterpart of `research-cpp`: the same environments and algorithms, arranged for quick
experiments.

Two ideas shape everything else:

- **Pieces are small and importable on their own.** A search algorithm is a function, an
  environment's rules are plain Python, and a model is an ordinary `nn.Module`.
- **Experiments choose their pieces by name.** A YAML config names the environment, search
  algorithm, model, optimizer, or RL algorithm, and a registry turns each name into the
  component at runtime.

```sh
uv sync --all-extras
uv run research bootstrap-train configs/bootstrap/smoke.yaml   # a seconds-long end-to-end run
uv run research bootstrap-test runs/smoke
```

## Where to go

| If you want to | Read |
|---|---|
| Install and run something | [Getting started](getting-started.md) |
| Use one of the commands | [Running the apps](apps/index.md) |
| Know what a config can say | [Configs and registries](reference/configs.md) |
| See what is implemented | [Search algorithms](reference/search-algorithms.md), [RL algorithms](reference/rl-algorithms.md), [Environments](reference/environments.md), [Models](reference/models.md) |
| Understand the training loop | [Bootstrap loop](reference/bootstrap.md), [Parallel search](reference/parallel.md) |
| Add your own piece | [Extending](extending/index.md) |
| Work on the repo itself | [Tests and checks](development/testing.md), [Building the docs](development/docs.md) |

## Repository layout

```text
configs/                 YAML experiment configs (bootstrap/, rl/)
datasets/sokoban/        train.txt (50k levels) and test.txt (1k), one level per line
docs/                    this site, as Markdown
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
    <name>/render.py       state -> RGB image
  search/                BFS, A*, Levin TS, PHS*, root-LTS, SIIRLTS over one Problem contract
  bootstrap/             the search -> learn -> validate loop, its workers and learner
  rl/                    reset/step episode contract; actor-critic
  models/                conv net, MLP, batched inference, minibatch training, checkpoints
  viz/                   sprite-sheet drawing and the headless interactive session
  apps/                  viewer, bootstrap_train, bootstrap_test, rl_train
tests/
```

Dependencies point one way. `envs/*/game.py` and `search/` know nothing about models or
configs; an environment's adapters join its rules to an algorithm family; `bootstrap/` and
`apps/` compose them.
