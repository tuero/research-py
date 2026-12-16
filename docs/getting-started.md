# Getting started

## Install

The project uses [uv](https://docs.astral.sh/uv/) and Python 3.12 or 3.13.

```sh
uv sync --all-extras
```

`--all-extras` adds the graph-clustering libraries (`igraph`, `leidenalg`) that only the
SIIRLTS search needs. Plain `uv sync` is enough for everything else.

uv builds `.venv` on its own download of Python, never a system Python, even one of the right
version (`python-preference = "only-managed"` in `pyproject.toml`). Its builds are the same on
every platform and include Tk, which the [viewer](apps/viewer.md) needs. The first `uv sync`
downloads it once.

!!! note "Torch build"
    `uv sync` picks the build for the platform (see `[tool.uv.sources]` in `pyproject.toml`):

    - **Linux and Windows:** the CUDA 13.2 build, a download of several GB on Linux. It needs an
      NVIDIA driver that supports CUDA 13.2, but no separate CUDA install. Without a GPU it
      still installs and runs on the CPU.
    - **macOS:** the standard build, which has no CUDA. It needs Apple silicon and macOS 14 or
      later.

    Configs train on the CPU unless they say otherwise. To use the GPU, set `device: cuda:0` in
    the config or on the command line; on a machine without CUDA, override such a config with
    `device=cpu`. To check that Torch sees the GPU:

    ```sh
    uv run python -c "import torch; print(torch.cuda.is_available())"
    ```

## See what is available

```sh
uv run research          # the commands
uv run research list     # every name a config can refer to
```

```text
environments: boulderdash, cart_pole, mountain_car, sokoban
search algorithms: astar, bfs, levin, phs, rlts, siirlts
models: conv_net, mlp
optimizers: adam, adamw, sgd
RL algorithms: actor_critic
```

## A first run

The smoke config trains on a tiny built-in board for two rounds. It checks that the pieces are
wired together (search, learn, checkpoint, test); it does not show learning.

```sh
uv run research bootstrap-train configs/bootstrap/smoke.yaml
uv run research bootstrap-test runs/smoke
```

Any config value can be changed from the command line with `key=value`:

```sh
uv run research bootstrap-train configs/bootstrap/smoke.yaml \
    env.name=boulderdash workers.backend=process output_dir=runs/smoke-bd
```

## Real experiments

```sh
# Levin tree search on Sokoban, guided by a policy network
uv run research bootstrap-train configs/bootstrap/sokoban_levin.yaml seed=1 output_dir=runs/levin-s1
uv run research bootstrap-test runs/levin-s1

# Actor-critic on CartPole
uv run research rl-train configs/rl/cart_pole_actor_critic.yaml

# Play Sokoban by hand, stepping through the test levels
uv run research view --env sokoban --levels datasets/sokoban/test.txt
```

Two behaviours are shared by the training commands:

- **Run directories are never silently reused.** A command refuses a non-empty output
  directory unless given `--overwrite`.
- **Ctrl-C stops gracefully.** Running searches are cancelled, and the checkpoint and results
  are still written. A second Ctrl-C aborts immediately.

## Without configs

Nothing requires a config or the `research` command. Every component is an ordinary function
or class, and `examples/` holds short scripts that use them directly:

```python
from research.envs.sokoban import EXAMPLE_BOARD, Problem, parse_level
from research.search.bfs import search

problem = Problem(*parse_level(EXAMPLE_BOARD))
report = search(problem, max_expansions=100)
print(report.termination, [step.action.name for step in report.result.trajectory])
```

| Example | Shows |
|---|---|
| `examples/sokoban_bfs.py` | calling a search function on a built-in board |
| `examples/sokoban_guided.py` | a handwritten policy guiding Levin tree search |
| `examples/weighted_graph.py` | searching a problem that is not one of the environments |
| `examples/cart_pole_episode.py` | the RL `reset` / `step` contract |
| `examples/parallel_search.py` | `WorkerPool` searching many levels at once |

Run one with `uv run python examples/sokoban_bfs.py`.
