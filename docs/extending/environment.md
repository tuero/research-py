# Add an environment

An environment is a package under `src/research/envs/` holding its rules and a few thin
adapters, registered as an `EnvSpec`. This page builds a complete small one, **Corridor**: a
row of cells where the agent must walk to the last one.

```text
src/research/envs/corridor/
  __init__.py     registers the EnvSpec
  game.py         the rules
  adapters.py     search problem, encoder, RL episode, viewer session
```

## 1. Rules: `game.py`

Pure Python, with no knowledge of search, RL, or models. Make states immutable and hashable;
here a state is just the agent's position.

```python title="src/research/envs/corridor/game.py"
"""Corridor: walk along a row of cells to reach the last one. Pure Python.

A record is `length|start`, for example `6|0`.
"""

from dataclasses import dataclass
from enum import IntEnum

EXAMPLE_BOARD = "6|0"


class Action(IntEnum):
    LEFT = 0
    RIGHT = 1


@dataclass(frozen=True, slots=True)
class Level:
    length: int

    def next_state(self, position: int, action: Action) -> int:
        step = 1 if action is Action.RIGHT else -1
        return min(max(position + step, 0), self.length - 1)  # Walls at both ends

    def is_solved(self, position: int) -> bool:
        return position == self.length - 1


def parse_level(record: str) -> tuple[Level, int]:
    length, start = map(int, record.split("|"))
    if not 0 <= start < length:
        raise ValueError("start must be inside the corridor")
    return Level(length), start
```

The integer values of `Action` matter: they index the policy head's outputs.

## 2. Adapters: `adapters.py`

Each consumer gets its own small wrapper over the rules.

```python title="src/research/envs/corridor/adapters.py"
"""Corridor as seen by search, RL, models, and the viewer."""

from dataclasses import dataclass
from functools import partial

import numpy as np

from research.rl.env import Episode
from research.viz.session import Command, Session

from .game import EXAMPLE_BOARD, Action, Level, parse_level

# --- Search -------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Problem:
    level: Level
    initial_state: int

    def is_goal(self, state: int) -> bool:
        return self.level.is_solved(state)

    def actions(self, state: int) -> tuple[Action, ...]:
        return tuple(Action)

    def next_state(self, state: int, action: Action) -> int:
        return self.level.next_state(state, action)

    def step_cost(self, state: int, action: Action) -> float:
        return 1.0


# --- Observations -------------------------------------------------------------------------


def encode(level: Level, state: int) -> np.ndarray:
    """Two planes over a 1 x length grid: where the agent is, and where the goal is."""
    planes = np.zeros((2, 1, level.length), dtype=np.float32)
    planes[0, 0, state] = 1
    planes[1, 0, level.length - 1] = 1
    return planes


# --- Reinforcement learning ---------------------------------------------------------------


def make_env(*, board: str = EXAMPLE_BOARD, max_steps: int = 50, seed: int | None = None):
    level, start = parse_level(board)
    return Episode(
        sample=lambda rng: start,
        advance=lambda state, action: (level.next_state(state, action), -1.0),
        terminal=level.is_solved,
        encode=partial(encode, level),
        max_steps=max_steps,
        seed=seed,
    )


# --- Viewer -------------------------------------------------------------------------------


def render(level: Level, state: int) -> np.ndarray:
    """A strip of 32px cells: grey floor, green goal, blue agent."""
    cells = np.full((level.length, 3), 200, dtype=np.uint8)
    cells[level.length - 1] = (80, 170, 90)
    cells[state] = (45, 92, 129)
    return np.repeat(np.repeat(cells[None], 32, axis=0), 32, axis=1)


def make_session() -> Session:
    return Session(
        *parse_level(EXAMPLE_BOARD),
        commands={a.name.lower(): Command(a, a.name.title(), a.name.title()) for a in Action},
        advance=Level.next_state,
        render=render,
        status=lambda level, state: "Solved" if level.is_solved(state) else "Playing",
        parser=parse_level,  # Lets the viewer load pasted records and level files
        board=EXAMPLE_BOARD,
    )
```

What each part is for:

| Part | Used by | Contract |
|---|---|---|
| `Problem` | search algorithms | `initial_state`, `is_goal`, `actions`, `next_state`, `step_cost`. Structural: no base class to inherit |
| `encode(level, state)` | models | A float32 array, channels first. Every instance in one run must encode to the same shape |
| `make_env(**options, seed=)` | `rl-train` | Returns an `Episode`, built from four functions: sample a start, advance, test for terminal, encode. Options come from the config's `env` section |
| `make_session()` | the viewer | Returns a `Session` built from advance, render, and status functions. Passing `parser` and `board` lets the viewer load records |
| `render(level, state)` | the viewer | A height × width × 3 `uint8` array |

For a grid world with sprite art, `research.viz.tiles` does the drawing: `load_sprites` reads
a PNG strip of tiles and `draw_tiles(grid, sprites)` renders a grid of tile ids. See
`envs/sokoban/render.py`.

## 3. Register: `__init__.py`

```python title="src/research/envs/corridor/__init__.py"
"""Corridor: walk to the last cell."""

from research.envs.base import ENVS, EnvSpec

from .adapters import Problem, encode, make_env, make_session
from .game import EXAMPLE_BOARD, Action, parse_level

ENVS.add(
    "corridor",
    EnvSpec(
        name="corridor",
        title="Corridor",
        actions=Action,
        make_env=make_env,
        make_session=make_session,
        parse=parse_level,
        make_problem=Problem,
        encoders={"one_hot": encode},
        example=EXAMPLE_BOARD,
    ),
)
```

`parse`, `make_problem`, `encoders`, and `example` are what make an environment usable by the
bootstrap apps. An environment without a record format, like CartPole, leaves them out and
still works with `rl-train` and the viewer.

Then import the package so the registration runs:

```python title="src/research/envs/__init__.py"
from . import boulderdash, cart_pole, corridor, mountain_car, sokoban
```

## 4. Use it

```sh
uv run research list                          # corridor is now among the environments
uv run research view --env corridor
uv run research rl-train configs/rl/cart_pole_actor_critic.yaml env.name=corridor env.max_steps=30
```

For bootstrap training, the smoke config runs on the environment's `example` board:

```sh
uv run research bootstrap-train configs/bootstrap/smoke.yaml env.name=corridor
uv run research bootstrap-test runs/smoke
```

With a file of records, one per line, set `data.train` and `data.test` instead.

## 5. Test it

Rules are the part worth testing carefully, and they need nothing but the rules module:

```python title="tests/test_corridor.py"
from research.envs.corridor import Problem
from research.envs.corridor.game import Action, parse_level
from research.search import bfs


def test_walls_stop_the_agent():
    level, start = parse_level("3|0")
    assert level.next_state(start, Action.LEFT) == 0


def test_bfs_finds_the_shortest_walk():
    report = bfs.search(Problem(*parse_level("4|1")))
    assert [step.action for step in report.result.trajectory] == [Action.RIGHT] * 2
```

`tests/test_envs.py` has a check that runs over every registered environment: it resets and
steps the RL episode and, for searchable ones, solves the example board. It lists the expected
names, so add the new one there.
