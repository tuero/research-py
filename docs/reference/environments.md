# Environments

| Name | What it is | Bootstrap search | RL | Drawn with |
|---|---|---|---|---|
| `sokoban` | Push every box onto a goal | yes | yes | sprites |
| `boulderdash` | Collect enough diamonds, then reach the exit | yes | yes | sprites |
| `cart_pole` | Keep a pole upright on a moving cart | from Python | yes | shapes |
| `mountain_car` | Drive an underpowered car up a hill | from Python | yes | shapes |

"From Python" means the environment has a search problem class you can call a search function
on, but no text record format, so the bootstrap apps cannot load instances of it from a file.

Each environment is a package under `src/research/envs/` with the same three files:

| File | Holds |
|---|---|
| `game.py` | The rules only: states, transitions, parsing. Pure Python with no dependencies |
| `adapters.py` | The rules as each consumer sees them: a search problem, an RL episode, observation encoders, a viewer session |
| `render.py` | State to RGB image |

Search and RL get separate adapters over the same rules, because they disagree about what a
state is, what a step costs or rewards, and when things end.

## Sokoban

![Sokoban](../assets/sokoban.png){ width="320" }

**Actions:** `UP`, `RIGHT`, `DOWN`, `LEFT`.

**Record format:** `rows|columns|cell|cell|...` in row-major order, with cell ids 0 player,
1 wall, 2 box, 3 goal, 4 floor. This is the format of the C++ datasets;
`datasets/sokoban/train.txt` holds 50,000 levels and `test.txt` 1,000, one per line.

**Search problem:** unit cost per move. By default all four moves are always legal and a
blocked move is a self-loop, which searches discard. With `env.problem: {filter_blocked: true}`
blocked moves are not offered at all, which changes what a policy's probabilities are
normalised over.

**Encoders:**

| Name | Shape | Planes |
|---|---|---|
| `one_hot` | (7, rows, columns) | player, wall, box, goal, floor, player on goal, box on goal; exactly one set per cell |
| `binary` | (4, rows, columns) | wall, goal, box, player; overlapping |

**RL episode:** one fixed board, −1 per step until solved. Options: `board` (a record;
default the built-in example) and `max_steps` (0 means no limit).

## Boulder Dash

![Boulder Dash](../assets/boulderdash.png){ width="320" }

A faithful port of the C++ tick: one step moves the agent and then updates every other cell
once, so falling stones, creatures, explosions, magic walls, and blobs all advance together.

**Actions:** `UP`, `RIGHT`, `DOWN`, `LEFT`.

**Record format:** `rows|columns|diamonds_required|cell|cell|...` with the `Cell` ids defined in
`boulderdash/game.py`.

**Search problem:** unit cost per move; the goal is the agent standing in the exit. A dead
agent is a dead end. The search state is the full hidden simulation state.

**Encoder:** `one_hot`, shape (34, rows, columns), one plane per *visible* cell kind. This is
deliberately less than the search state: two states that differ only in hidden motion flags or
counters encode identically.

**RL episode:** one fixed board, −1 per step by default. Options from a config: `board` and
`max_steps`. From Python, `make_env` also takes `parameters` (rule variants) and a `reward`
function over the step's events, such as `Event.COLLECTED_DIAMOND` or `Event.AGENT_DIED`.

## CartPole

![CartPole](../assets/cart_pole.png){ width="320" }

**Actions:** `LEFT`, `RIGHT`.

**Observation:** position, velocity, angle, angular velocity.

**RL episode:** +1 per step while the pole stays up, starting from a small random perturbation.
Option: `max_steps` (default 500).

**Search problem (Python only):** `cart_pole.SurvivalProblem(model, initial_state, horizon)`
asks for a sequence of pushes that keeps the pole up for `horizon` steps.

## Mountain Car

![Mountain Car](../assets/mountain_car.png){ width="320" }

**Actions:** `LEFT`, `COAST`, `RIGHT`.

**Observation:** position, velocity.

**RL episode:** −1 per step until the goal, starting at rest at a random position in the
valley. Options: `max_steps` (default 200), `initial_min_position`, `initial_max_position`.

**Search problem (Python only):** `mountain_car.adapters.Problem(model, initial_state)`.

## Sprites

The grid worlds are drawn from a sprite sheet stored next to each `render.py`: one PNG strip of
32-pixel tiles, where tile `i` is the picture for cell id `i`. The art is the Rocks'n'Diamonds
tile set used by the C++ renderers and is licensed under the GPLv2; see `SPRITES_COPYING` in
those folders.

The sheets were converted from the C++ repo's packed tile headers and can be regenerated:

```sh
uv run python tools/import_sprites.py ../research-cpp
```

To add an environment, see [Add an environment](../extending/environment.md).
