"""Sokoban as seen by search, RL, models, and the viewer."""

from dataclasses import dataclass
from functools import partial

import numpy as np
from numpy.typing import NDArray

from research.rl.env import Episode
from research.viz.session import Command, Session

from .game import ACTIONS, EXAMPLE_BOARD, Action, Level, State, Tile, parse_level

# --- Search -------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Problem:
    """Unit-cost search problem for one level.

    With `filter_blocked`, moves into walls or immovable boxes are not offered as actions. By
    default all four moves are legal and a blocked one is a self-loop, which searches discard;
    the difference matters to policy-guided search because it changes what the policy's
    probabilities are normalised over.
    """

    level: Level
    initial_state: State
    filter_blocked: bool = False

    def __post_init__(self) -> None:
        self.level.validate(self.initial_state)

    def is_goal(self, state: State) -> bool:
        return self.level.is_solved(state)

    def actions(self, state: State) -> tuple[Action, ...]:
        if not self.filter_blocked:
            return ACTIONS
        return tuple(a for a in ACTIONS if self.next_state(state, a) != state)

    def next_state(self, state: State, action: Action) -> State:
        return self.level.next_state(state, action)

    def step_cost(self, state: State, action: Action) -> float:
        return 1.0


# --- Observations -------------------------------------------------------------------------

_ONE_HOT = np.eye(len(Tile), dtype=np.float32)


def _mark(grid: NDArray, positions, value: int) -> None:
    if positions:
        rows, columns = zip(*positions, strict=True)
        grid[rows, columns] = value


def tiles(level: Level, state: State) -> NDArray[np.uint8]:
    """The board as a (rows, columns) grid of `Tile` ids; shared by encoders and the renderer."""
    level.validate(state)
    grid = np.full((level.rows, level.columns), Tile.EMPTY, dtype=np.uint8)
    _mark(grid, level.walls, Tile.WALL)
    _mark(grid, level.goals, Tile.GOAL)
    _mark(grid, state.boxes - level.goals, Tile.BOX)
    _mark(grid, state.boxes & level.goals, Tile.BOX_ON_GOAL)
    grid[state.player] = Tile.PLAYER_ON_GOAL if state.player in level.goals else Tile.PLAYER
    return grid


def encode(level: Level, state: State) -> NDArray[np.float32]:
    """One plane per `Tile`, exactly one of them set in every cell. Shape (7, rows, columns)."""
    return np.ascontiguousarray(_ONE_HOT[tiles(level, state)].transpose(2, 0, 1))


def encode_binary(level: Level, state: State) -> NDArray[np.float32]:
    """Four overlapping planes: wall, goal, box, player. Shape (4, rows, columns)."""
    grid = tiles(level, state)
    return np.stack(
        (
            grid == Tile.WALL,
            np.isin(grid, (Tile.GOAL, Tile.PLAYER_ON_GOAL, Tile.BOX_ON_GOAL)),
            np.isin(grid, (Tile.BOX, Tile.BOX_ON_GOAL)),
            np.isin(grid, (Tile.PLAYER, Tile.PLAYER_ON_GOAL)),
        ),
        dtype=np.float32,
    )


# --- Reinforcement learning ---------------------------------------------------------------


def make_env(
    *, board: str = EXAMPLE_BOARD, max_steps: int = 0, seed: int | None = None
) -> Episode[State, Action]:
    """An episode on one fixed board: -1 per step until solved. `seed` is unused (no randomness)."""
    level, initial_state = parse_level(board)
    if level.is_solved(initial_state):
        raise ValueError("Sokoban episode must start unsolved")
    return Episode(
        sample=lambda rng: initial_state,
        advance=lambda s, a: (level.next_state(s, a), -1.0),
        terminal=level.is_solved,
        encode=partial(encode, level),
        max_steps=max_steps,
        seed=seed,
    )


# --- Viewer -------------------------------------------------------------------------------


def make_session() -> Session[Level, State, Action]:
    from .render import render  # Deferred so search and RL never load sprite images

    return Session(
        *parse_level(EXAMPLE_BOARD),
        commands={a.name.lower(): Command(a, a.name.title(), a.name.title()) for a in Action},
        advance=Level.next_state,
        render=render,
        status=lambda level, state: "Solved" if level.is_solved(state) else "Playing",
        parser=parse_level,
        board=EXAMPLE_BOARD,
    )
