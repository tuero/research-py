"""Boulder Dash as seen by search, RL, models, and the viewer."""

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

import numpy as np
from numpy.typing import NDArray

from research.rl.env import Episode
from research.viz.session import Command, Session

from .game import (
    EXAMPLE_BOARD,
    VISIBLE,
    Action,
    Event,
    Level,
    Parameters,
    State,
    Visible,
    parse_level,
    tick,
)

ACTIONS = tuple(Action)

# --- Search -------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Problem:
    """Unit-cost search problem: reach the exit. A dead agent is a dead end with no actions."""

    level: Level
    initial_state: State
    parameters: Parameters = Parameters()

    def __post_init__(self) -> None:
        if self.level != self.initial_state.level:
            raise ValueError("Boulder Dash state does not belong to this level")

    def is_goal(self, state: State) -> bool:
        return state.agent_in_exit

    def actions(self, state: State) -> tuple[Action, ...]:
        return () if state.terminal else ACTIONS

    def next_state(self, state: State, action: Action) -> State:
        return tick(self.level, state, action, self.parameters)[0]

    def step_cost(self, state: State, action: Action) -> float:
        return 1.0


# --- Observations -------------------------------------------------------------------------

_VISIBLE = np.array(VISIBLE, dtype=np.uint8)  # Hidden Cell id -> Visible id
_ONE_HOT = np.eye(len(Visible), dtype=np.float32)


def tiles(level: Level, state: State) -> NDArray[np.uint8]:
    """The board as a (rows, columns) grid of `Visible` ids; shared by encoder and renderer."""
    if level != state.level:
        raise ValueError("Boulder Dash state does not belong to this level")
    return _VISIBLE[np.frombuffer(state.grid, dtype=np.uint8)].reshape(level.rows, level.columns)


def encode(level: Level, state: State) -> NDArray[np.float32]:
    """One plane per `Visible` cell kind. Shape (34, rows, columns).

    This is deliberately less than the search state: two states that differ only in hidden
    motion flags or counters encode identically.
    """
    return np.ascontiguousarray(_ONE_HOT[tiles(level, state)].transpose(2, 0, 1))


# --- Reinforcement learning ---------------------------------------------------------------


def make_env(
    *,
    board: str = EXAMPLE_BOARD,
    max_steps: int = 0,
    seed: int | None = None,
    parameters: Parameters = Parameters(),
    reward: Callable[[State, Action, State, Event], float] | None = None,
) -> Episode[State, Action]:
    """An episode on one fixed board. The default reward is -1 per step; pass `reward` to shape
    it from the tick's events (diamond collected, agent died, ...)."""
    level, initial_state = parse_level(board)
    if initial_state.terminal:
        raise ValueError("Boulder Dash episode must start nonterminal")

    def advance(state: State, action: Action) -> tuple[State, float]:
        successor, events = tick(level, state, action, parameters)
        return successor, reward(state, action, successor, events) if reward is not None else -1.0

    return Episode(
        sample=lambda rng: initial_state,
        advance=advance,
        terminal=lambda s: s.terminal,
        encode=partial(encode, level),
        max_steps=max_steps,
        seed=seed,
    )


# --- Viewer -------------------------------------------------------------------------------


def _status(level: Level, state: State) -> str:
    if state.agent_in_exit:
        return "Solved"
    if not state.agent_alive:
        return "Dead"
    return f"Diamonds: {state.diamonds_collected}/{level.diamonds_required}"


def make_session() -> Session[Level, State, Action]:
    from .render import render  # Deferred so search and RL never load sprite images

    return Session(
        *parse_level(EXAMPLE_BOARD),
        commands={a.name.lower(): Command(a, a.name.title(), a.name.title()) for a in Action},
        advance=lambda level, state, action: tick(level, state, action)[0],
        render=render,
        status=_status,
        parser=parse_level,
        board=EXAMPLE_BOARD,
    )
