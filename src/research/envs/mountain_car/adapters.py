"""Mountain Car as seen by search, RL, models, and the viewer."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from research.rl.env import Episode
from research.viz.session import Command, Session

from .game import Action, Model, State

ACTIONS = tuple(Action)

# --- Search -------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Problem:
    """Unit-cost search problem: reach the goal position from `initial_state`."""

    model: Model
    initial_state: State

    def __post_init__(self) -> None:
        self.model.validate(self.initial_state)

    def is_goal(self, state: State) -> bool:
        return self.model.is_goal(state)

    def actions(self, state: State) -> tuple[Action, ...]:
        return ACTIONS

    def next_state(self, state: State, action: Action) -> State:
        return self.model.next_state(state, action)

    def step_cost(self, state: State, action: Action) -> float:
        return 1.0


# --- Observations -------------------------------------------------------------------------


def encode(state: State) -> NDArray[np.float32]:
    return np.array((state.position, state.velocity), dtype=np.float32)


# --- Reinforcement learning ---------------------------------------------------------------


def make_env(
    *,
    model: Model = Model(),
    max_steps: int = 200,
    seed: int | None = None,
    initial_min_position: float = -0.6,
    initial_max_position: float = -0.4,
) -> Episode[State, Action]:
    """-1 per step until the goal; starts at rest at a random position in the valley."""
    lo, hi = initial_min_position, initial_max_position
    if lo > hi or model.is_goal(State(lo)) or model.is_goal(State(hi)):
        raise ValueError("Mountain Car reset bounds must be ordered and nonterminal")

    def sample(rng: np.random.Generator) -> State:
        return State(float(rng.uniform(lo, hi)), 0.0)

    return Episode(
        sample=sample,
        advance=lambda s, a: (model.next_state(s, a), -1.0),
        terminal=model.is_goal,
        encode=encode,
        max_steps=max_steps,
        seed=seed,
    )


# --- Viewer -------------------------------------------------------------------------------


def make_session() -> Session[Model, State, Action]:
    from .render import render

    return Session(
        Model(),
        State(),
        commands={
            "left": Command(Action.LEFT, "Left", "Left"),
            "coast": Command(Action.COAST, "Coast", "space"),
            "right": Command(Action.RIGHT, "Right", "Right"),
        },
        advance=Model.next_state,
        render=render,
        status=lambda model, state: (
            "Goal" if model.is_goal(state) else f"Position: {state.position:.3f}"
        ),
    )
