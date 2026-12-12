"""CartPole as seen by search, RL, models, and the viewer."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from research.rl.env import Episode
from research.viz.session import Command, Session

from .game import Action, Model, State

ACTIONS = tuple(Action)

# --- Search -------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SurvivalState:
    """Physics plus elapsed time, so that "survived for N steps" is a property of the state."""

    physics: State
    elapsed_steps: int = 0


@dataclass(frozen=True, slots=True)
class SurvivalProblem:
    """Find a sequence of pushes that keeps the pole up for `horizon` steps."""

    model: Model
    initial_state: SurvivalState
    horizon: int

    def __post_init__(self) -> None:
        if self.horizon < 0:
            raise ValueError("horizon must be nonnegative")

    def is_goal(self, state: SurvivalState) -> bool:
        return state.elapsed_steps >= self.horizon and not self.model.is_terminal(state.physics)

    def actions(self, state: SurvivalState) -> tuple[Action, ...]:
        # No moves once the horizon is reached or the pole has fallen
        return (
            ()
            if state.elapsed_steps >= self.horizon or self.model.is_terminal(state.physics)
            else ACTIONS
        )

    def next_state(self, state: SurvivalState, action: Action) -> SurvivalState:
        if not self.actions(state):
            raise ValueError("cannot advance a completed CartPole survival state")
        return SurvivalState(self.model.next_state(state.physics, action), state.elapsed_steps + 1)

    def step_cost(self, state: SurvivalState, action: Action) -> float:
        return 1.0


# --- Observations -------------------------------------------------------------------------


def encode(state: State) -> NDArray[np.float32]:
    return np.array(
        (state.position, state.velocity, state.angle, state.angular_velocity), dtype=np.float32
    )


# --- Reinforcement learning ---------------------------------------------------------------


def make_env(
    *, model: Model = Model(), max_steps: int = 500, seed: int | None = None
) -> Episode[State, Action]:
    """+1 per step while the pole stays up; starts from a small random perturbation."""
    return Episode(
        sample=lambda rng: State(*map(float, rng.uniform(-0.05, 0.05, size=4))),
        advance=lambda s, a: (model.next_state(s, a), 1.0),
        terminal=model.is_terminal,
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
        commands={a.name.lower(): Command(a, a.name.title(), a.name.title()) for a in Action},
        advance=Model.next_state,
        render=render,
        status=lambda model, state: (
            "Failed" if model.is_terminal(state) else f"Angle: {state.angle:.3f} rad"
        ),
    )
