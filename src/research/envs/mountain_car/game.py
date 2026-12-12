"""Mountain Car dynamics (Moore / Sutton & Barto). Pure Python."""

from dataclasses import dataclass
from enum import IntEnum
from math import cos, isfinite


class Action(IntEnum):
    LEFT = 0
    COAST = 1
    RIGHT = 2


@dataclass(frozen=True, slots=True)
class State:
    position: float = -0.5
    velocity: float = 0.0


@dataclass(frozen=True, slots=True)
class Model:
    """Track bounds, goal, and engine/gravity strength."""

    min_position: float = -1.2
    max_position: float = 0.6
    min_velocity: float = -0.07
    max_velocity: float = 0.07
    goal_position: float = 0.5
    goal_velocity: float = 0.0
    force: float = 0.001
    gravity: float = 0.0025

    def __post_init__(self) -> None:
        if not all(
            map(
                isfinite,
                (
                    self.min_position,
                    self.max_position,
                    self.min_velocity,
                    self.max_velocity,
                    self.goal_position,
                    self.goal_velocity,
                    self.force,
                    self.gravity,
                ),
            )
        ) or not (
            self.min_position < self.max_position
            and self.min_velocity < self.max_velocity
            and self.min_position <= self.goal_position <= self.max_position
            and self.min_velocity <= self.goal_velocity <= self.max_velocity
            and self.min_velocity <= 0 <= self.max_velocity
            and self.force >= 0
            and self.gravity >= 0
        ):
            raise ValueError("invalid Mountain Car model parameters")

    def validate(self, state: State) -> None:
        if not (
            self.min_position <= state.position <= self.max_position
            and self.min_velocity <= state.velocity <= self.max_velocity
        ):
            raise ValueError("Mountain Car state is outside the model bounds")

    def is_goal(self, state: State) -> bool:
        self.validate(state)
        return state.position >= self.goal_position and state.velocity >= self.goal_velocity

    def next_state(self, state: State, action: Action) -> State:
        """One step: accelerate, clamp to the bounds, and stop dead against the left wall."""
        self.validate(state)
        velocity = state.velocity + (
            (Action(action) - 1) * self.force - cos(3 * state.position) * self.gravity
        )
        velocity = min(self.max_velocity, max(self.min_velocity, velocity))
        position = min(self.max_position, max(self.min_position, state.position + velocity))
        return State(position, 0.0 if position == self.min_position and velocity < 0 else velocity)
