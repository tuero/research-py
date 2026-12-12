"""CartPole physics (the classic Barto-Sutton-Anderson model). Pure Python."""

from dataclasses import dataclass
from enum import IntEnum
from math import cos, isfinite, radians, sin


class Action(IntEnum):
    LEFT = 0
    RIGHT = 1


@dataclass(frozen=True, slots=True)
class State:
    position: float = 0.0
    velocity: float = 0.0
    angle: float = 0.0
    angular_velocity: float = 0.0

    def __post_init__(self) -> None:
        if not all(
            map(isfinite, (self.position, self.velocity, self.angle, self.angular_velocity))
        ):
            raise ValueError("CartPole state must be finite")


@dataclass(frozen=True, slots=True)
class Model:
    """Physical constants, failure thresholds, and the integrator."""

    gravity: float = 9.8
    cart_mass: float = 1.0
    pole_mass: float = 0.1
    half_pole_length: float = 0.5
    force_magnitude: float = 10.0
    time_step: float = 0.02
    angle_threshold: float = radians(12)
    position_threshold: float = 2.4
    integrator: str = "euler"

    def __post_init__(self) -> None:
        positive = (
            self.cart_mass,
            self.pole_mass,
            self.half_pole_length,
            self.time_step,
            self.angle_threshold,
            self.position_threshold,
        )
        if (
            any(not isfinite(x) or x <= 0 for x in positive)
            or any(not isfinite(x) or x < 0 for x in (self.gravity, self.force_magnitude))
            or self.integrator not in {"euler", "semi_implicit_euler"}
        ):
            raise ValueError("invalid CartPole model parameters")

    def is_terminal(self, state: State) -> bool:
        return (
            abs(state.position) > self.position_threshold or abs(state.angle) > self.angle_threshold
        )

    def next_state(self, state: State, action: Action) -> State:
        """One time step under a left or right push."""
        force = self.force_magnitude if Action(action) == Action.RIGHT else -self.force_magnitude
        mass = self.cart_mass + self.pole_mass
        pole_mass_length = self.pole_mass * self.half_pole_length
        c, s = cos(state.angle), sin(state.angle)
        temp = (
            force + pole_mass_length * state.angular_velocity * state.angular_velocity * s
        ) / mass
        angular_acceleration = (self.gravity * s - c * temp) / (
            self.half_pole_length * (4 / 3 - self.pole_mass * c * c / mass)
        )
        acceleration = temp - pole_mass_length * angular_acceleration * c / mass
        velocity = state.velocity + self.time_step * acceleration
        angular_velocity = state.angular_velocity + self.time_step * angular_acceleration
        # Explicit Euler advances positions with the old velocities; semi-implicit uses the new
        explicit = self.integrator == "euler"
        return State(
            state.position + self.time_step * (state.velocity if explicit else velocity),
            velocity,
            state.angle
            + self.time_step * (state.angular_velocity if explicit else angular_velocity),
            angular_velocity,
        )
