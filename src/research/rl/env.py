"""The RL episode contract: `reset()` / `step()` with termination and truncation kept apart.

`Episode` turns an environment's pure rules into that contract. The rules stay stateless
functions; this class owns only what RL adds on top: the current state, reset sampling, the
step limit, and observation encoding.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

type Observation = NDArray[np.float32]


@dataclass(frozen=True, slots=True)
class StepResult:
    observation: Observation
    reward: float
    terminated: bool  # The environment reached a terminal state
    truncated: bool  # The step limit cut the episode short; the state is not terminal

    @property
    def done(self) -> bool:
        return self.terminated or self.truncated


class Environment[A](Protocol):
    """What an RL algorithm needs. `Episode` implements it; so can any hand-written class."""

    def reset(self, *, seed: int | None = None) -> Observation: ...
    def step(self, action: A) -> StepResult: ...


class Episode[S, A]:
    def __init__(
        self,
        *,
        sample: Callable[[np.random.Generator], S],
        advance: Callable[[S, A], tuple[S, float]],
        terminal: Callable[[S], bool],
        encode: Callable[[S], Observation],
        max_steps: int,
        seed: int | None,
    ):
        """
        sample     draw an initial state
        advance    (state, action) -> (next state, reward)
        terminal   whether a state ends the episode
        encode     state -> observation
        max_steps  truncate after this many steps; zero means no limit
        """
        if max_steps < 0:
            raise ValueError("max_steps must be nonnegative (zero means unlimited)")
        self._sample, self._advance, self._terminal, self._encode = (
            sample,
            advance,
            terminal,
            encode,
        )
        self._max_steps = max_steps
        self._rng = np.random.default_rng(seed)
        self.reset()

    @property
    def state(self) -> S:
        return self._state

    def reset(self, *, seed: int | None = None) -> Observation:
        """Start a new episode. Passing `seed` restarts the reset-sampling stream."""
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._state = self._sample(self._rng)
        self.elapsed_steps = 0
        self._done = self._terminal(self._state)
        return self._encode(self._state)

    def step(self, action: A) -> StepResult:
        if self._done:
            raise RuntimeError("episode has ended; reset before stepping")
        self._state, reward = self._advance(self._state, action)
        self.elapsed_steps += 1
        terminated = self._terminal(self._state)
        # Termination takes precedence when both happen on the same step
        truncated = not terminated and 0 < self._max_steps <= self.elapsed_steps
        self._done = terminated or truncated
        return StepResult(self._encode(self._state), reward, terminated, truncated)
