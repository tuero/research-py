"""What an environment registers so the apps can use it by name.

An environment package keeps its rules in `game.py` (pure Python, no dependencies) and wraps
them for each consumer in `adapters.py`: a search problem, an RL episode, observation encoders,
and an interactive session. `EnvSpec` is the index card listing those pieces.

Search and RL deliberately get *different* adapters over the same rules rather than one
universal interface, because they disagree about what a state is, what a step costs or rewards,
and when things end.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any

from research.registry import Registry
from research.rl.env import Episode
from research.search.base import Problem
from research.viz.session import Session


@dataclass(frozen=True)
class EnvSpec:
    name: str  # Registry key, used in configs
    title: str  # Human-readable name shown in the viewer
    actions: type[IntEnum]  # Action vocabulary; the int values index a policy's outputs

    # RL: make_env(seed=..., **options) -> a fresh episode
    make_env: Callable[..., Episode]
    # Viewer: make_session() -> a headless interactive session
    make_session: Callable[[], Session]

    # The remaining fields are for puzzle domains whose instances come from text records.
    # parse(record) -> (level, initial_state)
    parse: Callable[[str], tuple[Any, Any]] | None = None
    # make_problem(level, initial_state, **options) -> a search problem
    make_problem: Callable[..., Problem] | None = None
    # Named observation encoders: encode(level, state) -> float32 array (channels first)
    encoders: Mapping[str, Callable[[Any, Any], Any]] = field(default_factory=dict)
    # A tiny built-in instance, for smoke tests and the viewer's starting board
    example: str | None = None

    @property
    def num_actions(self) -> int:
        return len(self.actions)

    @property
    def searchable(self) -> bool:
        return self.parse is not None and self.make_problem is not None


ENVS: Registry[EnvSpec] = Registry("environment")
