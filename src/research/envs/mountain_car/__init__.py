"""Mountain Car: rock an underpowered car back and forth to climb the right-hand hill."""

from research.envs.base import ENVS, EnvSpec

from .adapters import Problem, make_env, make_session
from .game import Action, Model, State

ENVS.add(
    "mountain_car",
    EnvSpec(
        name="mountain_car",
        title="Mountain Car",
        actions=Action,
        make_env=make_env,
        make_session=make_session,
    ),
)

__all__ = ["Action", "Model", "Problem", "State"]
