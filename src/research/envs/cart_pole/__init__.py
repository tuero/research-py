"""CartPole: keep the pole upright by pushing the cart left or right."""

from research.envs.base import ENVS, EnvSpec

from .adapters import SurvivalProblem, SurvivalState, make_env, make_session
from .game import Action, Model, State

ENVS.add(
    "cart_pole",
    EnvSpec(
        name="cart_pole",
        title="CartPole",
        actions=Action,
        make_env=make_env,
        make_session=make_session,
    ),
)

__all__ = ["Action", "Model", "State", "SurvivalProblem", "SurvivalState"]
