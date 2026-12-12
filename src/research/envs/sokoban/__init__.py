"""Sokoban: push every box onto a goal."""

from research.envs.base import ENVS, EnvSpec

from .adapters import Problem, encode, encode_binary, make_env, make_session
from .game import EXAMPLE_BOARD, Action, Level, State, parse_level

ENVS.add(
    "sokoban",
    EnvSpec(
        name="sokoban",
        title="Sokoban",
        actions=Action,
        make_env=make_env,
        make_session=make_session,
        parse=parse_level,
        make_problem=Problem,
        encoders={"one_hot": encode, "binary": encode_binary},
        example=EXAMPLE_BOARD,
    ),
)

__all__ = ["EXAMPLE_BOARD", "Action", "Level", "Problem", "State", "parse_level"]
