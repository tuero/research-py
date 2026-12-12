"""Boulder Dash: collect enough diamonds, then reach the exit, without being crushed or blown up."""

from research.envs.base import ENVS, EnvSpec

from .adapters import Problem, encode, make_env, make_session
from .game import EXAMPLE_BOARD, Action, Cell, Event, Level, Parameters, State, parse_level, tick

ENVS.add(
    "boulderdash",
    EnvSpec(
        name="boulderdash",
        title="Boulder Dash",
        actions=Action,
        make_env=make_env,
        make_session=make_session,
        parse=parse_level,
        make_problem=Problem,
        encoders={"one_hot": encode},
        example=EXAMPLE_BOARD,
    ),
)

__all__ = [
    "EXAMPLE_BOARD",
    "Action",
    "Cell",
    "Event",
    "Level",
    "Parameters",
    "Problem",
    "State",
    "parse_level",
    "tick",
]
