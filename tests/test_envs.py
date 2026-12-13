"""Rules and adapters of each environment."""

import numpy as np
import pytest

from research.envs import ENVS, boulderdash, cart_pole, mountain_car, sokoban
from research.envs.boulderdash import Cell, Event
from research.envs.boulderdash.adapters import encode as encode_boulderdash
from research.envs.sokoban.adapters import encode, encode_binary
from research.search import bfs


def test_every_environment_registers_a_usable_spec():
    assert ENVS.names() == ["boulderdash", "cart_pole", "mountain_car", "sokoban"]
    for name in ENVS:
        spec = ENVS.get(name)
        env = spec.make_env(seed=0)
        observation = env.reset()
        assert observation.dtype == np.float32
        result = env.step(next(iter(spec.actions)))
        assert result.observation.shape == observation.shape
        # Puzzle environments also provide instances, a search problem, and encoders
        assert spec.searchable == (name in {"sokoban", "boulderdash"})
        if spec.parse and spec.make_problem and spec.example:
            level, state = spec.parse(spec.example)
            assert bfs.search(spec.make_problem(level, state), max_expansions=50).solved
            assert spec.encoders["one_hot"](level, state).shape == observation.shape


# --- Sokoban ------------------------------------------------------------------------------


def test_sokoban_push_solution_and_blocked_action_view():
    problem = sokoban.Problem(*sokoban.parse_level("1|3|00|02|03"))
    assert problem.actions(problem.initial_state) == tuple(sokoban.Action)
    filtered = sokoban.Problem(problem.level, problem.initial_state, filter_blocked=True)
    assert filtered.actions(problem.initial_state) == (sokoban.Action.RIGHT,)
    result = bfs.search(problem).result
    assert result.trajectory[0].state == problem.initial_state
    assert result.trajectory[0].action == sokoban.Action.RIGHT
    assert result.solution_cost == result.trajectory[0].cost_from_goal == 1
    assert problem.is_goal(result.terminal_state)


@pytest.mark.parametrize("record", ["1|1|0|", "1|1|+0", "1|1| 0", "1|1|٠", "1|2|0|2", "1|2|0|0"])
def test_sokoban_parser_rejects_invalid_boards(record):
    with pytest.raises(ValueError):
        sokoban.parse_level(record)


def test_sokoban_encoders_mark_occupied_goals():
    level, state = sokoban.parse_level(sokoban.EXAMPLE_BOARD)
    solved = level.next_state(state, sokoban.Action.UP)
    observation = encode(level, solved)
    assert observation.shape == (7, 5, 5) and observation.dtype == np.float32
    np.testing.assert_array_equal(observation.sum(axis=0), 1)
    assert observation[6, 1, 2] == 1 and not observation[3, 1, 2]  # Box-on-goal, not bare goal
    assert encode_binary(level, solved)[:, 1, 2].tolist() == [0, 1, 1, 0]


def test_sokoban_episode_truncation_and_termination():
    env = sokoban.adapters.make_env(board="1|3|0|2|3", max_steps=1)
    assert env.step(sokoban.Action.UP).truncated
    env.reset()
    result = env.step(sokoban.Action.RIGHT)
    assert result.terminated and not result.truncated and result.reward == -1


# --- Boulder Dash -------------------------------------------------------------------------


def tick(record, action, parameters=None):
    """Parse a board and advance it one step: (level, next state, events)."""
    level, state = boulderdash.parse_level(record)
    parameters = parameters or boulderdash.Parameters()
    return level, *boulderdash.tick(level, state, action, parameters)


def test_boulderdash_collect_unlock_and_exit():
    level, state = boulderdash.parse_level(boulderdash.EXAMPLE_BOARD)
    after, events = boulderdash.tick(level, state, boulderdash.Action.RIGHT)
    assert events == Event.COLLECTED_DIAMOND
    assert after.grid[8] == Cell.EXIT_OPEN and not after.terminal
    done, events = boulderdash.tick(level, after, boulderdash.Action.RIGHT)
    assert events == Event.ENTERED_EXIT and done.terminal and done.agent_in_exit
    assert boulderdash.tick(level, done, boulderdash.Action.LEFT) == (done, Event.NONE)
    result = bfs.search(boulderdash.Problem(level, state), max_expansions=20).result
    assert [step.action for step in result.trajectory] == [boulderdash.Action.RIGHT] * 2


def test_boulderdash_hidden_state_is_finer_than_the_observation():
    # A stone starts falling when the agent's blocked move ticks the world
    level, after, events = tick("3|3|0|19|19|19|0|3|19|19|1|19", boulderdash.Action.LEFT)
    assert not events and after.grid == bytes((19, 19, 19, 0, 1, 19, 19, 4, 19))
    settled, _ = boulderdash.tick(level, after, boulderdash.Action.LEFT)
    # Falling and resting stones are different states but look the same
    assert settled != after and settled.grid[-2] == Cell.STONE
    np.testing.assert_array_equal(
        encode_boulderdash(level, after), encode_boulderdash(level, settled)
    )
    assert encode_boulderdash(level, settled).shape == (34, 3, 3)


@pytest.mark.parametrize(
    "landing,agent,events",
    [
        (1, Cell.AGENT, Event.TRAVERSED_GATE | Event.TRAVERSED_RED_GATE),
        (
            8,
            Cell.AGENT_IN_EXIT,
            Event.TRAVERSED_GATE | Event.TRAVERSED_RED_GATE | Event.ENTERED_EXIT,
        ),
    ],
)
def test_boulderdash_gate_traversal(landing, agent, events):
    _, after, actual = tick(f"1|3|0|0|28|{landing}", boulderdash.Action.RIGHT)
    assert actual == events and after.grid == bytes((1, 1, agent)) and after.agent_index == 2


def test_boulderdash_butterfly_explosion_kills_the_agent_and_rewards_see_events():
    record = "3|3|0|19|19|19|19|0|14|19|19|19"
    _, after, events = tick(record, boulderdash.Action.LEFT)
    assert events == Event.AGENT_DIED and after.terminal and not after.agent_in_exit
    env = boulderdash.adapters.make_env(
        board=record, reward=lambda s, a, n, e: -5 if e & Event.AGENT_DIED else -1
    )
    assert env.step(boulderdash.Action.LEFT).reward == -5


def test_boulderdash_magic_wall_converts_then_expires():
    one_step = boulderdash.Parameters(magic_wall_steps=1)
    level, after, _ = tick("3|3|0|0|4|19|19|20|19|19|1|19", boulderdash.Action.LEFT, one_step)
    assert after.grid == bytes((0, 1, 19, 19, 21, 19, 19, 6, 19))  # Stone became a diamond
    assert after.magic_wall_steps_remaining == 0 and not after.magic_active
    after, _ = boulderdash.tick(level, after, boulderdash.Action.LEFT, one_step)
    assert after.grid[4] == Cell.MAGIC_EXPIRED and after.grid[7] == Cell.DIAMOND


def test_boulderdash_visible_table_merges_motion_and_facing():
    from research.envs.boulderdash.game import VISIBLE, Visible

    assert len(VISIBLE) == len(Cell) and max(VISIBLE) == len(Visible) - 1
    assert VISIBLE[Cell.STONE_FALLING] == VISIBLE[Cell.STONE] == Visible.STONE
    assert VISIBLE[Cell.FIREFLY_LEFT] == Visible.FIREFLY
    assert VISIBLE[Cell.MAGIC_EXPIRED] == Visible.WALL_MAGIC_OFF
    assert VISIBLE[Cell.BLUE_KEY] == Visible.KEY_BLUE
    assert VISIBLE[Cell.GREEN_OPEN] == Visible.GATE_GREEN_OPEN


# --- CartPole and Mountain Car ------------------------------------------------------------


def test_cartpole_integrators_and_survival_search():
    model = cart_pole.Model()
    state = model.next_state(cart_pole.State(), cart_pole.Action.RIGHT)
    assert (state.position, state.angle) == (0, 0)
    assert (state.velocity, state.angular_velocity) == pytest.approx((0.1951219512, -0.2926829268))
    semi = cart_pole.Model(integrator="semi_implicit_euler").next_state(
        cart_pole.State(), cart_pole.Action.RIGHT
    )
    assert (semi.position, semi.angle) == pytest.approx(
        (state.velocity * 0.02, state.angular_velocity * 0.02)
    )
    # On the boundary is still alive; one more step to the right is not
    boundary = cart_pole.State(position=2.4, velocity=1.0)
    assert not model.is_terminal(boundary)
    start = cart_pole.SurvivalState(boundary)
    assert not bfs.search(cart_pole.SurvivalProblem(model, start, horizon=1)).solved
    assert bfs.search(cart_pole.SurvivalProblem(model, start, horizon=0)).solved


def test_cartpole_episode_is_seeded_and_truncates_at_the_step_limit():
    env = cart_pole.adapters.make_env(max_steps=1)
    np.testing.assert_array_equal(env.reset(seed=42), env.reset(seed=42))
    result = env.step(cart_pole.Action.LEFT)
    assert result.truncated and not result.terminated and result.reward == 1
    with pytest.raises(RuntimeError):
        env.step(cart_pole.Action.LEFT)


def test_mountain_car_left_wall_and_goal_threshold():
    model = mountain_car.Model()
    state = mountain_car.State(-1.19, -0.07)
    assert model.next_state(state, mountain_car.Action.LEFT) == mountain_car.State(-1.2, 0)
    assert not model.is_goal(mountain_car.State(0.5, -0.01))
    assert model.is_goal(mountain_car.State(0.5, 0))
