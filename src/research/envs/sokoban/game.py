"""Sokoban rules: levels, states, moves, and the text record format. Pure Python.

A record is `rows|columns|cell|cell|...` in row-major order, with cell ids
0 player, 1 wall, 2 box, 3 goal, 4 floor (the format of the C++ datasets).
"""

from dataclasses import dataclass
from enum import IntEnum

from research.envs.records import unsigned

type Position = tuple[int, int]

EXAMPLE_BOARD = "5|5|01|01|01|01|01|01|04|03|04|01|01|04|02|04|01|01|04|00|04|01|01|01|01|01|01"


class Action(IntEnum):
    UP = 0
    RIGHT = 1
    DOWN = 2
    LEFT = 3


ACTIONS = tuple(Action)
OFFSETS = ((-1, 0), (0, 1), (1, 0), (0, -1))  # (row, column) step for each Action


class Tile(IntEnum):
    """What one cell looks like. The values index observation planes and the sprite sheet."""

    PLAYER = 0
    WALL = 1
    BOX = 2
    GOAL = 3
    EMPTY = 4
    PLAYER_ON_GOAL = 5
    BOX_ON_GOAL = 6


@dataclass(frozen=True, slots=True)
class State:
    """Everything that changes during play. Hashable, so it is also the search state."""

    player: Position
    boxes: frozenset[Position]


@dataclass(frozen=True, slots=True)
class Level:
    """The fixed part of a puzzle, and the rules for moving within it."""

    rows: int
    columns: int
    walls: frozenset[Position]
    goals: frozenset[Position]

    def walkable(self, position: Position) -> bool:
        r, c = position
        return 0 <= r < self.rows and 0 <= c < self.columns and position not in self.walls

    def validate(self, state: State) -> None:
        if len(state.boxes) != len(self.goals) or state.player in state.boxes:
            raise ValueError("invalid Sokoban state occupancy")
        if not self.walkable(state.player) or not all(map(self.walkable, state.boxes)):
            raise ValueError("Sokoban state occupies a wall or lies outside the board")

    def is_solved(self, state: State) -> bool:
        return state.boxes == self.goals

    def next_state(self, state: State, action: Action) -> State:
        """Apply a move. A blocked move returns the same state unchanged."""
        dr, dc = OFFSETS[Action(action)]
        r, c = state.player
        destination = (r + dr, c + dc)
        if not self.walkable(destination):
            return state
        if destination not in state.boxes:
            return State(destination, state.boxes)
        # Moving into a box pushes it, if the cell behind it is free
        pushed = (r + 2 * dr, c + 2 * dc)
        if not self.walkable(pushed) or pushed in state.boxes:
            return state
        return State(destination, (state.boxes - {destination}) | {pushed})


def parse_level(record: str) -> tuple[Level, State]:
    """Parse one text record into the level and its initial state."""
    fields = record.split("|")
    if len(fields) < 2:
        raise ValueError("Sokoban level requires rows and columns")
    rows, columns = (unsigned(field, "dimension") for field in fields[:2])
    if not rows or not columns or len(fields) != 2 + rows * columns:
        raise ValueError("Sokoban dimensions do not match the cell count")
    positions: list[set[Position]] = [set() for _ in range(5)]
    for index, field in enumerate(fields[2:]):
        cell = unsigned(field, "cell ID")
        if cell >= len(positions):
            raise ValueError(f"unknown Sokoban cell ID {cell}")
        if cell != 4:
            positions[cell].add(divmod(index, columns))
    players, walls, boxes, goals, _ = positions
    if len(players) != 1 or len(boxes) != len(goals):
        raise ValueError("Sokoban needs one player and equal numbers of boxes and goals")
    return Level(rows, columns, frozenset(walls), frozenset(goals)), State(
        players.pop(), frozenset(boxes)
    )
