"""Boulder Dash rules: a faithful port of the C++ tick, cell by cell. Pure Python.

A record is `rows|columns|diamonds_required|cell|cell|...` with `Cell` ids in row-major order.
One `tick` moves the agent and then updates every other cell once, top-left to bottom-right, so
falling objects, creatures, explosions, magic walls, and blobs all advance together.

The full `State` (hidden grid plus simulation counters) is the search state. What a model or a
person sees is coarser: see `Visible` and `VISIBLE` at the bottom of the vocabulary section.
"""

from dataclasses import dataclass
from enum import IntEnum, IntFlag, auto
from math import isfinite
from struct import pack, unpack

from research.envs.records import unsigned

EXAMPLE_BOARD = "3|5|1|19|19|19|19|19|19|0|5|7|19|19|19|19|19|19"
MASK = (1 << 64) - 1


class Cell(IntEnum):
    """Hidden cell contents, including motion and facing that the picture does not show."""

    AGENT = 0
    EMPTY = 1
    DIRT = 2
    STONE = 3
    STONE_FALLING = 4
    DIAMOND = 5
    DIAMOND_FALLING = 6
    EXIT_CLOSED = 7
    EXIT_OPEN = 8
    AGENT_IN_EXIT = 9
    FIREFLY_UP = 10
    FIREFLY_LEFT = 11
    FIREFLY_DOWN = 12
    FIREFLY_RIGHT = 13
    BUTTERFLY_UP = 14
    BUTTERFLY_LEFT = 15
    BUTTERFLY_DOWN = 16
    BUTTERFLY_RIGHT = 17
    WALL_BRICK = 18
    WALL_STEEL = 19
    MAGIC_DORMANT = 20
    MAGIC_ON = 21
    MAGIC_EXPIRED = 22
    BLOB = 23
    EXPLOSION_DIAMOND = 24
    EXPLOSION_BOULDER = 25
    EXPLOSION_EMPTY = 26
    RED_CLOSED = 27
    RED_OPEN = 28
    RED_KEY = 29
    BLUE_CLOSED = 30
    BLUE_OPEN = 31
    BLUE_KEY = 32
    GREEN_CLOSED = 33
    GREEN_OPEN = 34
    GREEN_KEY = 35
    YELLOW_CLOSED = 36
    YELLOW_OPEN = 37
    YELLOW_KEY = 38
    NUT = 39
    NUT_FALLING = 40
    BOMB = 41
    BOMB_FALLING = 42
    ORANGE_UP = 43
    ORANGE_LEFT = 44
    ORANGE_DOWN = 45
    ORANGE_RIGHT = 46
    PEBBLE_IN_DIRT = 47
    STONE_IN_DIRT = 48
    VOID_IN_DIRT = 49


class Action(IntEnum):
    UP = 0
    RIGHT = 1
    DOWN = 2
    LEFT = 3


class Event(IntFlag):
    NONE = 0
    AGENT_DIED = auto()
    COLLECTED_DIAMOND = auto()
    ENTERED_EXIT = auto()
    NUT_BECAME_DIAMOND = auto()
    BUTTERFLY_BECAME_DIAMOND = auto()
    COLLECTED_KEY = auto()
    COLLECTED_RED_KEY = auto()
    COLLECTED_BLUE_KEY = auto()
    COLLECTED_GREEN_KEY = auto()
    COLLECTED_YELLOW_KEY = auto()
    TRAVERSED_GATE = auto()
    TRAVERSED_RED_GATE = auto()
    TRAVERSED_BLUE_GATE = auto()
    TRAVERSED_GREEN_GATE = auto()
    TRAVERSED_YELLOW_GATE = auto()


class Visible(IntEnum):
    """What a cell looks like: `Cell` with falling/facing variants merged.

    The values index observation planes and the sprite sheet.
    """

    AGENT = 0
    EMPTY = 1
    DIRT = 2
    STONE = 3
    DIAMOND = 4
    EXIT_CLOSED = 5
    EXIT_OPEN = 6
    AGENT_IN_EXIT = 7
    FIREFLY = 8
    BUTTERFLY = 9
    WALL_BRICK = 10
    WALL_STEEL = 11
    WALL_MAGIC_OFF = 12
    WALL_MAGIC_ON = 13
    BLOB = 14
    EXPLOSION = 15
    GATE_RED_CLOSED = 16
    GATE_RED_OPEN = 17
    KEY_RED = 18
    GATE_BLUE_CLOSED = 19
    GATE_BLUE_OPEN = 20
    KEY_BLUE = 21
    GATE_GREEN_CLOSED = 22
    GATE_GREEN_OPEN = 23
    KEY_GREEN = 24
    GATE_YELLOW_CLOSED = 25
    GATE_YELLOW_OPEN = 26
    KEY_YELLOW = 27
    NUT = 28
    BOMB = 29
    ORANGE = 30
    PEBBLE_IN_DIRT = 31
    STONE_IN_DIRT = 32
    VOID_IN_DIRT = 33


def _visible(cell: Cell) -> Visible:
    """Map a hidden cell to its appearance by stripping motion and facing from its name."""
    name = cell.name
    for suffix in ("_FALLING", "_UP", "_LEFT", "_DOWN", "_RIGHT"):
        name = name.removesuffix(suffix)
    renamed = {
        "MAGIC_DORMANT": "WALL_MAGIC_OFF",
        "MAGIC_EXPIRED": "WALL_MAGIC_OFF",
        "MAGIC_ON": "WALL_MAGIC_ON",
        "EXPLOSION_DIAMOND": "EXPLOSION",
        "EXPLOSION_BOULDER": "EXPLOSION",
        "EXPLOSION_EMPTY": "EXPLOSION",
    }
    name = renamed.get(name, name)
    # Gates and keys are named colour-first in Cell (RED_KEY) and kind-first in Visible (KEY_RED)
    for colour in ("RED", "BLUE", "GREEN", "YELLOW"):
        if name.startswith(colour + "_"):
            kind = name.removeprefix(colour + "_")
            name = f"KEY_{colour}" if kind == "KEY" else f"GATE_{colour}_{kind}"
    return Visible[name]


# VISIBLE[cell] is the Visible id of each hidden Cell id
VISIBLE = tuple(_visible(cell) for cell in Cell)

# Directions index OFFSETS; the first four match Action
UP, RIGHT, DOWN, LEFT, HERE, UP_RIGHT, DOWN_RIGHT, DOWN_LEFT, UP_LEFT = range(9)
OFFSETS = ((-1, 0), (0, 1), (1, 0), (0, -1), (0, 0), (-1, 1), (1, 1), (1, -1), (-1, -1))
C = Cell

# Cell groups the rules are written in terms of. Tuples indexed by direction are ordered
# UP, RIGHT, DOWN, LEFT
FIREFLY = (C.FIREFLY_UP, C.FIREFLY_RIGHT, C.FIREFLY_DOWN, C.FIREFLY_LEFT)
BUTTERFLY = (C.BUTTERFLY_UP, C.BUTTERFLY_RIGHT, C.BUTTERFLY_DOWN, C.BUTTERFLY_LEFT)
ORANGE = (C.ORANGE_UP, C.ORANGE_RIGHT, C.ORANGE_DOWN, C.ORANGE_LEFT)
MAGIC = frozenset((C.MAGIC_DORMANT, C.MAGIC_ON, C.MAGIC_EXPIRED))
KEYS = (C.RED_KEY, C.BLUE_KEY, C.GREEN_KEY, C.YELLOW_KEY)
GATES = (C.RED_OPEN, C.BLUE_OPEN, C.GREEN_OPEN, C.YELLOW_OPEN)
FALLING: dict[int, Cell] = {
    C.STONE: C.STONE_FALLING,
    C.DIAMOND: C.DIAMOND_FALLING,
    C.NUT: C.NUT_FALLING,
    C.BOMB: C.BOMB_FALLING,
}
STATIONARY: dict[int, Cell] = {falling: Cell(stationary) for stationary, falling in FALLING.items()}
DIAMONDS = frozenset((C.DIAMOND, C.DIAMOND_FALLING))
BOMBS = frozenset((C.BOMB, C.BOMB_FALLING))
EXPLOSIONS: dict[int, Cell] = {
    C.EXPLOSION_DIAMOND: C.DIAMOND,
    C.EXPLOSION_BOULDER: C.STONE,
    C.EXPLOSION_EMPTY: C.EMPTY,
}
EXPLODABLE = frozenset((*FIREFLY, *BUTTERFLY, *ORANGE, *BOMBS, C.AGENT))
CONSUMABLE = (
    EXPLODABLE
    | MAGIC
    | FALLING.keys()
    | STATIONARY.keys()
    | {C.EMPTY, C.DIRT, C.WALL_BRICK, C.BLOB}
)
ROUNDED = frozenset((C.STONE, C.DIAMOND, C.NUT, C.NUT_FALLING, *BOMBS, C.WALL_BRICK))
TRAVERSABLE = DIAMONDS | {C.EMPTY, C.DIRT, C.EXIT_OPEN, *KEYS}


@dataclass(frozen=True, slots=True)
class Parameters:
    """Rule variants. The defaults match the C++ environment."""

    gravity: bool = True
    magic_wall_steps: int = 140
    blob_chance: int = 20
    blob_max_percentage: float = 0.16
    disable_explosions: bool = False
    butterfly_explosion_version: str = "explode"
    butterfly_move_version: str = "delay"

    def __post_init__(self) -> None:
        if (
            self.magic_wall_steps < 0
            or not 0 <= self.blob_chance <= 255
            or not isfinite(self.blob_max_percentage)
            or self.blob_max_percentage < 0
            or self.butterfly_explosion_version not in {"explode", "convert"}
            or self.butterfly_move_version not in {"delay", "instant"}
        ):
            raise ValueError("invalid Boulder Dash parameters")
        try:
            (percentage,) = unpack("f", pack("f", self.blob_max_percentage))
        except OverflowError as error:
            raise ValueError("blob maximum percentage exceeds float32 range") from error
        object.__setattr__(self, "blob_max_percentage", percentage)


@dataclass(frozen=True, slots=True)
class Level:
    rows: int
    columns: int
    diamonds_required: int


@dataclass(frozen=True, slots=True)
class State:
    """The complete simulation state; immutable and hashable so search can deduplicate it."""

    level: Level
    grid: bytes  # One Cell id per byte, row-major
    agent_index: int
    diamonds_collected: int = 0
    random_state: int = 0xE220A8397B1DCDAF  # splitmix64(0), matching the C++ initial state
    magic_wall_steps_remaining: int = 0
    magic_wall_initialized: bool = False
    magic_active: bool = False
    agent_alive: bool = True
    agent_in_exit: bool = False
    blob_swap: Cell = C.EMPTY

    @property
    def terminal(self) -> bool:
        return not self.agent_alive or self.agent_in_exit


def parse_level(record: str) -> tuple[Level, State]:
    """Parse one text record into the level and its initial state."""
    fields = record.split("|")
    if len(fields) < 4:
        raise ValueError("Boulder Dash requires rows, columns, diamond count, and cells")
    rows, columns, diamonds = (unsigned(f, "level metadata") for f in fields[:3])
    if not rows or not columns or rows * columns > 2**31 - 1 or len(fields) != rows * columns + 3:
        raise ValueError("Boulder Dash dimensions do not match the cell count")
    grid = bytes(C(unsigned(f, "cell ID")) for f in fields[3:])
    agents = [i for i, cell in enumerate(grid) if cell in (C.AGENT, C.AGENT_IN_EXIT)]
    if len(agents) != 1:
        raise ValueError("Boulder Dash requires exactly one agent")
    index = agents[0]
    level = Level(rows, columns, diamonds)
    return level, State(level, grid, index, agent_in_exit=grid[index] == C.AGENT_IN_EXIT)


def tick(
    level: Level, state: State, action: Action, parameters: Parameters = Parameters()
) -> tuple[State, Event]:
    """Advance one step and report what happened. Terminal states do not change."""
    if state.level != level:
        raise ValueError("Boulder Dash state does not belong to this level")
    action = Action(action)
    if state.terminal:
        return state, Event.NONE
    return _Tick(state, parameters).run(action)


class _Tick:
    """One mutable, row-major update; scratch and events never enter the state key."""

    def __init__(self, state: State, parameters: Parameters):
        self.level, self.p = state.level, parameters
        self.grid = bytearray(state.grid)
        self.updated = bytearray(len(self.grid))
        self.index, self.diamonds, self.rng = (
            state.agent_index,
            state.diamonds_collected,
            state.random_state,
        )
        self.magic_steps = (
            state.magic_wall_steps_remaining
            if state.magic_wall_initialized
            else parameters.magic_wall_steps
        )
        self.magic_active = state.magic_active
        self.alive, self.in_exit = state.agent_alive, state.agent_in_exit
        self.blob_swap = state.blob_swap
        self.blob_size = 0
        self.blob_enclosed = True
        self.events = Event.NONE

    def neighbor(self, index: int, direction: int) -> int | None:
        row, column = divmod(index, self.level.columns)
        dr, dc = OFFSETS[direction]
        row, column = row + dr, column + dc
        if 0 <= row < self.level.rows and 0 <= column < self.level.columns:
            return row * self.level.columns + column
        return None

    def toward(self, index: int, direction: int) -> int:
        """The neighbour in `direction`, for callers that already know it is on the board.

        Off-board cells read as -1 in `cell`, which matches none of the cell kinds the rules
        test for, so a successful `cell(...) == C.EMPTY` style check guarantees this.
        """
        target = self.neighbor(index, direction)
        if target is None:
            raise AssertionError("Boulder Dash rules stepped off the board")
        return target

    def cell(self, index: int, direction: int = HERE) -> int:
        target = self.neighbor(index, direction)
        return self.grid[target] if target is not None else -1

    def adjacent(self, index: int, *cells: Cell) -> bool:
        return any(self.cell(index, direction) in cells for direction in range(4))

    def put(self, index: int, cell: int) -> None:
        self.grid[index] = cell
        self.updated[index] = 1

    def move(self, source: int, destination: int) -> None:
        self.put(destination, self.grid[source])
        self.grid[source] = C.EMPTY

    def draw(self, modulus: int) -> int:
        self.rng ^= (self.rng << 13) & MASK
        self.rng ^= self.rng >> 7
        self.rng ^= (self.rng << 17) & MASK
        return self.rng % modulus

    def collect(self, cell: int) -> None:
        if cell in DIAMONDS:
            self.diamonds += 1
            self.events |= Event.COLLECTED_DIAMOND
        elif cell in KEYS:
            color = KEYS.index(cell)
            gate = GATES[color]
            for i, current in enumerate(self.grid):
                if current == gate - 1:
                    self.put(i, gate)
            self.events |= Event.COLLECTED_KEY | Event(Event.COLLECTED_RED_KEY << color)

    def agent(self, direction: int) -> None:
        """Move the agent: walk, collect, push a rock sideways, or pass through an open gate."""
        target = self.neighbor(self.index, direction)
        if target is None:
            return
        cell = self.grid[target]
        landing = self.neighbor(target, direction)
        if cell in TRAVERSABLE:
            self.collect(cell)
        elif (
            cell in (C.STONE, C.NUT, C.BOMB)
            and direction in (LEFT, RIGHT)
            and (landing is not None and self.grid[landing] == C.EMPTY)
        ):
            self.put(landing, FALLING[cell] if self.cell(landing, DOWN) == C.EMPTY else cell)
        elif cell in GATES and landing is not None and self.grid[landing] in TRAVERSABLE:
            self.events |= Event.TRAVERSED_GATE | Event(
                Event.TRAVERSED_RED_GATE << GATES.index(cell)
            )
            self.put(target, C.EMPTY)
            self.put(self.index, C.EMPTY)
            target, cell = landing, self.grid[landing]
            self.collect(cell)
        else:
            return
        self.grid[self.index] = C.EMPTY
        self.put(target, C.AGENT)
        self.index = target
        if cell == C.EXIT_OPEN:
            self.put(target, C.AGENT_IN_EXIT)
            self.in_exit = True
            self.events |= Event.ENTERED_EXIT

    def explode(self, target: int, explosion: int) -> None:
        """Blow up `target` and its eight neighbours, chaining through anything explodable."""

        # Explicit DFS stack preserves recursive visitation order on long chains.
        def ignite(index, product):
            if self.grid[index] == C.AGENT:
                self.alive = False
            self.put(index, product)
            return (
                index,
                product,
                iter((UP, RIGHT, DOWN, LEFT, UP_RIGHT, DOWN_RIGHT, DOWN_LEFT, UP_LEFT)),
            )

        stack = [ignite(target, explosion)]
        while stack:
            index, product, directions = stack[-1]
            direction = next(directions, None)
            if direction is None:
                stack.pop()
                continue
            neighbor = self.neighbor(index, direction)
            if neighbor is None:
                continue
            victim = self.grid[neighbor]
            if victim in EXPLODABLE:
                stack.append(
                    ignite(
                        neighbor, C.EXPLOSION_DIAMOND if victim in BUTTERFLY else C.EXPLOSION_EMPTY
                    )
                )
            elif victim in CONSUMABLE:
                self.put(neighbor, product)

    def roll(self, index: int, cell: int) -> bool:
        """Let a rounded object resting on another rounded object slide off sideways."""
        if self.cell(index, DOWN) not in ROUNDED:
            return False
        for side, diagonal in ((LEFT, DOWN_LEFT), (RIGHT, DOWN_RIGHT)):
            if self.cell(index, side) == self.cell(index, diagonal) == C.EMPTY:
                self.put(index, cell)
                self.move(index, self.toward(index, side))
                return True
        return False

    def falling(self, index: int, cell: int) -> None:
        """Update an object in flight: keep falling, or resolve what it lands on."""
        stationary = STATIONARY[cell]
        below = self.cell(index, DOWN)
        if below == C.EMPTY:
            self.move(index, self.toward(index, DOWN))
        elif stationary == C.NUT:
            if not self.roll(index, cell):
                self.put(index, stationary)
        elif stationary == C.BOMB:
            if not self.roll(index, cell) and not self.p.disable_explosions:
                self.explode(index, C.EXPLOSION_EMPTY)
        elif (
            stationary == C.STONE
            and below in BUTTERFLY
            and self.p.butterfly_explosion_version == "convert"
        ):
            self.put(index, C.EMPTY)
            self.put(self.toward(index, DOWN), C.DIAMOND)
            self.events |= Event.BUTTERFLY_BECAME_DIAMOND
        elif below in EXPLODABLE and (stationary != C.DIAMOND or below not in BOMBS):
            self.explode(
                self.toward(index, DOWN),
                C.EXPLOSION_DIAMOND if below in BUTTERFLY else C.EXPLOSION_EMPTY,
            )
        elif below in (C.MAGIC_ON, C.MAGIC_DORMANT):
            if self.magic_steps > 0:
                self.magic_active = True
                target = self.toward(index, DOWN)
                if self.cell(target, DOWN) == C.EMPTY:
                    self.put(index, C.EMPTY)
                    self.put(
                        self.toward(target, DOWN),
                        C.STONE_FALLING if stationary == C.DIAMOND else C.DIAMOND_FALLING,
                    )
        elif stationary == C.STONE and below == C.NUT:
            self.put(self.toward(index, DOWN), C.DIAMOND)
            self.events |= Event.NUT_BECAME_DIAMOND
        elif not self.roll(index, cell):
            self.put(index, stationary)

    def creature(self, index: int, cell: int) -> None:
        """Move a firefly, butterfly, or orange; they explode next to the agent."""
        if cell in ORANGE:
            direction = ORANGE.index(cell)
            if self.cell(index, direction) == C.EMPTY:
                self.move(index, self.toward(index, direction))
            elif self.adjacent(index, C.AGENT):
                self.explode(index, C.EXPLOSION_EMPTY)
            else:
                choices = [d for d in range(4) if self.cell(index, d) == C.EMPTY]
                if choices:
                    self.put(index, ORANGE[choices[self.draw(len(choices))]])
            return
        butterfly = cell in BUTTERFLY
        family = BUTTERFLY if butterfly else FIREFLY
        direction = family.index(cell)
        preferred, fallback = (
            ((direction + 1) % 4, (direction - 1) % 4)
            if butterfly
            else ((direction - 1) % 4, (direction + 1) % 4)
        )
        if self.adjacent(index, C.AGENT, C.BLOB):
            self.explode(index, C.EXPLOSION_DIAMOND if butterfly else C.EXPLOSION_EMPTY)
        else:
            for candidate in (preferred, direction):
                if self.cell(index, candidate) == C.EMPTY:
                    self.put(index, family[candidate])
                    self.move(index, self.toward(index, candidate))
                    return
            self.put(index, family[fallback])
            if (
                butterfly
                and self.p.butterfly_move_version == "instant"
                and self.cell(index, fallback) == C.EMPTY
            ):
                self.move(index, self.toward(index, fallback))

    def update(self, index: int) -> None:
        """Advance one non-agent cell according to its kind."""
        cell = self.grid[index]
        if cell in FALLING:
            if self.p.gravity:
                if self.cell(index, DOWN) == C.EMPTY:
                    self.put(index, FALLING[cell])
                    self.move(index, self.toward(index, DOWN))
                else:
                    self.roll(index, cell if cell == C.BOMB else FALLING[cell])
        elif cell in STATIONARY:
            self.falling(index, cell)
        elif cell == C.EXIT_CLOSED and self.diamonds >= self.level.diamonds_required:
            self.put(index, C.EXIT_OPEN)
        elif cell in MAGIC:
            self.put(
                index,
                C.MAGIC_ON
                if self.magic_active
                else C.MAGIC_DORMANT
                if self.magic_steps
                else C.MAGIC_EXPIRED,
            )
        elif cell in EXPLOSIONS:
            self.put(index, EXPLOSIONS[cell])
            if cell == C.EXPLOSION_DIAMOND:
                self.events |= Event.BUTTERFLY_BECAME_DIAMOND
        elif cell in FIREFLY or cell in BUTTERFLY or cell in ORANGE:
            self.creature(index, cell)
        elif cell == C.BLOB:
            if self.blob_swap != C.EMPTY:
                self.put(index, self.blob_swap)
                return
            self.blob_size += 1
            if self.adjacent(index, C.EMPTY, C.DIRT):
                self.blob_enclosed = False
            if self.draw(256) < self.p.blob_chance:
                direction = self.draw(4)
                if self.cell(index, direction) in (C.EMPTY, C.DIRT):
                    self.put(self.toward(index, direction), C.BLOB)

    def run(self, action: Action) -> tuple[State, Event]:
        """Agent first, then every cell not already written this tick, then global counters."""
        self.agent(action)
        for i in range(len(self.grid)):
            if not self.updated[i]:
                self.update(i)
        if self.blob_swap == C.EMPTY:
            limit = int(len(self.grid) * self.p.blob_max_percentage)
            if self.blob_enclosed:
                self.blob_swap = C.DIAMOND
            if self.blob_size > limit:
                self.blob_swap = C.STONE
        if self.magic_active:
            self.magic_steps = max(self.magic_steps - 1, 0)
            self.magic_active = self.magic_steps > 0
        if not self.alive:
            self.events |= Event.AGENT_DIED
        return State(
            self.level,
            bytes(self.grid),
            self.index,
            self.diamonds,
            self.rng,
            self.magic_steps,
            True,
            self.magic_active,
            self.alive,
            self.in_exit,
            self.blob_swap,
        ), self.events
