"""A headless interactive session: the state a human-facing viewer needs, with no GUI in it.

Each environment builds a `Session` from a few functions (advance, render, status). The viewer
app only talks to this class, so adding an environment never touches GUI code, and tests can
drive a session without a display.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass

from .tiles import RGB


@dataclass(frozen=True, slots=True)
class Command[A]:
    """One thing the user can do: an action, its button label, and its Tk key name."""

    action: A
    label: str
    key: str


class Session[C, S, A]:
    """Current state and image of one environment instance.

    `context` is whatever is fixed for the instance (a level, a physics model); `state` is what
    changes. `revision` increases whenever the image changes, so a GUI knows when to redraw.
    """

    def __init__(
        self,
        context: C,
        initial: S,
        *,
        commands: Mapping[str, Command[A]],
        advance: Callable[[C, S, A], S],
        render: Callable[[C, S], RGB],
        status: Callable[[C, S], str],
        parser: Callable[[str], tuple[C, S]] | None = None,
        board: str | None = None,
    ):
        self.commands = dict(commands)
        self._advance, self._render, self._status, self._parser = advance, render, status, parser
        self._context, self._initial, self._state = context, initial, initial
        self.board = board  # Text record of the loaded instance; None if not configurable
        self.image = render(context, initial)
        self.revision = 0

    @property
    def status(self) -> str:
        return self._status(self._context, self._state)

    @property
    def configurable(self) -> bool:
        return self._parser is not None

    def _replace_state(self, state: S) -> None:
        if state != self._state:
            self.image = self._render(self._context, state)
            self._state = state
            self.revision += 1

    def execute(self, command: str) -> None:
        try:
            action = self.commands[command].action
        except KeyError as error:
            raise ValueError(f"unknown environment command {command!r}") from error
        self._replace_state(self._advance(self._context, self._state, action))

    def reset(self) -> None:
        self._replace_state(self._initial)

    def configure(self, record: str) -> None:
        """Load a new instance from text. A record that fails to parse leaves the session as is."""
        if self._parser is None:
            raise ValueError("this environment does not accept board records")
        # Parse and render before touching any state, so a failure changes nothing
        context, state = self._parser(record)
        image = self._render(context, state)
        self._context, self._initial, self._state = context, state, state
        self.image, self.board = image, record
        self.revision += 1
