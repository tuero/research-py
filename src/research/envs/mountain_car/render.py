"""Mountain Car drawn with basic shapes."""

from math import sin

import numpy as np
from PIL import Image, ImageDraw

from research.viz.tiles import RGB

from .game import Model, State


def render(model: Model, state: State) -> RGB:
    image = Image.new("RGB", (600, 400), "#f4f2ea")
    draw = ImageDraw.Draw(image)
    span = model.max_position - model.min_position

    def track(position: float) -> tuple[float, float]:
        """Pixel coordinates of the hill surface at `position` (height follows sin(3x))."""
        return 20 + 560 * (position - model.min_position) / span, 240 - 95 * sin(3 * position)

    draw.line(
        [track(p) for p in np.linspace(model.min_position, model.max_position, 200)],
        fill="#566b51",
        width=3,
    )
    # Goal flag
    goal_x, goal_y = track(model.goal_position)
    draw.line((goal_x, goal_y, goal_x, goal_y - 35), fill="#434955", width=2)
    draw.polygon(
        ((goal_x, goal_y - 35), (goal_x + 22, goal_y - 28), (goal_x, goal_y - 20)), fill="#a45738"
    )
    # Car
    x, y = track(state.position)
    draw.rounded_rectangle((x - 13, y - 15, x + 13, y), radius=3, fill="#2d5c81")
    return np.asarray(image)
