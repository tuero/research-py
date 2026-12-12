"""CartPole drawn with basic shapes."""

from math import cos, sin

import numpy as np
from PIL import Image, ImageDraw

from research.viz.tiles import RGB

from .game import Model, State


def render(model: Model, state: State) -> RGB:
    image = Image.new("RGB", (600, 400), "#f4f2ea")
    draw = ImageDraw.Draw(image)
    # Map the cart's position range onto the image width
    x = 300 + 260 * state.position / model.position_threshold
    draw.line((0, 280, 600, 280), fill="#434955", width=3)  # Track
    draw.rectangle((x - 25, 249, x + 25, 277), fill="#2d5c81")  # Cart
    length = min(160, 240 * model.half_pole_length)
    draw.line(  # Pole, angle measured from vertical
        (x, 256, x + length * sin(state.angle), 256 - length * cos(state.angle)),
        fill="#ae6040",
        width=9,
    )
    draw.ellipse((x - 4, 252, x + 4, 260), fill="#212937")  # Hinge
    return np.asarray(image)
