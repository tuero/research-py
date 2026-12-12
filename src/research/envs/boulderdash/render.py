"""Boulder Dash board images from the 32x32 sprite sheet next to this file.

`sprites.png` holds one tile per `Visible` id, left to right. The art comes from
Rocks'n'Diamonds via the earlier C++ projects and is GPLv2 (see SPRITES_COPYING); regenerate
the sheet with `tools/import_sprites.py`.
"""

from functools import cache
from pathlib import Path

from research.viz.tiles import RGB, draw_tiles, load_sprites

from .adapters import tiles
from .game import Level, State


@cache
def sprites() -> RGB:
    return load_sprites(Path(__file__).with_name("sprites.png"))


def render(level: Level, state: State) -> RGB:
    return draw_tiles(tiles(level, state), sprites())
