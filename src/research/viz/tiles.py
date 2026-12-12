"""Draw grid worlds from sprite sheets.

A sprite sheet is one PNG holding square tiles side by side; tile `i` is the picture for grid
value `i`. Rendering a board is then a single NumPy indexing operation.
"""

from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image

type RGB = NDArray[np.uint8]  # Height x width x 3

TILE_SIZE = 32


def load_sprites(path: Path, tile_size: int = TILE_SIZE) -> RGB:
    """Split a horizontal sprite strip into an array of shape (tiles, size, size, 3)."""
    sheet = np.asarray(Image.open(path).convert("RGB"))
    height, width, _ = sheet.shape
    if height != tile_size or width % tile_size:
        raise ValueError(f"{path}: expected a strip of {tile_size}px tiles, got {width}x{height}")
    # (size, tiles, size, 3) -> (tiles, size, size, 3)
    return np.ascontiguousarray(sheet.reshape(tile_size, -1, tile_size, 3).swapaxes(0, 1))


def draw_tiles(grid: NDArray[np.integer], sprites: RGB) -> RGB:
    """Render a (rows, columns) grid of tile ids as one image."""
    rows, columns = grid.shape
    size = sprites.shape[1]
    # sprites[grid] is (rows, columns, size, size, 3); interleave the tile rows into image rows
    return sprites[grid].swapaxes(1, 2).reshape(rows * size, columns * size, 3)
