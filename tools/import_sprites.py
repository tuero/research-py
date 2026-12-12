"""Convert the C++ repo's packed tile headers (`assets_all.inc`) into PNG sprite sheets.

Each `.inc` file holds one `<name>_bin` byte array per 32x32 RGB tile. The sheet written here is
a single horizontal strip: tile `i` occupies columns `[32 * i, 32 * (i + 1))`, and `i` is the
tile id the environment's `tiles()` function produces. PNG is lossless, so pixels are unchanged.

    uv run python tools/import_sprites.py ../research-cpp
"""

import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image

TILE = 32
PACKAGE = Path(__file__).resolve().parents[1] / "src" / "research" / "envs"

# Strip order == tile id. Sokoban follows `sokoban.game.Tile`; Boulder Dash follows the visible
# cell vocabulary (`boulderdash.game.Visible`), which is the C++ `VisibleCellType` order
SHEETS = {
    "sokoban": ["agent", "wall", "box", "goal", "empty", "agent_goal", "box_goal"],
    "boulderdash": [
        "agent", "empty", "dirt", "stone", "diamond", "exit_closed", "exit_open",
        "agent_in_exit", "firefly", "butterfly", "wall_brick", "wall_steel", "wall_magic_off",
        "wall_magic_on", "blob", "explosion", "gate_red_closed", "gate_red_open", "key_red",
        "gate_blue_closed", "gate_blue_open", "key_blue", "gate_green_closed",
        "gate_green_open", "key_green", "gate_yellow_closed", "gate_yellow_open", "key_yellow",
        "nut", "bomb", "orange", "pebble_in_dirt", "stone_in_dirt", "void_in_dirt",
    ],
}  # fmt: skip

ARRAY = re.compile(r"std::vector<unsigned char> (\w+)_bin = \{(.*?)\};", re.DOTALL)


def read_tiles(inc: Path) -> dict[str, np.ndarray]:
    """Parse every `<name>_bin = {0x.., ...}` array into an HWC uint8 tile."""
    tiles = {}
    for name, body in ARRAY.findall(inc.read_text()):
        pixels = np.array([int(byte, 16) for byte in re.findall(r"0x[0-9a-fA-F]{2}", body)])
        tiles[name] = pixels.astype(np.uint8).reshape(TILE, TILE, 3)
    return tiles


def main() -> None:
    cpp_root = Path(sys.argv[1] if len(sys.argv) > 1 else "../research-cpp")
    for env, names in SHEETS.items():
        tiles = read_tiles(cpp_root / "envs" / env / "viz" / "src" / "assets_all.inc")
        if set(tiles) != set(names):
            raise SystemExit(f"{env}: tile names differ: {sorted(set(tiles) ^ set(names))}")
        sheet = np.concatenate([tiles[name] for name in names], axis=1)
        target = PACKAGE / env / "sprites.png"
        Image.fromarray(sheet).save(target, optimize=True)
        print(f"{target}: {len(names)} tiles, {target.stat().st_size} bytes")


if __name__ == "__main__":
    main()
