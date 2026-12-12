"""Environments. Importing this package registers every built-in environment in `ENVS`.

To add one: create `envs/<name>/` with `game.py` (rules) and `adapters.py` (search / RL /
viewer wrappers), register an `EnvSpec` in its `__init__.py`, and import it below.
"""

from . import boulderdash, cart_pole, mountain_car, sokoban
from .base import ENVS, EnvSpec

__all__ = ["ENVS", "EnvSpec", "boulderdash", "cart_pole", "mountain_car", "sokoban"]
