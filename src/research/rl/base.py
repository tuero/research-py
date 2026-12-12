"""Registry of RL training algorithms.

An algorithm is a function

    train(env, model, optimizer, *, stop=None, **options) -> list[dict]

that trains `model` in place and returns one metrics row per episode (or per update). The
`rl-train` app builds the environment, model, and optimizer from a config and calls it.
"""

from collections.abc import Callable

from research.registry import Registry

ALGORITHMS: Registry[Callable[..., list[dict]]] = Registry("RL algorithm")
