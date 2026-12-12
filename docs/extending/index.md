# Extending

Every kind of component is added the same way: write it as ordinary Python, register it under a
name, and make sure the module is imported. After that, every config can use the name and
`research list` shows it.

| To add | Write | Register with | Guide |
|---|---|---|---|
| An environment | `envs/<name>/` with rules and adapters | `ENVS.add(name, EnvSpec(...))` | [Add an environment](environment.md) |
| A search algorithm | a function returning a `Report` | `@searcher(name, guidance=..., heads=...)` | [Add a search algorithm](search-algorithm.md) |
| A model | an `nn.Module` | `@MODELS.register(name)` | [Add a model](model.md) |
| An optimizer | a Torch optimizer class | `OPTIMIZERS.add(name, cls)` | [Add a model](model.md#optimizers) |
| An RL algorithm | a `train(env, model, optimizer, ...)` function | `@ALGORITHMS.register(name)` | [Add an RL algorithm](rl-algorithm.md) |
| A command | `apps/<name>.py` with `main(argv)` | an entry in `cli.COMMANDS` | [Add an app](app.md) |

## The one thing to remember

Registration happens **when the module is imported**. A decorator in a file nothing imports
does nothing. Each package's `__init__.py` imports its built-in modules for this reason, so
adding a component always ends with one line there:

```python
# src/research/search/__init__.py
from . import astar, bfs, levin, my_search, phs, rlts, siirlts
```

This matters most for the `process` backend: worker processes start from a clean interpreter
and find components by importing `research`, so a component registered only in your script's
`__main__` is unknown to them.

## Not everything needs registering

Registries exist for what configs select by name. A helper, a one-off experiment, or a workflow
that does not fit the apps can be a plain script that imports what it needs; `examples/` has
several. Nothing is forced through the config path.

The code on the following pages was run against the apps as written here.
