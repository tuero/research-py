# Tests and linting

```sh
uv run pytest                                      # about 30 seconds
uv run pytest -m gui                               # also opens the viewer window; needs a display
uv run ruff check && uv run ruff format --check    # lint and formatting
```

## What the suite covers

| File | Covers |
|---|---|
| `test_registry_config.py` | Registry lookups and errors; config inheritance, overrides, interpolation |
| `test_parallel.py` | `WorkerPool` on all three backends, shared-memory weight updates, cancellation |
| `test_search.py` | Each search algorithm on small handwritten graphs: solutions, counts, limits, cancellation |
| `test_envs.py` | Environment rules, record parsing, encoders, RL episodes |
| `test_viz.py` | Sprite drawing and the headless viewer session |
| `test_bootstrap_loop.py` | The loop's ordering, budget schedules, stopping, and checkpoint cadence, driven by fake searches |
| `test_models.py` | The model contract, checkpoints, the minibatch loop |
| `test_apps.py` | End-to-end train and test runs of every search algorithm on both puzzle environments, and RL training |

`tests/conftest.py` holds shared fixtures and `tests/workers.py` holds worker functions, which
must live in an importable module for the `process` backend to find them.

## Conventions

- **Test behaviour through the public pieces.** A search is tested on a tiny graph and a loop
  with fake searches; neither needs a model or a dataset.
- **The GUI test is opt-in.** It is marked `gui` and deselected by default
  (`addopts = "-m 'not gui'"` in `pyproject.toml`), because it needs a display and is slow
  over a forwarded one.
- **Process-backend tests spawn real processes**, which is why a few tests take a second or
  two each.

Run one file or one test while working:

```sh
uv run pytest tests/test_search.py
uv run pytest tests/test_search.py -k levin
```

## Linting

[Ruff](https://docs.astral.sh/ruff/) does both linting and formatting, configured in
`pyproject.toml` with a line length of 100.

```sh
uv run ruff check --fix    # apply safe fixes
uv run ruff format         # reformat
```
