# Tests and checks

```sh
uv run pytest                                      # about 30 seconds
uv run pytest -m gui                               # also opens the viewer window; needs a display
uv run ruff format --check && uv run ruff check    # formatting and lint
uv run ty check                                    # type checking
```

## Before pushing

```sh
tools/check.sh            # format and fix, then run every check
tools/check.sh --no-fix   # check only, changing nothing: exactly what CI runs
```

Add `--no-tests` or `--no-docs` to leave out the tests or the docs build.

It runs formatting, lint, `ty`, the tests, and a strict docs build, carrying on past failures so
one run shows every problem. Each step prints `passed` or `FAILED` as it finishes; the output
of any failed step follows, and the last line is either **All checks passed** or **Checks
failed** (exit code 0 or 1). If the formatter or lint fixes changed files, it lists them so
they can be committed before pushing.

All the tools are dev dependencies pinned in `uv.lock`, so `uv sync` installs the same versions
everywhere: on your machine, in the git hook, in Claude Code's hook, and in CI. The one difference
is Torch: CI has no GPU, so it installs the much smaller CPU build of the same version
(`uv sync --all-extras --no-group cuda --group cpu`).

## When the checks run

| Where | When | What runs |
|---|---|---|
| Git pre-commit hook | on `git commit` | `ruff format`, `ruff check --fix`, `ty check` |
| Claude Code hook | after Claude edits a Python file | the same three, reported back to Claude to fix |
| Claude Code hook | when Claude ends a turn with uncommitted changes | format, lint and `ty`; the tests and the docs build only if the change affects them |
| GitHub Actions (`.github/workflows/checks.yml`) | every push to `master` and every pull request | format check, lint, `ty check`, `pytest` |

The pre-commit hook is installed once per clone:

```sh
uv run pre-commit install
uv run pre-commit run --all-files    # run it by hand on everything
```

A commit whose files the formatter changed is stopped so the changes can be reviewed and
staged again. `git commit --no-verify` skips the hook when needed.

The Claude Code hooks are in `.claude/settings.json`. After each edit,
`.claude/hooks/python-checks.sh` applies formatting and safe lint fixes silently and shows
anything left over to Claude. When Claude finishes a turn, `.claude/hooks/final-checks.sh`
runs `tools/check.sh` if the uncommitted changes differ from the last passing run, leaving out
the steps the change cannot affect; on failure Claude keeps working to fix them.
`tools/changed_checks.py` decides what a change affects:

- **Tests** run after any change except to Markdown, `docs/`, `zensical.toml`, and the Claude,
  GitHub and Git settings. Comments and formatting in Python files don't count; docstrings do.
- **The docs build** runs after a change to `docs/`, `zensical.toml`, `pyproject.toml` or
  `uv.lock`.

`CLAUDE.md` holds the rest of Claude's instructions,
including which docs to update with a change.

### Editor

An editor running its own copy of ty or Ruff should use the same versions as `uv.lock` (ty
1.4.0 at the time of writing), or it may report different results from the checks above.
Formatting on save should use Ruff rather than Black: Black defaults to 88 columns, while this
project uses 100, so the two would keep rewriting each other's lines.

## What the suite covers

| File | Covers |
|---|---|
| `test_registry_config.py` | Registry lookups and errors; config inheritance, overrides, interpolation |
| `test_parallel.py` | `WorkerPool` on all three backends, shared-memory weight updates, cancellation |
| `test_logs.py` | Console and file levels, and records relayed from child processes |
| `test_search.py` | Each search algorithm on small handwritten graphs: solutions, counts, limits, cancellation |
| `test_envs.py` | Environment rules, record parsing, encoders, RL episodes |
| `test_viz.py` | Sprite drawing, the headless viewer session, and (with `-m gui`) the viewer window: keyboard focus and jumping to a level |
| `test_bootstrap_loop.py` | The loop's ordering, budget schedules, stopping, and checkpoint cadence, driven by fake searches |
| `test_models.py` | The model contract, checkpoints, the minibatch loop |
| `test_changed_checks.py` | Which changes make Claude Code's hook run the tests and the docs build |
| `test_apps.py` | End-to-end train and test runs of every search algorithm on both puzzle environments, and RL training |

`tests/conftest.py` holds shared fixtures and `tests/workers.py` holds worker functions, which
must live in an importable module for the `process` backend to find them.

## Conventions

- **Test behaviour through the public pieces.** A search is tested on a tiny graph and a loop
  with fake searches; neither needs a model or a dataset.
- **The GUI tests are opt-in.** They are marked `gui` and deselected by default
  (`addopts = "-m 'not gui'"` in `pyproject.toml`), because they need a display and are slow
  over a forwarded one.
- **GPU tests skip themselves** on a machine without CUDA, so CI does not run them. Run the suite
  on a GPU machine after changing how workers share the model.
- **Process-backend tests spawn real processes**, which is why a few tests take a second or
  two each.

Run one file or one test while working:

```sh
uv run pytest tests/test_search.py
uv run pytest tests/test_search.py -k levin
```

## Linting and types

[Ruff](https://docs.astral.sh/ruff/) does both linting and formatting, configured in
`pyproject.toml` with a line length of 100. It also formats the Python code blocks in `docs/`.

```sh
uv run ruff check --fix    # apply safe fixes
uv run ruff format         # reformat
```

[ty](https://docs.astral.sh/ty/) checks types across `src/`, `tests/`, `examples/`, and `tools/`.
Two patterns come up often:

- **Optional values.** Narrow them before use, with `if x is None: ...` or an `assert` stating
  why it cannot be `None` at that point.
- **`model.heads`.** `nn.Module` resolves unknown attributes dynamically, so the checker cannot
  see `heads`. Use `research.models.heads_of(model)`, which returns it as `tuple[str, ...]`.
