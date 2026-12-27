# Working in this repository

Read `README.md` for the layout and `docs/development/testing.md` for the checks.

## Every change

1. **Tests.** Add or update tests in `tests/` for any change in behaviour, following the
   conventions in `docs/development/testing.md` (test through the public pieces: tiny graphs,
   fake searches; no datasets or trained models). While working, run the relevant file:
   `uv run pytest tests/test_search.py -k levin`. Edits to comments or formatting need no
   test run.
2. **Checks.** Don't run `tools/check.sh` at the end of a turn: hooks run what the change needs.
   Python files are formatted, linted and type-checked after each edit
   (`.claude/hooks/python-checks.sh`), and when a turn ends, the tests and the docs build run if
   something they depend on changed (`.claude/hooks/final-checks.sh`). Run `tools/check.sh`,
   which runs everything, before pushing. If a failure cannot be fixed, say so
   plainly rather than working around the check.
3. **Docs.** Update the documentation in the same change as the code it describes:
   - `docs/reference/*.md` when a registered component, config key, default, or CLI option is
     added, renamed, removed, or changes meaning.
   - `docs/apps/*.md` when an app's command line, outputs, or run directory contents change.
   - `docs/extending/*.md` when the contract for adding an environment, search, model, RL
     algorithm, or app changes.
   - `docs/development/testing.md` when a test file is added or the checks change.
   - `README.md` when the quick start, layout, or commands change.
   - A new page must also be added to `nav` in `zensical.toml`.
   - Configs in `configs/` and scripts in `examples/` must keep working with the change.

   If a change needs no doc update, that is fine; don't add docs for internal details.

## Conventions

- Use `uv run` for every tool; versions are pinned in `uv.lock`.
- Ruff, line length 100. `ty` checks `src/`, `tests/`, `examples/` and `tools/`.
- Dependencies point one way: `envs/*/game.py` and `search/` know nothing about models or
  configs. Keep it that way.
- Don't commit or push unless asked.
