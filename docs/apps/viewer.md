# Environment viewer

```sh
uv run research view [--env NAME] [--levels FILE]
```

Run from the project root, where relative paths such as `configs/` and `datasets/` resolve.
Without `uv run`, activate `.venv` first; see [Running the apps](index.md).

A small window for playing any registered environment by hand. It is the quickest way to check
an environment's rules and rendering.

| Option | Meaning |
|---|---|
| `--env NAME` | Environment to start on (default `sokoban`). The selector in the window switches between all of them. |
| `--levels FILE` | A file with one board record per line to step through. |
| `--smoke` | Draw one frame of every environment and exit. Used by a GUI test. |

```sh
uv run research view --env sokoban --levels datasets/sokoban/test.txt
uv run research view --env cart_pole
```

![Sokoban level drawn with sprites](../assets/sokoban.png){ width="320" }

## In the window

- **Environment selector** switches environment and starts its built-in example instance.
- **Action buttons** apply one action each. Every button shows its key in brackets, and the
  key works too: the arrow keys for the grid worlds, and Space for Mountain Car's "coast".
  The keys go to the environment whenever the board box is not being edited: choosing an
  environment or clicking anywhere else in the window hands them back, and so does Escape in
  the board box.
- **Reset** returns to the start of the current instance.
- **Board record**, for the puzzle environments, holds the text record of the current level.
  Paste another record and press **Load board** to play it. A record that does not parse is
  reported in the status line and leaves the board as it was.
- **Open file…** loads a level file; **◀** and **▶** step through its levels, wrapping around
  at either end. To jump straight to a level, type its number in the **Level** box and press
  Enter; Escape abandons the number. Either way the keys then go back to the environment.
- The **status line** shows what the environment reports, such as "Solved".

Small boards are scaled up so the image is at least 480 pixels on its shorter side.

## Requirements

The viewer uses Tk. The Python that uv downloads includes it on macOS, Linux, and Windows, and
the project tells uv to always use that Python (`python-preference = "only-managed"` under
`[tool.uv]` in `pyproject.toml`). Some system Pythons leave Tk out, notably Homebrew's; a
`.venv` built on one of them, for example before that setting was added, fails with
*"The viewer needs Tk"*. Rebuild it from the project root:

```sh
rm -rf .venv
uv sync --managed-python --all-extras
```

or add Tk to that Python instead (`brew install python-tk@3.13` on Homebrew,
`sudo apt install python3-tk` on Debian and Ubuntu).

The viewer needs a display; over SSH, use X forwarding (`ssh -X`), which works but is slow to
redraw.

The window talks only to the environment's headless `Session` (see
[Add an environment](../extending/environment.md)), so a new environment appears here without
any viewer changes.
