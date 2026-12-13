"""Sprite rendering and the headless interactive sessions behind the viewer."""

import os

import numpy as np
import pytest

from research.envs import ENVS, boulderdash, sokoban
from research.envs.boulderdash.game import Visible
from research.envs.boulderdash.render import render as render_boulderdash
from research.envs.boulderdash.render import sprites as boulderdash_sprites
from research.envs.sokoban.game import Tile
from research.envs.sokoban.render import render as render_sokoban
from research.envs.sokoban.render import sprites as sokoban_sprites
from research.viz.tiles import draw_tiles


def test_sprite_sheets_have_one_tile_per_id():
    assert sokoban_sprites().shape == (len(Tile), 32, 32, 3)
    assert boulderdash_sprites().shape == (len(Visible), 32, 32, 3)
    # Every tile is a distinct picture
    for sheet in (sokoban_sprites(), boulderdash_sprites()):
        assert len({tile.tobytes() for tile in sheet}) == len(sheet)


def test_draw_tiles_places_each_sprite_in_its_cell():
    sprites = np.arange(3 * 2 * 2 * 3, dtype=np.uint8).reshape(3, 2, 2, 3)
    image = draw_tiles(np.array([[0, 1, 2], [2, 2, 0]]), sprites)
    assert image.shape == (4, 6, 3)
    np.testing.assert_array_equal(image[0:2, 2:4], sprites[1])  # Row 0, column 1
    np.testing.assert_array_equal(image[2:4, 4:6], sprites[0])  # Row 1, column 2


def test_board_renderers_use_the_sprite_for_each_cell():
    level, state = sokoban.parse_level("1|3|0|2|3")
    image = render_sokoban(level, state)
    assert image.shape == (32, 96, 3) and image.dtype == np.uint8
    for column, tile in enumerate((Tile.PLAYER, Tile.BOX, Tile.GOAL)):
        np.testing.assert_array_equal(
            image[:, 32 * column : 32 * (column + 1)], sokoban_sprites()[tile]
        )
    level, state = boulderdash.parse_level(boulderdash.EXAMPLE_BOARD)
    image = render_boulderdash(level, state)
    assert image.shape == (3 * 32, 5 * 32, 3)
    np.testing.assert_array_equal(image[32:64, 64:96], boulderdash_sprites()[Visible.DIAMOND])


def test_sokoban_session_configure_is_transactional():
    session = ENVS.get("sokoban").make_session()
    assert session.image.shape == (160, 160, 3) and session.configurable
    initial_image = session.image
    session.execute("down")  # Blocked: nothing changes, so no redraw is needed
    assert session.revision == 0
    with pytest.raises(ValueError):
        session.configure("bad record")
    assert session.image is initial_image and session.revision == 0
    session.execute("up")
    assert session.status == "Solved" and session.revision == 1
    session.configure("1|3|0|2|3")
    session.execute("right")
    session.reset()
    assert session.image.shape == (32, 96, 3) and session.status == "Playing"
    with pytest.raises(ValueError):
        session.execute("unknown")


def test_control_sessions_render_and_advance():
    for name in ("cart_pole", "mountain_car"):
        session = ENVS.get(name).make_session()
        assert session.image.shape == (400, 600, 3) and not session.configurable
        session.execute("left")
        assert session.revision == 1


def test_boulderdash_session_reports_progress_and_ignores_moves_after_the_end():
    session = ENVS.get("boulderdash").make_session()
    assert session.status == "Diamonds: 0/1"
    session.execute("right")
    session.execute("right")
    assert session.status == "Solved"
    revision = session.revision
    session.execute("left")
    assert session.revision == revision


# Opens a real window, so it is opt-in:  pytest -m gui
@pytest.mark.gui
@pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="needs a display")
def test_viewer_window_builds_and_draws_every_environment(tmp_path):
    from research.apps.viewer import launch

    levels = tmp_path / "levels.txt"
    levels.write_text("1|3|0|2|3\n" + sokoban.EXAMPLE_BOARD + "\n")
    launch("sokoban", levels=levels, smoke=True)  # Smoke mode cycles through every environment


@pytest.mark.gui
@pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="needs a display")
def test_viewer_returns_the_keys_to_the_environment(monkeypatch):
    """Choosing an environment, clicking the window, or Escape in the board box must leave the
    keys with the environment, not with the selector (whose arrow keys change the selection)."""
    import tkinter as tk
    from tkinter import ttk

    from research.apps.viewer import launch

    def widgets(parent):
        for child in parent.winfo_children():
            yield child
            yield from widgets(child)

    def drive(root: tk.Tk) -> None:  # Stands in for mainloop, with the window built
        selector = next(w for w in widgets(root) if isinstance(w, ttk.Combobox))
        board = next(w for w in widgets(root) if isinstance(w, tk.Text))

        def focused():
            root.update()
            return root.focus_lastfor()

        # Choosing an environment returns focus, so arrows no longer cycle the selector
        selector.focus_set()
        selector.set(ENVS.get("boulderdash").title)
        selector.event_generate("<<ComboboxSelected>>")
        assert focused() is root
        focused().event_generate("<Down>")
        assert selector.get() == ENVS.get("boulderdash").title

        # An editable board box keeps focus when clicked; Escape hands the keys back
        board.event_generate("<Button-1>", x=5, y=5)
        assert focused() is board
        board.event_generate("<Escape>")
        assert focused() is root

        # Clicking elsewhere in the window, such as the image, also returns focus
        board.focus_set()
        image = next(w for w in widgets(root) if isinstance(w, ttk.Label) and w.cget("image"))
        image.event_generate("<Button-1>", x=5, y=5)
        assert focused() is root
        root.destroy()

    monkeypatch.setattr(tk.Tk, "mainloop", drive)
    launch("sokoban")


@pytest.mark.gui
@pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="needs a display")
def test_viewer_jumps_to_a_typed_level_number(monkeypatch, tmp_path):
    import tkinter as tk
    from tkinter import ttk

    from research.apps.viewer import launch

    records = ["1|3|0|2|3", sokoban.EXAMPLE_BOARD, "1|3|2|0|3"]
    levels = tmp_path / "levels.txt"
    levels.write_text("\n".join(records) + "\n")

    def widgets(parent):
        for child in parent.winfo_children():
            yield child
            yield from widgets(child)

    def drive(root: tk.Tk) -> None:  # Stands in for mainloop, with the window built
        found = list(widgets(root))
        entry = next(
            w for w in found if isinstance(w, ttk.Entry) and not isinstance(w, ttk.Combobox)
        )
        board = next(w for w in found if isinstance(w, tk.Text))
        step_back, step_forward = (
            next(w for w in found if isinstance(w, ttk.Button) and w.cget("text") == arrow)
            for arrow in ("◀", "▶")
        )

        def shown() -> tuple[str, str]:  # The level box and the board record
            root.update()
            return entry.get(), board.get("1.0", "end-1c")

        def type_level(text: str, key: str = "<Return>") -> None:
            entry.focus_set()
            entry.delete(0, "end")
            entry.insert(0, text)
            entry.event_generate(key)

        assert shown() == ("1", records[0])
        type_level("3")
        assert shown() == ("3", records[2])
        assert root.focus_lastfor() is root  # Enter hands the keys back to the environment
        step_back.invoke()
        assert shown() == ("2", records[1])
        step_forward.invoke()
        step_forward.invoke()  # Past the last level wraps to the first
        assert shown() == ("1", records[0])

        # A number outside the file, or text typed then abandoned, leaves the level as it was
        type_level("9")
        assert shown() == ("1", records[0])
        labels = [str(w.cget("text")) for w in found if isinstance(w, ttk.Label)]
        assert any("enter a number from 1 to 3" in text for text in labels)  # The status line
        type_level("2", key="<Escape>")
        assert shown() == ("1", records[0])
        assert root.focus_lastfor() is root
        root.destroy()

    monkeypatch.setattr(tk.Tk, "mainloop", drive)
    launch("sokoban", levels=levels)
