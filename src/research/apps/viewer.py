"""Play any registered environment by hand.

    research view [--env sokoban] [--levels datasets/sokoban/test.txt]

A small Tk window: pick an environment, act with the buttons or the keys shown on them, and
for puzzle environments paste a board record or step through a file of levels. The window only
talks to the environment's headless `Session`, so every registered environment works here
without any viewer-specific code.
"""

import argparse
import sys
from pathlib import Path

from research.envs import ENVS

MIN_IMAGE_SIDE = 480  # Small boards are scaled up to at least this many pixels

TK_MISSING = """\
The viewer needs Tk, but this Python was built without it:
    {python}
Rebuild the environment on uv's own Python, which includes Tk, from the project root:
    rm -rf .venv && uv sync --managed-python --all-extras
Or add Tk to the Python you have (Homebrew: brew install python-tk@3.13;
Debian/Ubuntu: sudo apt install python3-tk)."""


def launch(env: str, *, levels: Path | None = None, smoke: bool = False) -> None:
    # Imported here so the rest of the package never needs a display
    try:
        import tkinter as tk
    except ModuleNotFoundError as error:
        raise SystemExit(TK_MISSING.format(python=sys.executable)) from error
    from tkinter import filedialog, ttk

    from PIL import Image, ImageTk

    titles = {ENVS.get(name).title: name for name in ENVS}  # Display title -> registry name
    session = ENVS.get(env).make_session()  # Replaced by select() whenever the env changes
    records: list[str] = []  # Lines of the loaded level file, if any
    shown: list[ImageTk.PhotoImage] = []  # The image on screen; see redraw()

    root = tk.Tk()
    root.title("Research environments")

    # --- Layout: controls on the left, the environment image on the right ---------------
    side = ttk.Frame(root, padding=8)
    side.pack(side="left", fill="y")
    canvas = ttk.Label(root, padding=8)
    canvas.pack(side="right", expand=True)

    selected = tk.StringVar(value=ENVS.get(env).title)
    selector = ttk.Combobox(side, textvariable=selected, values=tuple(titles), state="readonly")
    selector.pack(fill="x")

    ttk.Label(side, text="Board record").pack(anchor="w", pady=(12, 0))
    board = tk.Text(side, width=36, height=8, wrap="char")
    board.pack(fill="x")
    board_buttons = ttk.Frame(side)
    board_buttons.pack(fill="x", pady=4)

    level_row = ttk.Frame(side)
    level_row.pack(fill="x")
    level_index = tk.IntVar(value=0)  # 0-based index of the level on the board
    level_label = ttk.Label(level_row, text="No level file")
    # Shown once a file is loaded: type a level number and press Enter to jump to it
    level_number = tk.StringVar()
    level_entry = ttk.Entry(level_row, textvariable=level_number, width=7, justify="right")
    level_total = ttk.Label(level_row)
    level_widgets = (level_label, level_entry, level_total)  # Kept when the controls rebuild

    ttk.Label(side, text="Controls").pack(anchor="w", pady=(12, 0))
    controls = ttk.Frame(side)
    controls.pack(fill="x")
    status = ttk.Label(side, wraplength=280, padding=(0, 12))
    status.pack(fill="x")

    # --- Actions ------------------------------------------------------------------------
    def redraw() -> None:
        image = Image.fromarray(session.image)
        # Enlarge small boards by a whole factor so sprite pixels stay crisp
        scale = max(1, MIN_IMAGE_SIDE // max(image.size))
        if scale > 1:
            image = image.resize(
                (image.width * scale, image.height * scale), Image.Resampling.NEAREST
            )
        # Tk does not hold a reference to the image, so keep one or it is garbage collected
        shown[:] = [ImageTk.PhotoImage(image, master=root)]
        canvas.configure(image=shown[0])
        status.configure(text=session.status)

    def act(command: str) -> None:
        session.execute(command)
        redraw()

    def reset() -> None:
        session.reset()
        redraw()

    def load_board() -> None:
        try:
            session.configure(board.get("1.0", "end-1c").strip())
        except ValueError as error:
            status.configure(text=f"Could not load board: {error}")
        else:
            redraw()

    def show_level(step: int = 0, *, index: int | None = None) -> None:
        """Load level `index` of the file, or move `step` levels from the current one."""
        if not records:
            return
        index = (level_index.get() + step if index is None else index) % len(records)
        level_index.set(index)
        level_number.set(str(index + 1))
        board.delete("1.0", "end")
        board.insert("1.0", records[index])
        load_board()

    def open_levels(path: Path | None = None) -> None:
        if path is None:
            chosen = filedialog.askopenfilename(title="Open a level file")
            path = Path(chosen) if chosen else None  # Empty when the dialog is cancelled
        if path is not None:
            records[:] = [
                line.strip() for line in Path(path).read_text().splitlines() if line.strip()
            ]
            level_label.configure(text="Level")
            level_entry.pack(side="left", after=level_label)
            level_total.configure(text=f"/ {len(records)}")
            level_total.pack(side="left", after=level_entry, padx=(4, 0))
            show_level(index=0)

    def jump_to_level(event=None) -> str:
        """Load the level whose number is typed in the level box, then return the keys."""
        if records:
            text = level_number.get().strip()
            if text.isdigit() and 1 <= int(text) <= len(records):
                show_level(index=int(text) - 1)
            else:
                level_number.set(str(level_index.get() + 1))  # Put back the level on the board
                status.configure(text=f"No level {text!r}: enter a number from 1 to {len(records)}")
        root.focus_set()
        return "break"

    def leave_level_entry(event=None) -> str:
        level_number.set(str(level_index.get() + 1))  # Discard what was typed
        root.focus_set()
        return "break"

    def select(event=None) -> None:
        """Switch environment: start a new session and rebuild the controls for it."""
        nonlocal session
        session = ENVS.get(titles[selected.get()]).make_session()
        records.clear()
        level_label.configure(text="No level file")
        level_entry.pack_forget()
        level_total.pack_forget()

        # Board entry and level browsing only apply to environments configured from text
        board.configure(state="normal")
        board.delete("1.0", "end")
        for frame in (board_buttons, level_row, controls):
            for widget in frame.winfo_children():
                if widget not in level_widgets:
                    widget.destroy()
        if session.configurable:
            board.insert("1.0", session.board or "")
            ttk.Button(board_buttons, text="Load board", command=load_board).pack(side="left")
            ttk.Button(board_buttons, text="Open file…", command=open_levels).pack(side="left")
            ttk.Button(level_row, text="◀", width=3, command=lambda: show_level(-1)).pack(
                side="left"
            )
            ttk.Button(level_row, text="▶", width=3, command=lambda: show_level(1)).pack(
                side="left"
            )
            level_label.pack(side="left", padx=8)
        else:
            board.configure(state="disabled")
            level_label.pack_forget()

        ttk.Button(controls, text="Reset", command=reset).pack(fill="x")
        for name, command in session.commands.items():
            ttk.Button(
                controls, text=f"{command.label}  [{command.key}]", command=lambda n=name: act(n)
            ).pack(fill="x")
        redraw()
        # Hand the keys back to the environment; a focused selector would take the arrows
        selector.selection_clear()
        root.focus_set()

    def on_key(event):
        # Typing in the board box, the level box, or the selector must not move the agent
        if event.widget in (board, level_entry, selector):
            return None
        for name, command in session.commands.items():
            if event.keysym == command.key:
                act(name)
                return "break"
        return None

    def on_click(event) -> None:
        # Clicking anywhere but the selector, the level box, or an editable board box returns the
        # keys to the environment. Bound on the window, this runs after the widget's own handling
        if event.widget in (selector, level_entry):
            return
        if event.widget is board and board.cget("state") == "normal":
            return
        root.focus_set()

    def leave_board(event) -> str:
        root.focus_set()
        return "break"

    selector.bind("<<ComboboxSelected>>", select)
    root.bind("<Key>", on_key)
    root.bind("<Button-1>", on_click)
    board.bind("<Escape>", leave_board)
    level_entry.bind("<Return>", jump_to_level)
    level_entry.bind("<KP_Enter>", jump_to_level)
    level_entry.bind("<Escape>", leave_level_entry)
    select()
    if levels is not None:
        open_levels(levels)

    if smoke:
        # Draw every environment once, then exit: enough to prove the window builds
        for title in titles:
            selected.set(title)
            select()
            root.update()
        root.destroy()
    else:
        root.mainloop()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="research view", description=__doc__.split("\n")[0])
    parser.add_argument("--env", choices=ENVS.names(), default="sokoban")
    parser.add_argument("--levels", type=Path, help="file with one board record per line")
    parser.add_argument("--smoke", action="store_true", help="draw one frame and exit")
    args = parser.parse_args(argv)
    launch(args.env, levels=args.levels, smoke=args.smoke)


if __name__ == "__main__":
    main()
