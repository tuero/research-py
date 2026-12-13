"""Run-directory housekeeping shared by the apps: output folders, logging, seeds, JSON."""

import json
import logging
import random
import shutil
import sys
from collections.abc import Callable
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import numpy as np
import torch


def prepare_run_dir(path: str | Path, *, overwrite: bool = False) -> Path:
    """Create a fresh output directory; refuse to reuse one unless `overwrite` is set."""
    path = Path(path)
    if path.exists() and any(path.iterdir()):
        if not overwrite:
            raise FileExistsError(f"{path} already has results; pass --overwrite to replace them")
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def setup_logging(log_file: Path | None = None) -> None:
    """Log to the console and, when given, to a file inside the run directory."""
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stderr)]
    if log_file is not None:
        handlers.append(logging.FileHandler(log_file))
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
        handlers=handlers,
        force=True,  # Replace handlers left by an earlier run in the same process
    )


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def write_atomic(path: Path, write: Callable[[Path], object]) -> None:
    """Write through a temporary sibling so an interrupted run never leaves a half-written file."""
    with NamedTemporaryFile(dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
    try:
        write(temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path: Path, value: Any) -> None:
    write_atomic(path, lambda p: p.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n"))
