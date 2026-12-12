"""Single-agent search algorithms over the structural `Problem` contract.

Each algorithm is a plain function (`bfs.search`, `levin.search`, ...) that can be called
directly from a script or notebook. Importing this package also files each one in `SEARCHERS`,
which is how the apps resolve `search: {name: levin, ...}` from a config.
"""

from . import astar, bfs, levin, phs, rlts, siirlts
from .base import SEARCHERS, Control, Problem, Report, Searcher, Solution, Step, Termination

__all__ = [
    "SEARCHERS",
    "Control",
    "Problem",
    "Report",
    "Searcher",
    "Solution",
    "Step",
    "Termination",
    "astar",
    "bfs",
    "levin",
    "phs",
    "rlts",
    "siirlts",
]
