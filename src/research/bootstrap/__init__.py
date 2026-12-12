"""Bootstrap training: improve a search-guidance model from the solutions its own searches find.

loop.py        the generic search -> learn -> validate loop and its held-out evaluation
worker.py      runs one search job; one instance per parallel worker
learner.py     converts solved trajectories into supervised updates
experiment.py  builds all of the above from a config
"""

from .learner import TrajectoryLearner
from .loop import Attempt, EvalOptions, EvalResult, Job, TrainOptions, TrainResult, evaluate, train
from .worker import SearchWorker

__all__ = [
    "Attempt",
    "EvalOptions",
    "EvalResult",
    "Job",
    "SearchWorker",
    "TrainOptions",
    "TrainResult",
    "TrajectoryLearner",
    "evaluate",
    "train",
]
