"""PyTorch models. Importing this package registers the built-in architectures in `MODELS`."""

from . import conv, mlp
from .base import MODELS, OPTIMIZERS, heads_of, load_checkpoint, save_checkpoint
from .predictor import Predictor
from .training import FitReport, fit_minibatches

__all__ = [
    "MODELS",
    "OPTIMIZERS",
    "FitReport",
    "Predictor",
    "conv",
    "fit_minibatches",
    "heads_of",
    "load_checkpoint",
    "mlp",
    "save_checkpoint",
]
