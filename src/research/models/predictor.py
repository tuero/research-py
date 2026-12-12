"""Batched inference: NumPy observations in, plain Python numbers out.

This is the boundary between search code (which knows nothing about tensors) and a model.
"""

from collections.abc import Sequence

import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn


class Predictor:
    def __init__(self, model: nn.Module, device: torch.device | str = "cpu"):
        self.model = model
        self.device = torch.device(device)

    @torch.inference_mode()
    def __call__(
        self, observations: Sequence[NDArray[np.float32]]
    ) -> tuple[list[list[float]] | None, list[float] | None]:
        """Return (action probabilities, values) for a batch; None for a head the model lacks."""
        self.model.eval()
        x = torch.from_numpy(np.stack(observations)).to(self.device)
        logits, values = self.model(x)
        return (
            logits.softmax(-1).cpu().tolist() if logits is not None else None,
            values.cpu().tolist() if values is not None else None,
        )
