"""A plain supervised minibatch loop, reusable wherever a model is fit to a list of examples.

The caller owns the meaning of the data: it supplies examples as tuples of array-likes and a
`loss_fn(model, *batch_tensors)` that returns a scalar loss. This function owns the mechanics:
collating, shuffling each epoch, and stepping the optimizer.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from math import isfinite

import numpy as np
import torch
from torch import nn


@dataclass(frozen=True, slots=True)
class FitReport:
    optimizer_steps: int = 0
    training_examples: int = 0  # Examples consumed, counting each epoch separately
    mean_loss: float | None = None  # None when there was nothing to train on


def fit_minibatches(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    examples: Sequence[tuple],
    loss_fn: Callable[..., torch.Tensor],
    *,
    epochs: int = 1,
    batch_size: int = 32,
    generator: torch.Generator | None = None,
) -> FitReport:
    """Run `epochs` shuffled passes over `examples`.

    Each example is a tuple with the same fields, for instance (observation, target). Field `i`
    of every example is stacked into one tensor, and `loss_fn` receives the model followed by
    one batch tensor per field. Pass a seeded `generator` for a reproducible shuffle order.
    """
    if epochs < 1 or batch_size < 1:
        raise ValueError("epochs and batch size must be positive")
    if not examples:
        return FitReport()

    # Collate once up front; each minibatch is then just an index into these tensors
    device = next(model.parameters()).device
    fields = [
        torch.as_tensor(np.stack(column)).to(device) for column in zip(*examples, strict=True)
    ]

    model.train()
    losses = []
    for _ in range(epochs):
        order = torch.randperm(len(examples), generator=generator).to(device)
        for start in range(0, len(examples), batch_size):
            batch = order[start : start + batch_size]
            loss = loss_fn(model, *(field[batch] for field in fields))
            if not isfinite(loss.item()):
                raise RuntimeError("training produced a nonfinite loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
    return FitReport(len(losses), len(examples) * epochs, sum(losses) / len(losses))
