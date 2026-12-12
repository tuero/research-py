"""Fully connected network for small vector observations (CartPole, Mountain Car)."""

from collections.abc import Sequence
from itertools import pairwise
from math import prod

import torch
from torch import nn

from .base import MODELS, check_heads

ACTIVATIONS = {"tanh": nn.Tanh, "relu": nn.ReLU}


@MODELS.register("mlp")
class MLP(nn.Module):
    """A shared hidden stack feeding a policy head, a value head, or both.

    Config example:
        model:
          name: mlp
          heads: [policy, value]
          hidden_layers: [64, 64]
    """

    def __init__(
        self,
        shape: Sequence[int],
        num_actions: int,
        heads: Sequence[str] = ("policy", "value"),
        hidden_layers: Sequence[int] = (64,),
        activation: str = "tanh",
    ):
        super().__init__()
        self.heads = check_heads(tuple(heads))
        if not hidden_layers or min(*hidden_layers, num_actions) < 1:
            raise ValueError("an MLP needs at least one positive hidden layer")
        # Any observation shape is accepted; it is flattened to one vector per example
        sizes = (prod(shape), *hidden_layers)
        layers: list[nn.Module] = [nn.Flatten()]
        for left, right in pairwise(sizes):
            layers += [nn.Linear(left, right), ACTIVATIONS[activation]()]
        self.body = nn.Sequential(*layers)
        self.policy = nn.Linear(sizes[-1], num_actions) if "policy" in self.heads else None
        self.value = nn.Linear(sizes[-1], 1) if "value" in self.heads else None

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        features = self.body(x)
        logits = self.policy(features) if self.policy is not None else None
        value = self.value(features).squeeze(-1) if self.value is not None else None
        return logits, value
