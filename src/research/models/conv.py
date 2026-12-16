"""Residual convolutional network for grid observations (channels, rows, columns)."""

from collections.abc import Mapping, Sequence
from itertools import pairwise
from math import prod
from typing import Any

import torch
from torch import nn

from .base import MODELS, check_heads


def conv(in_channels: int, channels: int, size: int, batch_norm: bool) -> nn.Sequential:
    """A same-padded convolution, optionally followed by batch norm."""
    layers: list[nn.Module] = [
        nn.Conv2d(in_channels, channels, size, padding=size // 2, bias=not batch_norm)
    ]
    if batch_norm:
        layers.append(nn.BatchNorm2d(channels))
    return nn.Sequential(*layers)


class Residual(nn.Module):
    def __init__(self, channels: int, batch_norm: bool):
        super().__init__()
        self.first = conv(channels, channels, 3, batch_norm)
        self.second = conv(channels, channels, 3, batch_norm)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x + self.second(self.first(x).relu())).relu()


def conv_head(
    in_channels: int,
    cells: int,
    outputs: int,
    *,
    channels: int = 2,
    hidden_layers: Sequence[int] = (),
    batch_norm: bool = False,
) -> nn.Sequential:
    """1x1 convolution down to `channels` planes, flatten, then an MLP to `outputs` values.

    The planes are deliberately not passed through a ReLU. There are so few of them that all can
    go negative together, which would leave the output constant and stop every gradient to the body.
    """
    sizes = (cells * channels, *hidden_layers, outputs)
    layers: list[nn.Module] = [conv(in_channels, channels, 1, batch_norm), nn.Flatten()]
    for index, (left, right) in enumerate(pairwise(sizes)):
        layers.append(nn.Linear(left, right))
        if index + 2 < len(sizes):  # ReLU between linear layers, none after the last
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


@MODELS.register("conv_net")
class ConvNet(nn.Module):
    """A shared residual body feeding a policy head, a value head, or both.

    Config example:
        model:
          name: conv_net
          heads: [policy, value]
          body: {channels: 128, blocks: 8, batch_norm: false}
          policy_head: {channels: 2, hidden_layers: []}
          value_head: {channels: 2, hidden_layers: [128]}
    """

    def __init__(
        self,
        shape: Sequence[int],
        num_actions: int,
        heads: Sequence[str] = ("policy",),
        body: Mapping[str, Any] | None = None,
        policy_head: Mapping[str, Any] | None = None,
        value_head: Mapping[str, Any] | None = None,
    ):
        super().__init__()
        self.heads = check_heads(tuple(heads))
        in_channels, rows, columns = shape
        body = {"channels": 32, "blocks": 2, "batch_norm": False, **(body or {})}
        channels, batch_norm = body["channels"], body["batch_norm"]
        if min(in_channels, rows, columns, channels, num_actions) < 1 or body["blocks"] < 0:
            raise ValueError("invalid convolutional network dimensions")

        self.body = nn.Sequential(
            conv(in_channels, channels, 3, batch_norm),
            nn.ReLU(),
            *(Residual(channels, batch_norm) for _ in range(body["blocks"])),
        )
        cells = prod((rows, columns))
        self.policy = (
            conv_head(channels, cells, num_actions, batch_norm=batch_norm, **(policy_head or {}))
            if "policy" in self.heads
            else None
        )
        self.value = (
            conv_head(channels, cells, 1, batch_norm=batch_norm, **(value_head or {}))
            if "value" in self.heads
            else None
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        features = self.body(x)
        logits = self.policy(features) if self.policy is not None else None
        value = self.value(features).squeeze(-1) if self.value is not None else None
        return logits, value
