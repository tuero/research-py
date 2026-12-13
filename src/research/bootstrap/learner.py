"""Turn solved searches into supervised training data and fit the model to it.

Each step of a solution trajectory becomes one example:

    observation  the encoded state
    action       the move the solution took there          -> policy target (cross-entropy)
    cost-to-go   the solution's remaining cost from there  -> value target (squared error)

Only the heads the model actually has are trained.
"""

from collections.abc import Callable, Sequence
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from research.models.training import FitReport, fit_minibatches

from .loop import Attempt


class TrajectoryLearner:
    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        instances: Sequence[tuple[Any, Any]],
        encode: Callable[[Any, Any], Any],
        *,
        epochs: int = 1,
        batch_size: int = 32,
        policy_loss_weight: float = 1.0,
        value_loss_weight: float = 1.0,
        scale_loss_by_expansions: bool = True,
        seed: int = 0,
    ):
        """
        instances  the same (level, initial_state) list the searches index into
        encode     encode(level, state) -> observation
        scale_loss_by_expansions  weight each trajectory's policy loss by how many expansions
                   the search needed, so hard-won solutions count for more (the LTS loss)
        """
        if min(policy_loss_weight, value_loss_weight) < 0:
            raise ValueError("loss weights must be nonnegative")
        self.model, self.optimizer = model, optimizer
        self.instances, self.encode = instances, encode
        self.epochs, self.batch_size = epochs, batch_size
        self.policy_loss_weight, self.value_loss_weight = policy_loss_weight, value_loss_weight
        self.scale_loss_by_expansions = scale_loss_by_expansions
        self.generator = torch.Generator().manual_seed(seed)  # Minibatch shuffle order

    def examples(self, attempts: Sequence[Attempt]) -> list[tuple]:
        """One (observation, action, cost-to-go, loss scale) tuple per solution step."""
        examples = []
        for attempt in attempts:
            result = attempt.report.result
            if result is None:  # Unsolved: nothing to learn from
                continue
            level, _ = self.instances[attempt.index]
            scale = float(attempt.report.expanded) if self.scale_loss_by_expansions else 1.0
            for step in result.trajectory:
                examples.append(
                    (self.encode(level, step.state), int(step.action), step.cost_from_goal, scale)
                )
        return examples

    def loss(
        self,
        model: nn.Module,
        observations: torch.Tensor,
        actions: torch.Tensor,
        costs: torch.Tensor,
        scales: torch.Tensor,
    ) -> torch.Tensor:
        logits, values = model(observations)
        loss = torch.zeros((), device=observations.device)
        if logits is not None:
            policy_loss = F.cross_entropy(logits, actions, reduction="none")
            loss = loss + self.policy_loss_weight * (policy_loss * scales.float()).mean()
        if values is not None:
            loss = loss + self.value_loss_weight * F.mse_loss(values, costs.to(values.dtype))
        return loss

    def __call__(self, attempts: Sequence[Attempt]) -> FitReport:
        """Learn from one batch of search attempts; unsolved attempts contribute nothing."""
        return fit_minibatches(
            self.model,
            self.optimizer,
            self.examples(attempts),
            self.loss,
            epochs=self.epochs,
            batch_size=self.batch_size,
            generator=self.generator,
        )
