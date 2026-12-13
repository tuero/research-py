"""Episodic advantage actor-critic: one policy-gradient update per completed episode.

A deliberately small baseline. It expects a model with both a policy and a value head.
"""

import logging
from collections.abc import Callable

import torch
from torch import nn
from torch.distributions import Categorical
from torch.nn import functional as F

from research.models.base import heads_of

from .base import ALGORITHMS
from .env import Environment

log = logging.getLogger(__name__)


def discounted_returns(rewards: list[float], gamma: float, tail_value: float) -> list[float]:
    """Return-to-go for every step, bootstrapping from `tail_value` after the last one."""
    returns = []
    for reward in reversed(rewards):
        tail_value = reward + gamma * tail_value
        returns.append(tail_value)
    return returns[::-1]


@ALGORITHMS.register("actor_critic")
def train(
    env: Environment,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    *,
    episodes: int = 100,
    gamma: float = 0.99,
    value_loss_weight: float = 0.5,
    entropy_weight: float = 0.01,
    log_interval: int = 10,
    stop: Callable[[], bool] | None = None,
) -> list[dict]:
    if episodes < 1 or not 0 <= gamma <= 1:
        raise ValueError("invalid actor-critic settings")
    if set(heads_of(model)) != {"policy", "value"}:
        raise ValueError("actor-critic needs a model with both policy and value heads")
    device = next(model.parameters()).device

    def forward(observation) -> tuple[torch.Tensor, torch.Tensor]:
        logits, value = model(torch.from_numpy(observation).to(device).unsqueeze(0))
        return logits.squeeze(0), value.squeeze(0)

    metrics = []
    for episode in range(episodes):
        if stop is not None and stop():
            break

        # --- Collect one episode with the current policy ----------------------------------
        model.train()
        observation = env.reset()
        rewards, log_probs, values, entropies = [], [], [], []
        while True:
            logits, value = forward(observation)
            policy = Categorical(logits=logits)
            action = policy.sample()
            result = env.step(action.item())
            observation = result.observation
            rewards.append(result.reward)
            log_probs.append(policy.log_prob(action))
            values.append(value)
            entropies.append(policy.entropy())
            if result.done:
                break

        # --- Targets ----------------------------------------------------------------------
        # A truncated episode did not really end, so its return continues with the critic's
        # estimate of the final state. A terminated episode's return stops at zero
        with torch.no_grad():
            tail = forward(observation)[1].item() if result.truncated else 0.0
        targets = torch.tensor(discounted_returns(rewards, gamma, tail), device=device)

        # --- Update -----------------------------------------------------------------------
        value = torch.stack(values)
        advantage = targets - value.detach()
        loss = (
            -(torch.stack(log_probs) * advantage).mean()
            + value_loss_weight * F.mse_loss(value, targets)
            - entropy_weight * torch.stack(entropies).mean()
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        metrics.append(
            dict(
                episode=episode,
                reward=sum(rewards),
                steps=len(rewards),
                terminated=result.terminated,
                truncated=result.truncated,
                loss=loss.item(),
                bootstrap_value=tail,
            )
        )
        if log_interval and (episode + 1) % log_interval == 0:
            recent = metrics[-log_interval:]
            log.info(
                "Episode %d/%d: mean reward %.1f over the last %d",
                episode + 1, episodes, sum(m["reward"] for m in recent) / len(recent), len(recent),
            )  # fmt: skip
    return metrics
