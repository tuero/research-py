# Add an RL algorithm

An RL algorithm is a function registered in `ALGORITHMS`:

```python
train(env, model, optimizer, *, stop=None, **options) -> list[dict]
```

| Argument | Meaning |
|---|---|
| `env` | An environment with `reset()` and `step(action)`; see [the contract](../reference/rl-algorithms.md#the-environment-contract) |
| `model` | A registered model, already on the configured device; train it in place |
| `optimizer` | Built over the model's parameters |
| `stop` | Returns true once Ctrl-C was pressed. Check it between episodes and return normally, so the app still saves the metrics and checkpoint |
| other keyword options | Filled from the config's `algorithm` section |

Return one dictionary per episode or per update. The app writes the list to `metrics.json`
unchanged, so the keys are yours to choose.

## Example

```python title="src/research/rl/reinforce.py"
"""REINFORCE: Monte-Carlo policy gradient, one update per episode."""

from collections.abc import Callable

import torch
from torch import nn
from torch.distributions import Categorical

from research.rl.actor_critic import discounted_returns
from research.rl.base import ALGORITHMS
from research.rl.env import Environment


@ALGORITHMS.register("reinforce")
def train(
    env: Environment,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    *,
    episodes: int = 100,
    gamma: float = 0.99,
    stop: Callable[[], bool] | None = None,
) -> list[dict]:
    device = next(model.parameters()).device
    metrics = []
    for episode in range(episodes):
        if stop is not None and stop():  # Set by Ctrl-C; finish cleanly so results are saved
            break

        # Play one episode with the current policy
        observation, rewards, log_probs = env.reset(), [], []
        while True:
            logits, _ = model(torch.from_numpy(observation).to(device).unsqueeze(0))
            policy = Categorical(logits=logits.squeeze(0))
            action = policy.sample()
            result = env.step(action.item())
            observation = result.observation
            rewards.append(result.reward)
            log_probs.append(policy.log_prob(action))
            if result.done:
                break

        # Raise the probability of each action in proportion to the return that followed it
        returns = torch.tensor(discounted_returns(rewards, gamma, 0.0), device=device)
        loss = -(torch.stack(log_probs) * returns).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        metrics.append(dict(episode=episode, reward=sum(rewards), steps=len(rewards)))
    return metrics
```

Import the module so the registration runs:

```python title="src/research/rl/__init__.py"
from . import actor_critic, reinforce
```

## Use it

```yaml title="configs/rl/cart_pole_reinforce.yaml"
seed: 0
device: cpu
output_dir: runs/cart-pole-reinforce

env: {name: cart_pole, max_steps: 500}
model: {name: mlp, heads: [policy], hidden_layers: [64]}
optimizer: {name: adam, lr: 0.003}
algorithm: {name: reinforce, episodes: 500, gamma: 0.99}
```

```sh
uv run research rl-train configs/rl/cart_pole_reinforce.yaml
```

## Notes

- `result.terminated` and `result.truncated` are separate. An episode cut off by the step
  limit did not really end, which matters to any method that bootstraps from a value estimate;
  `actor_critic.py` shows how to handle it.
- Observations are NumPy arrays and actions are plain integers. Converting to and from tensors
  is the algorithm's job, as in the example.
- If the algorithm needs particular heads, check `model.heads` up front and raise a clear
  error.
