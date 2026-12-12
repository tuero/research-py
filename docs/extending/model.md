# Add a model

A model is an `nn.Module` registered in `MODELS`. It must follow the contract every consumer
relies on:

- The constructor takes `shape` (the observation shape) and `num_actions`. The apps supply
  both; every other argument comes from the config's `model` section.
- `forward(batch)` returns `(policy_logits, value)`, with `None` for a head the model does not
  have. `value` has one entry per observation.
- `self.heads` lists the heads it has, as a tuple of `"policy"` and `"value"`.

## Example

```python title="src/research/models/linear.py"
"""A single linear layer per head: the smallest model that satisfies the contract."""

from collections.abc import Sequence
from math import prod

import torch
from torch import nn

from research.models.base import MODELS, check_heads


@MODELS.register("linear")
class Linear(nn.Module):
    def __init__(
        self,
        shape: Sequence[int],  # Observation shape, supplied by the app
        num_actions: int,  # Size of the action vocabulary, supplied by the app
        heads: Sequence[str] = ("policy", "value"),
        bias: bool = True,  # Everything else comes from the config
    ):
        super().__init__()
        self.heads = check_heads(tuple(heads))
        inputs = prod(shape)
        self.policy = nn.Linear(inputs, num_actions, bias=bias) if "policy" in self.heads else None
        self.value = nn.Linear(inputs, 1, bias=bias) if "value" in self.heads else None

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        x = x.flatten(1)
        logits = self.policy(x) if self.policy is not None else None
        value = self.value(x).squeeze(-1) if self.value is not None else None
        return logits, value
```

`check_heads` validates the `heads` option and gives a clear error for a typo.

Import the module so the registration runs:

```python title="src/research/models/__init__.py"
from . import conv, linear, mlp
```

## Use it

```yaml
model:
  name: linear
  heads: [policy]
  bias: false
```

Checkpoints need no extra work: `save_checkpoint` stores the model's name and options, so
`load_checkpoint` can rebuild any registered model.

!!! note "Constructor arguments must be plain data"
    The model spec is saved inside the checkpoint, so options
    should be numbers, strings, lists, and mappings, as YAML gives them.

## Optimizers

Any Torch optimizer class can be registered directly. Its remaining config keys become
constructor arguments.

```python
import torch
from research.models import OPTIMIZERS

OPTIMIZERS.add("rmsprop", torch.optim.RMSprop)
```

```yaml
optimizer:
  name: rmsprop
  lr: 0.001
```

## Supervised training

For training outside the bootstrap loop, `research.models.training.fit_minibatches` is a
generic minibatch loop over a list of examples and a loss function:

```python
from research.models.training import fit_minibatches


def loss_fn(model, observations, targets):
    logits, _ = model(observations)
    return torch.nn.functional.cross_entropy(logits, targets)


report = fit_minibatches(model, optimizer, examples, loss_fn, epochs=5, batch_size=64)
```

`examples` is a list of tuples, one per example; each position is stacked into a batch tensor
and passed to `loss_fn` after the model.
