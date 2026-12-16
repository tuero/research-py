# Models and optimizers

## The model contract

Every registered model follows one contract, so search, RL, and training code can share them:

```python
model = MODELS.build(cfg["model"], shape=observation_shape, num_actions=n)

logits, value = model(batch)  # either is None if the model lacks that head
model.heads  # for example ("policy", "value")
```

- **policy** is a distribution over the environment's actions, as logits.
- **value** is one scalar per observation. What it means is up to the training signal:
  cost-to-go when trained by the bootstrap learner, return when trained by RL.

Code that needs a model's heads should call `heads_of(model)`, which returns them with a type
the type checker understands.

`shape` and `num_actions` are never written in a config. The apps measure the observation shape
from the data and read the number of actions from the environment.

## Supported models

| Name | Class | For |
|---|---|---|
| `conv_net` | `research.models.conv.ConvNet` | Grid observations (channels, rows, columns) |
| `mlp` | `research.models.mlp.MLP` | Any observation; it is flattened to a vector |

### `conv_net`

A residual convolutional body shared by a policy head, a value head, or both.

```yaml
model:
  name: conv_net
  heads: [policy, value]
  body: {channels: 32, blocks: 4, batch_norm: false}
  policy_head: {channels: 2, hidden_layers: []}
  value_head: {channels: 2, hidden_layers: [128]}
```

| Option | Default | Meaning |
|---|---|---|
| `heads` | `[policy]` | Any non-empty subset of `policy`, `value` |
| `body.channels` | 32 | Width of the residual body |
| `body.blocks` | 2 | Number of residual blocks |
| `body.batch_norm` | false | Batch normalisation after each convolution |
| `policy_head`, `value_head` | | Each head is a 1×1 convolution down to `channels` planes (default 2), then an MLP with `hidden_layers` (default none). There is no activation between the two: with so few planes, a ReLU there can go to zero everywhere and stop the network learning |

Because the heads flatten the board, a trained network works only on boards of the size it was
trained on.

### `mlp`

```yaml
model:
  name: mlp
  heads: [policy, value]
  hidden_layers: [64, 64]
```

| Option | Default | Meaning |
|---|---|---|
| `heads` | `[policy, value]` | Any non-empty subset of `policy`, `value` |
| `hidden_layers` | `[64]` | Sizes of the shared hidden layers; at least one |
| `activation` | `tanh` | `tanh` or `relu` |

## Optimizers

| Name | Torch class |
|---|---|
| `adam` | `torch.optim.Adam` |
| `adamw` | `torch.optim.AdamW` |
| `sgd` | `torch.optim.SGD` |

The other keys of the `optimizer` section are passed to the class:

```yaml
optimizer:
  name: adam
  lr: 0.0003
  weight_decay: 0.0001
```

## Checkpoints

`save_checkpoint` stores the weights together with the full model spec that built them and a
note of what they were trained for. `load_checkpoint` therefore needs only the file:

```python
from research.models import load_checkpoint

model, meta = load_checkpoint("runs/sokoban-levin/checkpoint.pt")
meta  # {'env': 'sokoban', 'encoder': 'one_hot', 'shape': [7, 10, 10]}
```

## Supporting pieces

| Piece | What it does |
|---|---|
| `research.models.predictor.Predictor` | Batched inference: NumPy observations in, plain Python numbers out. This is the boundary between search code, which knows nothing about tensors, and a model |
| `research.models.training.fit_minibatches` | A generic supervised minibatch loop: examples, a loss function, epochs, and a batch size. The bootstrap learner uses it, and it can be used alone for supervised training |

To add a model, see [Add a model](../extending/model.md).
