# Configs and registries

An experiment is described by a YAML file. Wherever a config has to choose *which* component to
use, it gives a **name**, and a **registry** maps that name to the component at runtime.

```yaml
search:
  name: levin                 # looked up in the search-algorithm registry
  evaluation_batch_size: 32   # the remaining keys are keyword arguments of that algorithm
```

`research list` prints every registered name.

## Config files

Configs are loaded by `research.config.load_config`, a thin layer over
[OmegaConf](https://omegaconf.readthedocs.io/).

**Inheritance.** `base:` names another file, relative to this one, or a list of files. They
are loaded first and this file is merged over them, so a variant states only what it changes:

```yaml
# configs/bootstrap/sokoban_levin.yaml
base: base.yaml
output_dir: runs/sokoban-levin

search:
  name: levin
  evaluation_batch_size: 32
  policy_mix_epsilon: 0.01
  pruning_policy: lazy
  goal_check: generated

model:
  name: conv_net
  heads: [policy]
  body: {channels: 32, blocks: 4, batch_norm: false}
  policy_head: {channels: 2, hidden_layers: []}
```

**Overrides.** `key.path=value` arguments on the command line are merged last:

```sh
research bootstrap-train configs/bootstrap/sokoban_levin.yaml seed=1 bootstrap.max_rounds=20
```

**Interpolation.** `${...}` refers to another value, for example `seed: ${seed}` inside the
SIIRLTS search section to reuse the run's seed.

!!! warning "Merging keeps keys you did not mention"
    Mappings are merged key by key. Switching `model.name` on the command line keeps the old
    model's other options, which the new model will usually reject as unexpected arguments.
    To swap a whole component, write a small config file that sets the full section.

Every run saves its fully resolved config as `config.yaml` in the run directory.

## The bootstrap base config

`configs/bootstrap/base.yaml` holds the defaults shared by the bootstrap experiments:

```yaml
seed: 0
device: cpu            # Where the model trains and guides searches (cpu, cuda:0, ...)
output_dir: runs/bootstrap

# The least severe messages shown: debug, info, warning, or error. `debug` adds a line per search
logging:
  console: info
  file: info           # The .log file in the run directory

env:
  name: sokoban        # `research list` shows the registered environments
  encoder: one_hot     # Observation encoder registered by the environment

data:
  train: datasets/sokoban/train.txt   # One problem per line; null = the built-in example board
  test: datasets/sokoban/test.txt
  num_train: 2000
  num_validate: 200
  split_file: null     # Reuse the split.json of an earlier run instead of sampling

optimizer:
  name: adam
  lr: 0.0003
  weight_decay: 0.0001

learner:
  epochs: 10
  batch_size: 256
  policy_loss_weight: 1.0
  value_loss_weight: 1.0
  scale_loss_by_expansions: true

workers:
  count: 8
  backend: process     # serial, thread, or process

bootstrap:
  max_rounds: 100
  training_batch_size: 32            # Problems searched between model updates
  initial_budget: 4000               # Node expansions allowed per search
  maximum_budget: 1000000
  budget_multiplier: 2
  budget_policy: adaptive_solved_progress
  minimum_training_progress: 0.1
  shuffle_training: true
  validation_solved_ratio: 0.95      # Stop once a round solves this share of validation
  extra_rounds_after_validation: 0
  checkpoint_interval: 100           # Optimizer steps between checkpoint saves
  time_limit_seconds: 0              # 0 = no limit

test:                                # Used by `research bootstrap-test`
  max_rounds: 5
  initial_budget: 1000
  maximum_budget: 1000000
  budget_multiplier: 10
  time_limit_seconds: 0
```

A concrete experiment adds the `search` and `model` sections. Two optional keys are not in the
base file:

| Key | Meaning |
|---|---|
| `env.problem` | Options for the environment's search problem, for example `{filter_blocked: true}` for Sokoban |
| `torch_threads` | Limit Torch's CPU threads in the main process |

## Registries

A registry is a small dictionary with readable errors
(`research.registry.Registry`). There are five:

| Registry | Import from | Config section | An entry is |
|---|---|---|---|
| `ENVS` | `research.envs` | `env.name` | an `EnvSpec` describing one environment |
| `SEARCHERS` | `research.search` | `search.name` | a search function plus the guidance it needs |
| `MODELS` | `research.models` | `model.name` | an `nn.Module` class |
| `OPTIMIZERS` | `research.models` | `optimizer.name` | a Torch optimizer class |
| `ALGORITHMS` | `research.rl` | `algorithm.name` | an RL training function |

```python
from research.models import MODELS

MODELS.names()  # ['conv_net', 'mlp']
MODELS.get("mlp")  # the class itself
MODELS.build({"name": "mlp", "hidden_layers": [64]}, shape=[4], num_actions=2)
```

`build` calls the entry named by `name` with the other keys as keyword arguments, plus whatever
the caller passes. Asking for an unknown name raises an error listing the known ones.

Registration happens when a module is imported, so each package's `__init__.py` imports its
built-in entries. [Extending](../extending/index.md) shows how to add to each registry.
