# RL training

```sh
uv run research rl-train CONFIG [key=value ...] [--overwrite]
```

Run from the project root, where relative paths such as `configs/` and `datasets/` resolve.
Without `uv run`, activate `.venv` first; see [Running the apps](index.md).

Trains a reinforcement-learning agent. The config names the environment, model, optimizer, and
algorithm, and each is looked up in its registry.

```sh
uv run research rl-train configs/rl/cart_pole_actor_critic.yaml
uv run research rl-train configs/rl/mountain_car_actor_critic.yaml algorithm.episodes=2000
```

## Config

```yaml
seed: 42
device: cpu
output_dir: runs/cart-pole-actor-critic

logging:               # Least severe level shown: debug, info, warning, or error
  console: info
  file: info

env:
  name: cart_pole      # Remaining keys are passed to the environment's make_env
  max_steps: 500

model:
  name: mlp
  heads: [policy, value]
  hidden_layers: [64]

optimizer:
  name: adam
  lr: 0.003

algorithm:
  name: actor_critic   # Remaining keys are the algorithm's options
  episodes: 500
  gamma: 0.99
  value_loss_weight: 0.5
  entropy_weight: 0.01
  log_interval: 25
```

The model's input size and number of actions are not in the config: the app measures a sample
observation and reads the environment's action vocabulary.

Any registered environment can be used, including the puzzles. For example, Sokoban on its
built-in board with a step limit:

```sh
uv run research rl-train configs/rl/cart_pole_actor_critic.yaml \
    env.name=sokoban env.max_steps=50 output_dir=runs/sokoban-ac
```

The environment options each `make_env` accepts are listed under
[Environments](../reference/environments.md), and the algorithms under
[RL algorithms](../reference/rl-algorithms.md).

## Output

| File | Contents |
|---|---|
| `config.yaml` | the fully resolved config |
| `metrics.json` | one row per episode (for actor-critic: reward, steps, terminated, truncated, loss) |
| `checkpoint.pt` | model weights plus the spec needed to rebuild the model |
| `train.log` | the log, at the level set by `logging.file` |

Ctrl-C stops after the current episode and still writes all four files.
