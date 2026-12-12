# RL algorithms

An RL algorithm is a function registered in `research.rl.ALGORITHMS`:

```python
train(env, model, optimizer, *, stop=None, **options) -> list[dict]
```

It trains `model` in place and returns one metrics row per episode. The
[`rl-train`](../apps/rl-train.md) app builds the environment, model, and optimizer from the
config and calls it.

## Supported algorithms

| Name | Algorithm | Model heads | Module |
|---|---|---|---|
| `actor_critic` | Episodic advantage actor-critic | policy, value | `research.rl.actor_critic` |

### `actor_critic`

A deliberately small baseline: it plays one episode with the current policy, then makes one
policy-gradient update using the critic's value as the baseline.

| Option | Default | Meaning |
|---|---|---|
| `episodes` | 100 | Episodes to train for |
| `gamma` | 0.99 | Discount factor |
| `value_loss_weight` | 0.5 | Weight of the critic's squared-error loss |
| `entropy_weight` | 0.01 | Weight of the entropy bonus |
| `log_interval` | 10 | Log the mean reward every this many episodes; 0 turns it off |

When an episode is cut off by the step limit instead of ending, the return continues with the
critic's estimate of the final state. A terminated episode's return stops at zero.

Each metrics row holds `episode`, `reward`, `steps`, `terminated`, `truncated`, `loss`, and
`bootstrap_value`.

## The environment contract

Algorithms see an environment through two methods:

```python
observation = env.reset()  # a float32 NumPy array
result = env.step(action)  # action: an int index into the action vocabulary
result.observation, result.reward
result.terminated  # the environment reached a terminal state
result.truncated  # the step limit cut the episode short
result.done  # either of the two
```

Termination and truncation are kept apart because they call for different learning targets.
`research.rl.env.Episode` implements this contract on top of an environment's pure rules, and
every registered environment provides one through its `make_env`.

To add an algorithm, see [Add an RL algorithm](../extending/rl-algorithm.md).
